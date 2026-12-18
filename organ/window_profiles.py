"""Which reach to serve, kept as two numbers that never stand for each other.

A request touches two different lengths, and conflating them is how a
deployment ends up claiming a reach it never had:

* the **attention window** - the local attention reach in bytes the checkpoint
  was *trained* for. It sizes the carried keys and the mask, so it is a
  property of the weights, not a dial: 128 is the shipped baseline and 2048 is
  the trained 2k arm, which is the default. Asking for anything else is
  extrapolation.
* the **document context window** - how many bytes of a document the serving
  stack may present to its long-document reader (retrieval/context budget).
  16k and 32k are choices here, and 32k is the default. This number says
  nothing about attention: a document twice the attention window is read by
  carrying, retrieving or summarizing, not by attending to all of it.

Resolution order for each, first hit wins:

    REBAR_WINDOW_PROFILE / REBAR_DOC_PROFILE      env, by profile name
    REBAR_ATTENTION_WINDOW / REBAR_DOC_CONTEXT_WINDOW  env, by number
    REBAR_WINDOW (legacy)                          env, attention only
    settings.json "attention_window" / "doc_window"
    settings.json "window" (legacy)                attention only
    auto / trained default

The default attention profile is the trained 2k arm. If its checkpoint or Rust
dump is missing the profile says so and serving refuses; it never quietly
serves the 128 baseline instead. The default document window is 32k, with no
machine-based downgrade to 16k. Neither auto choice can invent a window: only
the trained set is selectable, and an extrapolated request is refused unless
the operator says, in so many words, that the number is an experiment.
"""
import json
import os
import sys
import tempfile

# --------------------------------------------------------------------------
# The trained sets. A window not in these tables is not a profile: it is an
# extrapolation, and it is never reported as trained.
# --------------------------------------------------------------------------

# Attention reaches a checkpoint was trained at, with the profile name the
# settings and the API use. 128 is the shipped arm; 2048 is reason_arm8w2048.
ATTENTION_TRAINED = {128: "128", 2048: "2k"}
# The shipped arm, and the only window that needs no profile checkpoint: the
# organ resolves it itself. It stays available as an explicit override.
ATTENTION_BASELINE = 128
# The default profile: the trained 2k arm. Kept as a constant so settings,
# health and the decoder name the same intent.
ATTENTION_DEFAULT = 2048

# Document-context choices. These are budgets, not reaches: nothing here is a
# claim about how far attention looks. The model is byte-level (one token is
# one byte), so the 16k/32k names mean 16 KiB/32 KiB of document evidence,
# independent of the small attention window. A caller that wants an exact byte
# budget uses REBAR_DOC_CONTEXT_BUDGET, and the profile reports it as "custom".
DOCUMENT_CHOICES = {16 * 1024: "16k", 32 * 1024: "32k"}
DOCUMENT_DEFAULT = 32 * 1024

ATTENTION_SETTING = "attention_window"
DOCUMENT_SETTING = "doc_window"
LEGACY_SETTING = "window"
PROFILES_SETTING = "window_profiles"
DOC_PROFILES_SETTING = "doc_profiles"

PROFILE_ENV = "REBAR_WINDOW_PROFILE"
ATTENTION_ENV = "REBAR_ATTENTION_WINDOW"
LEGACY_ENV = "REBAR_WINDOW"
DOC_PROFILE_ENV = "REBAR_DOC_PROFILE"
ALLOW_EXTRAPOLATED_ENV = "REBAR_ALLOW_EXTRAPOLATED_WINDOW"

# Checkpoints that carry each trained attention window, in preference order.
# The environment (REBAR_CKPT_<NAME>) and settings.json window_profiles win;
# these are the local defaults so a fresh install still finds the trained arm
# where it is kept. 128 has no entry because the organ resolves the shipped
# arm itself.
_BUILTIN_ATTENTION_CKPTS = {
    2048: ("/data/ornith-byte/reason_arm8w2048.pt",
           "/data/ornith-byte/rebar8_v6_win2048.pt"),
}


class WindowProfileError(ValueError):
    """A window that cannot be served as the thing it was asked for."""


def _default_data_root():
    """The data root this process serves, never another user's.

    Same rule as the settings file: REBAR_DATA_ROOT (plus REBAR_CHAT_USER when
    a workspace is per user), then the historical default. Kept here because
    the window profiles are read from the same file as the rest of a user's
    choices.
    """
    root = os.environ.get("REBAR_DATA_ROOT")
    user = (os.environ.get("REBAR_CHAT_USER") or "").strip()
    if root and user:
        return os.path.join(root, "users", user)
    if root:
        return root
    return os.path.join(os.path.expanduser("~"), ".rebar", "data",
                        "users", "default")


def settings_path(data_root=None):
    """The settings file this process should read.

    REBAR_SETTINGS_FILE wins outright so an isolated test never inherits the
    live model's choices; otherwise the file sits in the data root. ``data_root``
    may also be the settings file itself (a path ending in .json), which is how
    an embedding or an organisation points at one shared settings document.
    """
    override = os.environ.get("REBAR_SETTINGS_FILE")
    if override:
        return override
    root = data_root or _default_data_root()
    if str(root).endswith(".json"):
        return str(root)
    return os.path.join(root, "settings.json")


def settings(data_root=None):
    """The settings dict, or {} when the file is missing or unreadable."""
    try:
        with open(settings_path(data_root)) as handle:
            data = json.load(handle)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(data, data_root=None):
    """Write the settings document atomically, keeping its permissions."""
    path = settings_path(data_root)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    try:
        mode = os.stat(path).st_mode & 0o777
    except OSError:
        mode = 0o644
    fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def hardware_facts():
    """What this machine can afford, as bytes.

    RAM comes from /proc/meminfo (available, not total: another agent's model
    is not ours to spend). A GPU's memory is only known through the caller or
    REBAR_GPU_MEM_BYTES, because this module is stdlib-only on purpose - it is
    imported by the pure-Python engine path, which must run with no torch.
    """
    ram_total = ram_available = None
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                value = int(rest.split()[0]) * 1024 if rest.split() else 0
                if key == "MemTotal":
                    ram_total = value
                elif key == "MemAvailable":
                    ram_available = value
    except (OSError, ValueError, IndexError):
        pass
    gpu = os.environ.get("REBAR_GPU_MEM_BYTES", "").strip()
    try:
        gpu = int(gpu) if gpu else None
    except ValueError:
        gpu = None
    effective = max([v for v in (ram_available, gpu) if v] or [0])
    return {"ram_total_bytes": ram_total,
            "ram_available_bytes": ram_available,
            "gpu_bytes": gpu,
            "effective_bytes": effective or None}


def parse_attention(value):
    """A window/profile spelling -> the window in bytes, or None for auto.

    Accepts 2048, "2048", "2k", "2K", "128", "auto", "default" and "". A name
    that is not a trained profile is still parsed to its number so the caller
    can refuse it with the number in the message rather than "bad name".
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "auto", "default", "trained"):
        return None
    if text.endswith("k"):
        try:
            return int(round(float(text[:-1]) * 1024))
        except ValueError:
            raise WindowProfileError("not an attention window: %r" % (value,))
    try:
        return int(text)
    except ValueError:
        raise WindowProfileError("not an attention window: %r" % (value,))


def parse_document(value):
    """A document-context spelling -> bytes, or None for auto."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "auto", "default"):
        return None
    if text.endswith("k"):
        # A preset name means the preset's byte value (16k -> 16 KiB: the
        # model is byte-level, one token is one byte); any other kN is an
        # exact byte budget.
        for size, preset in DOCUMENT_CHOICES.items():
            if preset == text:
                return size
        try:
            return int(round(float(text[:-1]) * 1024))
        except ValueError:
            raise WindowProfileError("not a document window: %r" % (value,))
    try:
        return int(text)
    except ValueError:
        raise WindowProfileError("not a document window: %r" % (value,))


def profile_name(window):
    """The profile name for a trained window, or None when it is not one."""
    return ATTENTION_TRAINED.get(int(window))


def document_name(size):
    return DOCUMENT_CHOICES.get(int(size))


def _requested_attention(data_root):
    for name in (PROFILE_ENV, ATTENTION_ENV, LEGACY_ENV):
        raw = os.environ.get(name)
        if raw not in (None, ""):
            return raw, "env:%s" % name
    st = settings(data_root)
    for key in (ATTENTION_SETTING, LEGACY_SETTING):
        if key in st:
            return st[key], "settings:%s" % key
    return None, "default"


def _requested_document(data_root):
    # The consumer's established names come first: REBAR_DOC_CONTEXT_BUDGET is
    # an exact byte budget, REBAR_DOC_CONTEXT_WINDOW a 16k/32k preset. The
    # profile's own names are accepted as aliases so one vocabulary serves the
    # command surface and the environment.
    for name in ("REBAR_DOC_CONTEXT_BUDGET", "REBAR_DOC_CONTEXT_WINDOW",
                 DOC_PROFILE_ENV):
        raw = os.environ.get(name)
        if raw not in (None, ""):
            return raw, "env:%s" % name
    st = settings(data_root)
    for key in ("doc_context_budget", "doc_context_window", DOCUMENT_SETTING):
        if key in st:
            return st[key], "settings:%s" % key
    block = st.get("harness_caps")
    if isinstance(block, dict) and block.get("doc_context_window") not in (None, ""):
        return block["doc_context_window"], "settings:harness_caps.doc_context_window"
    return None, "default"


def _allow_extrapolated(explicit=None):
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(ALLOW_EXTRAPOLATED_ENV, "").strip().lower() in (
        "1", "true", "yes", "on")


def allow_extrapolated(explicit=None):
    """Whether an untrained window may run as a labelled experiment."""
    return _allow_extrapolated(explicit)


def _profile_entry(data_root, table, name, window):
    """One profile's settings entry, by name then by number."""
    st = settings(data_root)
    entries = st.get(table)
    if isinstance(entries, dict):
        for key in (name, str(window)):
            entry = entries.get(key)
            if isinstance(entry, dict):
                return entry
    return {}


def checkpoint(data_root, window):
    """The checkpoint configured for an attention window, or None.

    128 returns None: the organ's own resolution (explicit arm, promotion
    pointer, shipped model) already names the baseline arm, and a profile must
    not quietly replace an operator's explicit choice with another file.
    """
    window = int(window)
    if window == ATTENTION_BASELINE:
        return None
    name = profile_name(window) or str(window)
    env = os.environ.get("REBAR_CKPT_%s" % name.upper(), "").strip()
    if env:
        return env
    entry = _profile_entry(data_root, PROFILES_SETTING, name, window)
    if entry.get("ckpt"):
        return str(entry["ckpt"])
    for candidate in _BUILTIN_ATTENTION_CKPTS.get(window, ()):
        if os.path.exists(candidate):
            return candidate
    builtin = _BUILTIN_ATTENTION_CKPTS.get(window) or ()
    return builtin[0] if builtin else None


def dump_path(data_root, window, ckpt=None):
    """The Rust dump selected for a profile, or None without a checkpoint.

    An explicit dump (settings or REBAR_DUMP_<NAME>) lets one checkpoint be
    served from a dump kept outside the checkpoint's directory; otherwise the
    sidecar convention beside the checkpoint applies. The file is *reported*
    whether or not it exists - a missing dump is a fallback to torch, not a
    reason to pretend the profile has no dump setting.
    """
    name = profile_name(int(window)) or str(int(window))
    direct = os.environ.get("REBAR_DECODER_DUMP", "").strip()
    if direct:
        # A dump override that does not need a profile name: metadata has to be
        # readable before the profile is known (the arm record lives in the
        # sidecar this selects).
        return direct
    env = os.environ.get("REBAR_DUMP_%s" % name.upper(), "").strip()
    if env:
        return env
    entry = _profile_entry(data_root, PROFILES_SETTING, name, int(window))
    if entry.get("dump"):
        return str(entry["dump"])
    return (str(ckpt) + ".rs.bin") if ckpt else None


def default_attention(data_root=None):
    """The attention window served when nobody asked: always the 2k arm.

    There is no fallback to 128. A missing checkpoint or dump is reported by
    :func:`attention_profile` as an error and refused by serving, because a
    default that quietly changes the reach is a different model under the
    same name.
    """
    return ATTENTION_DEFAULT


def unavailable_reason(data_root, window):
    """Why a trained window cannot be served, or '' when it can.

    128 is always servable: it is the shipped arm the organ resolves without a
    profile. Every other window needs both its checkpoint and its Rust dump.
    """
    window = int(window)
    if window == ATTENTION_BASELINE:
        return ""
    ckpt = checkpoint(data_root, window)
    if not ckpt or not os.path.exists(ckpt):
        return ("%s attention profile unavailable: no checkpoint at %s"
                % (profile_name(window) or window, ckpt))
    dump = dump_path(data_root, window, ckpt)
    if not dump or not os.path.exists(dump):
        return ("%s attention profile unavailable: no Rust dump at %s"
                % (profile_name(window) or window, dump))
    return ""


def _auto_attention(requirement, data_root, hardware, trained=None):
    """The trained window to serve for a request.

    The arm in hand fixes the reach. With no arm, the default 2k profile is
    the answer: a longer request is served at 2k and the rest is the document
    window's job, and a shorter one still gets 2k because 2k is the default.
    Hardware does not narrow it; a machine that cannot carry the default must
    say so when the model loads, not silently serve a smaller model.
    """
    if trained in ATTENTION_TRAINED:
        return int(trained)
    return ATTENTION_DEFAULT


def attention_profile(data_root=None, trained=None, requirement=None,
                      hardware=None, allow_extrapolated=None, fallback=True,
                      requested=None):
    """The attention window to serve, with how it was chosen and whether it is real.

    `trained` is the window recorded on the checkpoint that is loaded (or
    about to be). When the caller names nothing, the arm's own trained window
    is served: loading the 2k arm at 128 because a global default said so
    would be measuring a model nobody trained. `requested` lets a caller pass
    an in-process override (the decoder's window provider) through the same
    rules as the environment and the settings file.
    """
    if requested is not None:
        requested_value, source = requested, "override"
    else:
        requested_value, source = _requested_attention(data_root)
    parsed = parse_attention(requested_value)
    extrapolated = False
    note = ""
    if parsed is None:
        if trained is not None:
            window = int(trained)
            source = "trained"
        elif requirement is not None:
            window = _auto_attention(requirement, data_root, hardware)
            source = "auto"
        else:
            window = default_attention(data_root)
            source = "default"
    else:
        window = int(parsed)
        if window not in ATTENTION_TRAINED:
            if not _allow_extrapolated(allow_extrapolated):
                raise WindowProfileError(
                    "attention window %d is not a trained profile (trained: %s). "
                    "Set %s=1 to run it as a labelled experiment, or pick a "
                    "trained profile."
                    % (window,
                       ", ".join("%s=%d" % (n, w) for w, n in
                                 sorted(ATTENTION_TRAINED.items())),
                       ALLOW_EXTRAPOLATED_ENV))
            extrapolated = True
            note = ("extrapolated: no checkpoint was trained at %d; quality is "
                    "unmeasured" % window)
    if trained is not None and int(trained) != window and not extrapolated:
        # An explicit profile that disagrees with the loaded arm is a config
        # error, not a quiet promotion of the arm to a reach it never learned.
        raise WindowProfileError(
            "attention window %d was requested but the checkpoint was trained "
            "at %d (%s profile). Point the deployment at the %s arm, or clear "
            "the window override."
            % (window, int(trained), profile_name(int(trained)) or "?",
               profile_name(window) or "?"))
    ckpt = checkpoint(data_root, window)
    dump = dump_path(data_root, window, ckpt)
    dump_present = bool(dump) and os.path.exists(dump)
    # No fallback: a profile that cannot be served is reported as unavailable
    # and the serving path refuses it. `fallback` stays in the signature for
    # callers written against the old contract; it no longer changes the arm.
    error = unavailable_reason(data_root, window)
    return {
        "kind": "attention",
        "window": int(window),
        "profile": profile_name(int(window)) or str(int(window)),
        "trained": not extrapolated,
        "extrapolated": extrapolated,
        "available": not error,
        "error": error,
        "source": source,
        "requested": requested,
        "ckpt": ckpt,
        "dump": dump,
        "dump_present": dump_present,
        "note": note,
    }


def document_profile(data_root=None, requirement=None, hardware=None):
    """The document-context window to serve. Never an attention claim.

    `requirement` is the document length the caller must present. The smallest
    choice that covers it is taken, capped by what the machine can afford; a
    document longer than the largest choice is reported as truncated rather
    than silently cut.
    """
    requested, source = _requested_document(data_root)
    parsed = parse_document(requested)
    if parsed is None:
        # 32k is the only default. A longer requirement is reported as
        # truncated, never downgraded to a smaller pool, and hardware does not
        # shrink the budget: the owner's 32k stands and a machine that cannot
        # honor it must say so rather than serve 16k under the same name.
        size = DOCUMENT_DEFAULT
        source = "auto" if requirement is not None else "default"
    else:
        # An exact budget is a legitimate document setting (the consumer has
        # always accepted REBAR_DOC_CONTEXT_BUDGET), so it is served and named
        # "custom" rather than refused. It is still never an attention window.
        size = int(parsed)
        if size < 1:
            raise WindowProfileError(
                "document context must be positive, not %d" % size)
    truncated = bool(requirement and int(requirement) > size)
    return {
        "kind": "document",
        "bytes": int(size),
        "profile": document_name(int(size)) or str(int(size)),
        "attention": False,
        "trained_attention": False,
        "source": source,
        "requested": requested,
        "requirement": requirement,
        "truncated": truncated,
        "note": ("document longer than the largest document window: the "
                 "reader sees %d of %d bytes" % (size, int(requirement))
                 if truncated else ""),
    }


def configured(data_root=None, default=ATTENTION_DEFAULT):
    """The attention window as one number, for callers that only need it.

    Backwards-compatible with the old rebar_window.configured: the default is
    the arm's trained window when the caller knows it, and an unusable value
    never becomes a silently different window.
    """
    requested, _ = _requested_attention(data_root)
    try:
        if requested is None:
            return attention_profile(data_root)["window"]
        return attention_profile(data_root, trained=None,
                                 allow_extrapolated=True)["window"]
    except WindowProfileError:
        return int(default)


def describe(data_root=None, trained=None):
    """One line for a log, a settings reply or a health payload.

    `trained` is only passed when a checkpoint has been read; a status view
    that assumed 128 would refuse to describe a deployment that selected 2k.
    """
    attention = attention_profile(data_root, trained=trained)
    document = document_profile(data_root)
    if attention.get("error"):
        att = ("attention %d (%s profile) UNAVAILABLE: %s"
               % (attention["window"], attention["profile"],
                  attention["error"]))
    elif attention["extrapolated"]:
        att = ("attention %d EXTRAPOLATED (no trained arm at that reach)"
               % attention["window"])
    else:
        att = ("attention %d (%s profile, trained)"
               % (attention["window"], attention["profile"]))
    doc = ("document context %d (%s profile, NOT attention)"
           % (document["bytes"], document["profile"]))
    note = attention.get("note") or document.get("note")
    return "%s; %s%s" % (att, doc, ("; " + note) if note else "")


def report(data_root=None, trained=None, loaded=None, backend=None):
    """The health record: selected profiles beside what actually loaded.

    `loaded` is the window the running decoder reports (Rust rb_window or the
    torch model's own attribute). A profile that was selected but not loaded
    is the failure this record exists to make visible, so `match` is stated
    rather than left to a reader comparing two numbers.
    """
    attention = attention_profile(data_root, trained=trained, fallback=False)
    document = document_profile(data_root)
    out = {"attention": attention, "document": document,
           "loaded": None, "match": None}
    if loaded is not None:
        loaded = int(loaded)
        out["loaded"] = {"window": loaded, "backend": backend}
        out["match"] = loaded == attention["window"]
        if not out["match"]:
            out["mismatch"] = ("selected %d (%s) but the decoder reports %d"
                               % (attention["window"], attention["profile"],
                                  loaded))
    return out


# ---------------------------------------------------------------------------
# writing and the command line
# ---------------------------------------------------------------------------

def store_attention(stored, value, allow_extrapolated_value=None):
    """Apply an attention choice to a settings dict, without writing it.

    Shared by the settings surface, the caps API and the CLI so one rule -
    trained profiles only unless the operator opts in - governs every writer.
    Returns the parsed window (None for auto).
    """
    parsed = parse_attention(value)
    if parsed is None:
        stored.pop(ATTENTION_SETTING, None)
        stored.pop(LEGACY_SETTING, None)
    else:
        if (parsed not in ATTENTION_TRAINED
                and not allow_extrapolated(allow_extrapolated_value)):
            raise WindowProfileError(
                "attention window %d is not a trained profile (trained: %s). "
                "Set %s=1 to run it as a labelled experiment, or pick a "
                "trained profile."
                % (parsed,
                   ", ".join("%s=%d" % (n, w) for w, n in
                             sorted(ATTENTION_TRAINED.items())),
                   ALLOW_EXTRAPOLATED_ENV))
        stored[ATTENTION_SETTING] = int(parsed)
        stored[LEGACY_SETTING] = int(parsed)
    return parsed


def set_attention(value, data_root=None, allow_extrapolated_value=None):
    """Persist the attention choice (a trained profile, a number, or auto).

    An untrained number is refused unless the caller opts in (or
    REBAR_ALLOW_EXTRAPOLATED_WINDOW is set); when it is allowed it is still
    labelled extrapolated by the returned record. Returns the profile record.
    """
    stored = settings(data_root)
    parsed = store_attention(stored, value, allow_extrapolated_value)
    save_settings(stored, data_root)
    if parsed is None:
        return attention_profile(data_root)
    return attention_profile(data_root, requested=parsed,
                             allow_extrapolated=allow_extrapolated_value)


def set_document(value, data_root=None):
    """Persist the document-context choice (a preset, a byte budget, or auto).

    Both spellings the deployment reads are written together: the top-level
    ``doc_context_window`` the consumer has always accepted and the
    ``harness_caps`` entry the settings surface reads. ``auto`` removes both.
    """
    parsed = parse_document(value)
    stored = settings(data_root)
    block = stored.get("harness_caps")
    block = dict(block) if isinstance(block, dict) else {}
    if parsed is None:
        for key in ("doc_context_window", "doc_context_budget", DOCUMENT_SETTING):
            stored.pop(key, None)
        block.pop("doc_context_window", None)
    else:
        size = int(parsed)
        if size < 2048 or size > 131072:
            raise WindowProfileError(
                "document context must be between 2048 and 131072 bytes, "
                "not %d" % size)
        stored["doc_context_window"] = document_name(size) or str(size)
        block["doc_context_window"] = size
    if block:
        stored["harness_caps"] = block
    else:
        stored.pop("harness_caps", None)
    save_settings(stored, data_root)
    return document_profile(data_root)


def main(argv=None):
    """``python -m core_py.window_profiles``: get/set both windows.

    The two windows are separate subcommands on purpose; there is no single
    ``window`` value that means both.
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m core_py.window_profiles",
        description="Read or change the attention and document windows.")
    parser.add_argument("--data-root", default=None,
                        help="workspace whose settings.json to use")
    sub = parser.add_subparsers(dest="cmd")
    show = sub.add_parser("show", help="both profiles with their sources")
    show.add_argument("--json", action="store_true")
    getp = sub.add_parser("get", help="one window's effective profile")
    getp.add_argument("which", choices=("attention", "document"))
    getp.add_argument("--json", action="store_true")
    setp = sub.add_parser("set", help="persist one window choice")
    setp.add_argument("which", choices=("attention", "document"))
    setp.add_argument("value", help="2k/128/auto, 16k/32k/auto or an exact size")
    setp.add_argument("--allow-extrapolated", action="store_true",
                      help="let an untrained attention window run, labelled")
    args = parser.parse_args(argv)
    root = args.data_root
    if args.cmd in (None, "show"):
        both = {"attention": attention_profile(root),
                "document": document_profile(root)}
        print(json.dumps(both, indent=1, sort_keys=True)
              if getattr(args, "json", False) else describe(root))
        return 0
    if args.cmd == "get":
        record = (attention_profile(root) if args.which == "attention"
                  else document_profile(root))
        print(json.dumps(record, indent=1, sort_keys=True) if args.json
              else record["window" if args.which == "attention" else "bytes"])
        return 0
    if args.cmd == "set":
        try:
            record = (set_attention(args.value, root, args.allow_extrapolated)
                      if args.which == "attention"
                      else set_document(args.value, root))
        except WindowProfileError as why:
            print(str(why), file=sys.stderr)
            return 2
        print(json.dumps(record, indent=1, sort_keys=True))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
