"""Which reach to serve, kept as two numbers that never stand for each other.

A request touches two different lengths, and conflating them is how a
deployment ends up claiming a reach it never had:

* the **attention window** - the local attention reach in bytes the checkpoint
  was *trained* for. It sizes the carried keys and the mask, so it is a
  property of the weights, not a dial: 128 is the shipped baseline and 2048 is
  the trained 2k arm. Asking for anything else is extrapolation.
* the **document context window** - how many bytes of a document the serving
  stack may present to its long-document reader (retrieval/context budget).
  16k and 32k are choices here. This number says nothing about attention: a
  document twice the attention window is read by carrying, retrieving or
  summarizing, not by attending to all of it.

Resolution order for each, first hit wins:

    REBAR_WINDOW_PROFILE / REBAR_DOC_PROFILE      env, by profile name
    REBAR_ATTENTION_WINDOW / REBAR_DOC_CONTEXT_WINDOW  env, by number
    REBAR_WINDOW (legacy)                          env, attention only
    settings.json "attention_window" / "doc_window"
    settings.json "window" (legacy)                attention only
    auto / trained default

The auto choice is driven by what the request needs and what the machine has:
the smallest trained attention window that spans the working set and fits
memory, and the smallest document window that covers the document. Neither
auto choice can invent a window: only the trained set is selectable, and an
extrapolated request is refused unless the operator says, in so many words,
that the number is an experiment.
"""
import json
import os

# --------------------------------------------------------------------------
# The trained sets. A window not in these tables is not a profile: it is an
# extrapolation, and it is never reported as trained.
# --------------------------------------------------------------------------

# Attention reaches a checkpoint was trained at, with the profile name the
# settings and the API use. 128 is the shipped arm; 2048 is reason_arm8w2048.
ATTENTION_TRAINED = {128: "128", 2048: "2k"}
ATTENTION_DEFAULT = 128

# Document-context choices. These are budgets, not reaches: nothing here is a
# claim about how far attention looks. The model is byte-level (one token is
# one byte), so the 16k/32k names mean 16 KiB/32 KiB of document evidence,
# independent of the small attention window. A caller that wants an exact byte
# budget uses REBAR_DOC_CONTEXT_BUDGET, and the profile reports it as "custom".
DOCUMENT_CHOICES = {16 * 1024: "16k", 32 * 1024: "32k"}
DOCUMENT_DEFAULT = 16 * 1024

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

# Memory a window costs, for the auto choice. Attention: per position, k and v
# for every layer, f32. The document figure is the measured one from
# training/read_path.py: 5.28 GB for a 32 KB page at batch 1, so 16k is half.
ATTENTION_BYTES_PER_POSITION = 2 * 128 * 8 * 4
# A policy floor for the auto choice, not a measured attention cost: the
# document budget is spent on retrieved archive text, so it scales with the
# spans held rather than with a dense attention matrix. The one measured
# anchor (training/read_path.py: 5.28 GB for a 32 KB page at batch 1) is kept
# in the docs for the reader that consumes it, not extrapolated here.
DOCUMENT_MIN_MEMORY = {16 * 1024: 2 * 1024 ** 3, 32 * 1024: 8 * 1024 ** 3}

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
    live model's choices; otherwise the file sits in the data root.
    """
    override = os.environ.get("REBAR_SETTINGS_FILE")
    if override:
        return override
    root = data_root or _default_data_root()
    return os.path.join(root, "settings.json")


def settings(data_root=None):
    """The settings dict, or {} when the file is missing or unreadable."""
    try:
        with open(settings_path(data_root)) as handle:
            data = json.load(handle)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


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
        # A preset name means the preset's byte value (16k -> 64 KiB, because
        # the consumer's presets assume ~4 bytes per token); any other kN is an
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
    if window == ATTENTION_DEFAULT:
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


def _attention_cost(window, hardware):
    """The memory one attention window needs, versus what the machine has.

    Returns (needed_bytes, fits). Unknown memory is treated as fitting: the
    caller still gets the trained window, and the decoder measures the real
    cost when it loads rather than being refused by a guess.
    """
    need = int(window) * ATTENTION_BYTES_PER_POSITION
    have = (hardware or {}).get("effective_bytes")
    return need, (have is None or need * 2 <= int(have))


def _auto_attention(requirement, data_root, hardware, trained=None):
    """The smallest trained window that spans the need and fits the machine.

    A request longer than the largest trained window does not widen attention:
    it is served at the largest trained reach and the rest is the document
    window's job. That is the whole separation in one branch.
    """
    want = max(0, int(requirement or 0))
    candidates = sorted(ATTENTION_TRAINED)
    if trained in ATTENTION_TRAINED:
        # The arm in hand already fixes the reach; auto must not narrow it.
        candidates = [int(trained)]
    else:
        available = []
        for window in candidates:
            if window == ATTENTION_DEFAULT or checkpoint(data_root, window):
                available.append(window)
        candidates = available or [ATTENTION_DEFAULT]
    fitting = [w for w in candidates if _attention_cost(w, hardware)[1]]
    if not fitting:
        # Nothing fits: the smallest trained window is all the machine can
        # carry, and the rest of the request is the document window's problem.
        return min(candidates)
    for window in fitting:
        if window >= want:
            return window
    return max(fitting)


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
    hardware = hardware or hardware_facts()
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
            window = ATTENTION_DEFAULT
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
    if (window != ATTENTION_DEFAULT and fallback and not extrapolated
            and (ckpt is None or not os.path.exists(ckpt))):
        # A named profile whose arm is absent is not served as a narrower
        # window silently: say which profile fell back and why, then serve the
        # baseline that is actually here.
        note = ("%s profile unavailable: no checkpoint at %s; serving 128"
                % (profile_name(window), ckpt))
        window, source = ATTENTION_DEFAULT, "fallback"
        ckpt = None
        dump = None
        dump_present = False
    if window != ATTENTION_DEFAULT and dump and not dump_present and not note:
        note = "no Rust dump at %s; the torch path serves this profile" % dump
    return {
        "kind": "attention",
        "window": int(window),
        "profile": profile_name(int(window)) or str(int(window)),
        "trained": not extrapolated,
        "extrapolated": extrapolated,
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
    hardware = hardware or hardware_facts()
    requested, source = _requested_document(data_root)
    parsed = parse_document(requested)
    if parsed is None:
        want = max(0, int(requirement or 0))
        have = hardware.get("effective_bytes")
        choices = sorted(DOCUMENT_CHOICES)
        fitting = [c for c in choices
                   if have is None
                   or DOCUMENT_MIN_MEMORY.get(c, 0) <= int(have)]
        pool = fitting or [min(choices)]
        size = next((c for c in pool if c >= want), max(pool))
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
    try:
        return attention_profile(data_root, trained=default,
                                 fallback=True)["window"]
    except WindowProfileError:
        return int(default)


def describe(data_root=None, trained=None):
    """One line for a log, a settings reply or a health payload.

    `trained` is only passed when a checkpoint has been read; a status view
    that assumed 128 would refuse to describe a deployment that selected 2k.
    """
    attention = attention_profile(data_root, trained=trained)
    document = document_profile(data_root)
    if attention["extrapolated"]:
        att = ("attention %d EXTRAPOLATED (no trained arm; baseline %s)"
               % (attention["window"], profile_name(ATTENTION_DEFAULT)))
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
