"""Phase D: the capture journal as decoder training data, with a gate.

The loop this closes: a repair you accepted goes into the capture journal, the
journal becomes training pairs, a candidate is trained from them, and the
candidate only starts serving if it wins at your own recorded moments and does
not cost recall or precision on the battery.

Two properties are deliberate.

Nothing here overwrites a checkpoint. A promotion is one pointer file, so a
rollback is one small write and never depends on a backup still existing.
`serve` then resolves the same three places the runtime does: the env var, the
pointer, then the built in default.

The gate is not a judgement call. Both inputs are read from disk: the moment
report from `rebar check`, the battery reports from two runs. Either can veto,
and a veto means the incumbent keeps serving, which is always the safe answer.

Commands:
  python -m distill rows [--journal P] [--out P] [--limit N]
                         [--user U | --allow-shared]
  python -m distill decide --moments M.json --incumbent I.json --candidate C.json
  python -m distill promote PATH
  python -m distill rollback
  python -m distill serve
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The arm bootstrap downloads, resolved the same way organ.decoder._ckpt does.
# When it is present it is the real default: without this the CLI reported the
# legacy research path for a checkout that would in fact serve the shipped arm.
SHIPPED_CKPT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "models", "rebar-intent-v3d.pt")
DEFAULT_CKPT = SHIPPED_CKPT if os.path.exists(SHIPPED_CKPT) \
    else "/data/ornith-byte/rebar8_intent.pt"
MIN_MOMENTS = 5


def _data_root():
    """Where the pointer lives: the workspace, so it travels with the data."""
    env = os.environ.get("REBAR_DATA_ROOT", "").strip()
    if env:
        return env
    try:
        import rebartools.tool_ctl as tool_ctl
        return tool_ctl.DATA
    except Exception:
        return os.path.join(os.path.expanduser("~"), ".rebar", "data")


def pointer_path():
    return os.path.join(_data_root(), "intent_ckpt.json")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def pointer():
    try:
        with open(pointer_path()) as fh:
            d = json.load(fh)
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}


def _write_pointer(d):
    p = pointer_path()
    parent = os.path.dirname(p)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, p)


def _secret_shaped(*texts):
    """True when a text carries something the engine treats as a credential.

    The journal is opt-in and may hold whatever a person typed, so the export
    is the last place a secret could become a training pair. Uses the engine's
    own two rules (core_py.shared) instead of a second definition: SECRET_RE
    for the words around a credential and SECRET_SHAPE_RE for the value's
    shape. A row that trips either is dropped, not redacted - "[redacted]" is
    not a repair anybody typed, and the model would learn to emit it.
    """
    try:
        from core_py.shared import SECRET_RE, SECRET_SHAPE_RE
    except Exception:                       # no rules layer: nothing to apply
        return False
    for text in texts:
        text = text or ""
        if SECRET_RE.search(text) or SECRET_SHAPE_RE.search(text):
            return True
    return False


def journal_owners(journal=None):
    """Owner id -> captured row count, using capture's own ownership rule.

    A row written before capture carried a user belongs to ``default``, the
    same way ``capture.read(user=...)`` treats it. Nothing here hashes: the
    caller is local, and the question is which workspace a training export
    would come from, not who a shared loop file may name.
    """
    import rebartools.capture as capture
    counts = {}
    for row in capture.read(journal or None):
        owner = str(row.get("user") or "default")
        counts[owner] = counts.get(owner, 0) + 1
    return counts


def rows(journal=None, limit=None, user=None, allow_shared=False):
    """Journal rows as decoder pairs: accepted repairs only, deduped.

    The target is the proposal the person accepted, which is why only accepted
    rows are usable. A refusal is evidence too, but it is evidence that the
    model should say nothing, and that is already what the decoder does on
    those texts; training it to abstain on them would teach it to abstain on
    the same phrasing later.

    A pair whose text or target carries credential-shaped material is dropped
    (see _secret_shaped): a secret must never become weights.

    The export is one tenant's. With ``user`` set, only that workspace's rows
    are read. Without it, a journal holding more than one owner is refused
    (ValueError) instead of pooled; ``allow_shared=True`` is the explicit
    consent that says pooling is intended, and the rows then carry the owner
    they came from so a trainer can still group them.
    """
    import rebartools.capture as capture
    owners = journal_owners(journal)
    if user is None and len(owners) > 1 and not allow_shared:
        raise ValueError(
            "journal holds %d owners (%s): pass user= to export one "
            "workspace, or allow_shared=True if pooling is intended"
            % (len(owners), ", ".join("%s:%d" % (name, n)
                                     for name, n in sorted(owners.items()))))
    # One export per owner even when pooling: dedupe inside a tenant is
    # right, dedupe across tenants would silently drop one person's pair
    # because another typed it first. A pooled row keeps its owner.
    wanted = ([user] if user is not None else
              (sorted(owners) if allow_shared else [None]))
    scratch = tempfile.mkdtemp(prefix="rebar_distill_")
    got = []
    dropped = 0
    try:
        for index, owner in enumerate(wanted):
            tmp = os.path.join(scratch, "rows-%d.jsonl" % index)
            capture.export(tmp, journal or None, accepted_only=True,
                           user=owner)
            if not os.path.exists(tmp):
                continue
            with open(tmp) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if _secret_shaped(row.get("text"), row.get("target")):
                        dropped += 1
                        continue
                    if user is None and allow_shared and len(owners) > 1:
                        row = dict(row, user=str(owner or "default"))
                    got.append(row)
    except OSError:
        got = got or []
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if dropped:
        sys.stderr.write("distill: dropped %d row(s) carrying "
                         "credential-shaped text\n" % dropped)
    if limit is not None:
        got = got[:int(limit)]
    return got


def _rate(rep, key):
    """A battery report's ratio, or None when it does not carry one.

    Shapes in the wild: hits + ``<key>_total`` (args/paraphrase
    batteries) and hits + ``<key>_n`` (older reports/tests). A bare
    ratio has no denominator behind it, so it is not evidence and
    returns None; booleans are not counts either."""
    if not isinstance(rep, dict):
        return None
    num = rep.get(key)
    if isinstance(num, bool):
        return None
    for den_key in (key + "_total", key + "_n"):
        den = rep.get(den_key)
        if den is None:
            continue
        if isinstance(den, bool):
            return None
        try:
            num_f, den_f = float(num), float(den)
        except (TypeError, ValueError):
            return None
        if (not math.isfinite(num_f) or not math.isfinite(den_f)
                or den_f <= 0 or num_f < 0 or num_f > den_f):
            return None
        return num_f / den_f
    # A bare ratio has no count behind it and cannot be distinguished from
    # 1 of 1. Only a report with a denominator is evidence.
    return None


def decide(moment, incumbent, candidate):
    """Whether a candidate may replace the serving decoder.

    Promote only on positive evidence from both gates: more wins than losses at
    your own moments, and no drop in recall or precision on the battery. Equal
    battery scores are allowed, because a retrain that changes nothing on the
    battery but wins on your moments is still an improvement; a drop is not.
    """
    why, ok = [], True
    measured = int(moment.get("measured") or 0)
    wins = int(moment.get("wins") or 0)
    losses = int(moment.get("losses") or 0)
    if measured < MIN_MOMENTS:
        ok = False
        why.append("moments: only %d measurable, %d required"
                   % (measured, MIN_MOMENTS))
    elif wins <= losses:
        ok = False
        why.append("moments: %d wins against %d losses" % (wins, losses))
    else:
        why.append("moments: %d wins against %d losses" % (wins, losses))
    for key in ("recall", "precision"):
        a, b = _rate(incumbent, key), _rate(candidate, key)
        if a is None or b is None:
            ok = False
            why.append("%s: missing from one of the reports" % key)
        elif b < a:
            ok = False
            why.append("%s: drops from %.3f to %.3f" % (key, a, b))
        elif b > a:
            why.append("%s: rises from %.3f to %.3f" % (key, a, b))
        else:
            why.append("%s: holds at %.3f" % (key, a))
    return {"promote": ok, "why": why, "moments": measured,
            "wins": wins, "losses": losses}


def serve():
    """What would serve right now, and which of the three places said so."""
    env = os.environ.get("REBAR_INTENT_CKPT", "").strip()
    if env:
        return {"ckpt": env, "from": "env",
                "exists": os.path.exists(env)}
    ck = str(pointer().get("ckpt") or "").strip()
    if ck and os.path.exists(ck):
        return {"ckpt": ck, "from": "pointer", "exists": True}
    return {"ckpt": DEFAULT_CKPT, "from": "default",
            "exists": os.path.exists(DEFAULT_CKPT)}


def promote(path):
    """Point the runtime at a checkpoint, remembering what served before."""
    given = str(path or "").strip()
    if not given:
        return {"ok": False, "reason": "no checkpoint path given"}
    p = os.path.abspath(os.path.expanduser(given))
    if not os.path.exists(p):
        return {"ok": False, "reason": "no checkpoint at %s" % p}
    if os.path.isdir(p):
        return {"ok": False, "reason": "checkpoint path is a directory: %s" % p}
    cur = pointer()
    current = str(cur.get("ckpt") or "").strip()
    if current == p:
        # Promoting what already serves must not rewrite `previous`: the
        # second write used to set previous = ckpt, so the rollback target
        # became the candidate itself and "rollback" was a no-op that
        # reported success.
        return {"ok": True, "unchanged": True, "ckpt": p,
                "previous": str(cur.get("previous") or ""),
                "since": str(cur.get("since") or "")}
    previous = current
    if not previous:
        # The first promotion has to record what was serving BEFORE the
        # pointer existed, or a promoted arm has no rollback at all.
        here = serve()
        if here.get("from") != "pointer":
            previous = str(here.get("ckpt") or "")
    d = {"ckpt": p, "previous": previous, "since": _now()}
    _write_pointer(d)
    return dict({"ok": True}, **d)


def rollback():
    """Return to the checkpoint that served before the last promotion."""
    cur = pointer()
    prev = str(cur.get("previous") or "").strip()
    current = str(cur.get("ckpt") or "").strip()
    if not prev:
        return {"ok": False, "reason": "no previous checkpoint recorded"}
    if prev == current:
        # A pointer whose two halves are equal cannot roll anything back
        # (the old promote wrote exactly that when one arm was promoted
        # twice); reporting success would hide that nothing moved.
        return {"ok": False,
                "reason": "the previous checkpoint is the one serving: %s"
                          % prev}
    if not os.path.exists(prev):
        return {"ok": False,
                "reason": "the previous checkpoint is gone: %s" % prev}
    d = {"ckpt": prev, "previous": current, "since": _now()}
    _write_pointer(d)
    return dict({"ok": True}, **d)


def status():
    return {"pointer": pointer_path(), "pointer_state": pointer(),
            "serving": serve(), "data_root": _data_root()}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "status"
    opt = {}
    pos = []
    i = 1
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 <= len(argv):
            key = argv[i][2:]
            val = argv[i + 1] if i + 1 < len(argv) else ""
            if not val.startswith("--"):
                opt[key] = val
                i += 2
                continue
            opt[key] = ""
        else:
            pos.append(argv[i])
        i += 1
    if cmd == "rows":
        try:
            got = rows(journal=opt.get("journal") or None,
                       limit=opt.get("limit") or None,
                       user=opt.get("user") or None,
                       allow_shared=("allow-shared" in opt))
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 2
        out = opt.get("out") or ""
        if out:
            with open(out, "w") as fh:
                for r in got:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"rows": len(got), "out": out or None,
                          "sample": got[:3]}, indent=2, ensure_ascii=False))
        return 0
    if cmd == "decide":
        def load(k):
            p = opt.get(k) or ""
            try:
                with open(p) as fh:
                    return json.load(fh)
            except Exception:
                return {}
        rep = decide(load("moments"), load("incumbent"), load("candidate"))
        print(json.dumps(rep, indent=2))
        return 0 if rep["promote"] else 1
    if cmd == "promote":
        given = []
        if pos:
            given.append(pos[0])
        if opt.get("path"):
            given.append(opt["path"])
        resolved = []
        for g in given:
            p = os.path.abspath(os.path.expanduser(g))
            if p not in resolved:
                resolved.append(p)
        if len(pos) > 1 or len(resolved) > 1:
            rep = {"ok": False,
                   "reason": "one checkpoint path expected, got: %s"
                             % ", ".join(given)}
        else:
            rep = promote(resolved[0] if resolved else "")
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    if cmd == "rollback":
        print(json.dumps(rollback(), indent=2))
        return 0
    print(json.dumps(status(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
