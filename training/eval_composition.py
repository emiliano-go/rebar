#!/usr/bin/env python3
"""Score Rebar's compositional evaluation rows without needing a model.

The composition corpus mixes four families (proof, plan, longspan, niah) whose
answer is a short single-line string, not a tool command.  The scoring rules are
kept separate from the generator so a literal test row is enough to check them:
rows are read from JSONL, a prompt is built from context plus question under an
optional tail budget, and exact match goes through the shared product
`normalise` in `text_norm.py`.

The pure functions import only the standard library plus the local pure helpers
`text_norm` and `gate_stats`.  Torch, the trainer and the intent decoder are
imported inside `main()` so this module (and its test) runs under the system
python3 interpreter.
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(ROOT, "model")
# `intent_build` lives beside this file and imports `constants` from model/;
# putting both on the path explicitly keeps the single EOT/TOOL_PREFIX source
# importable here without importing the trainer or torch.
for _path in (ROOT, MODEL_DIR, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gate_stats  # noqa: E402
import text_norm  # noqa: E402
from intent_build import EOT, TOOL_PREFIX  # noqa: E402

CALIBRATE_LOW = 20.0
CALIBRATE_HIGH = 60.0
WILSON_Z = 1.96
UNSUPPORTED_FEATURES = ("copy_ngram", "pointer_head", "use_index")


class BackendUnavailable(RuntimeError):
    """Raised when --backend rust cannot serve this checkpoint/options."""


def read_rows(path, limit=0):
    """Read JSONL rows, skipping blank lines; limit 0 means every row."""
    if limit < 0:
        raise ValueError("limit must be non-negative, got %d" % limit)
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def prompt_of(row, budget=0):
    """The prompt for one row: context (optionally tail-sliced), newline, question.

    A negative budget is a prompt that does not fit the ceiling at all, so it is
    empty.  Zero means the full context with no tail cut, and a positive budget
    keeps the last that many characters of `text`.  The question is never
    truncated because shortening it would measure the harness rather than the
    model.
    """
    if budget < 0:
        return ""
    question = row.get("question") or ""
    doc = row.get("text") or ""
    if budget == 0:
        return doc + "\n" + question
    tail = doc[-budget:] if len(doc) > budget else doc
    return tail + "\n" + question


def visible(row, budget, window=0):
    """Whether the answer's position lies in the offered text window.

    Returns None when the row has no `answer_at` at all.  A position outside
    the document is not inside any window.  Budget zero offers the whole text,
    matching `prompt_of`; a negative budget offers no text.  A positive
    `window` is the checkpoint's own reach: the model cannot see past it even
    when the harness offered a longer prompt.
    """
    at = row.get("answer_at")
    if at is None:
        return None
    text = row.get("text") or ""
    try:
        pos = int(at)
    except (TypeError, ValueError):
        return False
    if budget < 0 or not text or not 0 <= pos < len(text):
        return False
    limit = budget if budget > 0 else len(text)
    if window and window > 0:
        limit = min(limit, window)
    if limit >= len(text):
        return True
    return pos >= len(text) - limit


def exact_of(want, got):
    """Exact match through `text_norm.normalise`; an empty target never matches."""
    wanted = text_norm.normalise(want)
    if not wanted:
        return False
    return wanted == text_norm.normalise(got)


def evaluate(rows, predict, budget=0, window=0):
    """Score rows with `predict(row, prompt) -> reply`; needs no model or torch."""
    window = int(window or 0)
    results = []
    for row in rows:
        prompt = prompt_of(row, budget)
        reply = predict(row, prompt)
        got = "" if reply is None else str(reply)
        want = row.get("target")
        want = "" if want is None else str(want)
        text = row.get("text") or ""
        question = row.get("question") or ""
        results.append({
            "id": row.get("id"),
            "split": row.get("split"),
            "family": row.get("family"),
            "level": row.get("level"),
            "want": want,
            "got": got,
            "exact": exact_of(want, got),
            # Only a positive budget can cut context; a negative budget is an
            # empty prompt, not a truncated one, and zero shows the whole text.
            "truncated": bool(budget > 0 and len(text) > budget),
            "visible": visible(row, budget, window),
            "window": window,
            "answer_at": row.get("answer_at"),
            "budget": budget,
            "text_chars": len(text),
            "question_chars": len(question),
            "prompt_chars": len(prompt),
            "meta": row.get("meta"),
        })
    return results


def wilson(hits, n, z=WILSON_Z):
    """95% Wilson interval in percentage points, or None for n == 0.

    Delegates the arithmetic to `gate_stats.interval`, the one place the repo
    computes Wilson bounds, and presents the same rounded percentage-point
    pair as `gate_stats.band_pct`.
    """
    if n <= 0:
        return None
    got = gate_stats.interval(hits, n, z)
    if got is None:
        return None
    return [round(100.0 * got[0], 1), round(100.0 * got[1], 1)]


def calibration_band(n, exact_pct, low=CALIBRATE_LOW, high=CALIBRATE_HIGH):
    """Classify a group's exact percentage against the calibration band."""
    if not n or exact_pct is None:
        return None
    if exact_pct < low:
        return "under"
    if exact_pct > high:
        return "over"
    return "inside"


def _stats(group, low, high):
    n = len(group)
    hits = sum(1 for row in group if row.get("exact"))
    if not n:
        return {"n": 0, "exact": 0, "exact_pct": None,
                "exact_ci_pct": None, "band": None}
    pct = round(100.0 * hits / n, 1)
    return {
        "n": n,
        "exact": hits,
        "exact_pct": pct,
        "exact_ci_pct": wilson(hits, n),
        "band": calibration_band(n, pct, low, high),
    }


def summarize(results, low=CALIBRATE_LOW, high=CALIBRATE_HIGH):
    """Overall, family, level and family x level counts with calibration bands."""
    overall = _stats(results, low, high)
    families = {}
    levels = {}
    family_levels = {}
    for row in results:
        family = row.get("family")
        level = row.get("level")
        families.setdefault(family, []).append(row)
        levels.setdefault(level, []).append(row)
        family_levels.setdefault(family, {}).setdefault(level, []).append(row)

    by_family = {
        str(fam): _stats(group, low, high)
        for fam, group in sorted(families.items(), key=lambda item: str(item[0]))
    }
    by_level = {
        str(level): _stats(group, low, high)
        for level, group in sorted(levels.items(), key=lambda item: str(item[0]))
    }
    by_family_level = {}
    groups = []
    for fam in sorted(family_levels, key=str):
        nested = {}
        for level in sorted(family_levels[fam], key=str):
            group = family_levels[fam][level]
            stats = _stats(group, low, high)
            nested[str(level)] = stats
            groups.append(dict(stats, family=fam, level=level))
        by_family_level[str(fam)] = nested

    return {
        "n": overall["n"],
        "exact": overall["exact"],
        "exact_pct": overall["exact_pct"],
        "exact_ci_pct": overall["exact_ci_pct"],
        "band": overall["band"],
        "by_family": by_family,
        "by_level": by_level,
        "by_family_level": by_family_level,
        "groups": groups,
        "calibrate_low": float(low),
        "calibrate_high": float(high),
    }


def rows_sha(rows):
    """A stable digest of the row set, so a score is tied to the rows it read."""
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def feature_refusal(ckpt, saved, model_keys):
    """The message for a checkpoint variant this evaluator refuses, or None.

    Shared by the main path and the backend choice so a Rust decode can never
    be selected for a model the evaluator would not score in torch.
    """
    if int(saved.get("summary_tiles") or 0) or any(
            str(key).startswith("summary_conv") for key in model_keys):
        return (
            "checkpoint %s carries a summarised carry; eval_composition does "
            "not support it and refuses to score a silently truncated model"
            % ckpt)
    for feature in UNSUPPORTED_FEATURES:
        if int(saved.get(feature) or 0):
            return (
                "checkpoint %s records %s=%r; eval_composition does not load "
                "that variant and refuses to score a different model"
                % (ckpt, feature, saved.get(feature)))
    return None


def prompt_ids(prompt):
    """The ids eval_intent.decode puts before a reply: EOT, text, tool prefix."""
    return [EOT] + list(bytes(prompt, "utf-8")) + list(TOOL_PREFIX)


def _argmax(logits):
    best = 0
    top = logits[0]
    for index in range(1, len(logits)):
        value = logits[index]
        if value > top:
            top = value
            best = index
    return best


def decode_rust(stepper, prompt, max_new):
    """Greedy bytes from a Rust stepper, stopping exactly like eval_intent.decode."""
    logits = stepper.chunk(prompt_ids(prompt))
    out = bytearray()
    for _ in range(int(max_new)):
        nxt = _argmax(logits)
        if nxt == EOT or nxt == 10 or nxt >= 256:
            break
        out.append(nxt)
        logits = stepper.byte(nxt)
    return out.decode("utf-8", "replace")


def _decoder_rs():
    """Import organ.decoder_rs lazily, with the repo root on sys.path."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import organ.decoder_rs as decoder_rs
    return decoder_rs


def dump_status(ckpt):
    """The dump sidecar paths, freshness and geometry for a checkpoint.

    Absolute paths are reported so a result says which dump answered it. The
    import is lazy and torch-free; freshness still requires geometry in the
    sidecar and agreement with the dump header, exactly as organ/decoder_rs.py
    decides it.
    """
    try:
        rs = _decoder_rs()
        meta = rs.describe(ckpt)
        return {
            "bin": os.path.abspath(rs.weights_for(ckpt)),
            "sidecar": os.path.abspath(rs.sidecar_for(ckpt)),
            "fresh": bool(rs.fresh(ckpt)),
            "geometry": rs.geometry_of(meta),
        }
    except Exception as why:  # missing library module or unreadable path
        return {
            "bin": os.path.abspath(ckpt + ".rs.bin"),
            "sidecar": os.path.abspath(ckpt + ".rs.json"),
            "fresh": False,
            "geometry": None,
            "error": str(why),
        }


def load_stepper(ckpt):
    """A reusable Rust stepper for this checkpoint, or None when unavailable."""
    try:
        rs = _decoder_rs()
        return rs.load(ckpt)
    except Exception:
        return None


def decide_backend(requested, ckpt, think_mode, fresh, dump_geometry,
                   window, carry, feature_refusal=None):
    """Pure backend choice: return (backend, reason), or raise for rust.

    `auto` falls back to torch and reports why; an explicit `rust` raises
    BackendUnavailable with the same reason rather than silently scoring a
    different path. Geometry is compared against the dump because the Rust
    stepper reads its window/carry from the dump, not from --window.
    """
    if requested not in ("auto", "torch", "rust"):
        raise ValueError("unknown backend %r" % (requested,))
    if requested == "torch":
        return "torch", "torch requested"
    reasons = []
    if feature_refusal:
        reasons.append(feature_refusal)
    if think_mode != "off":
        reasons.append("think mode %s is torch-only" % think_mode)
    if not fresh:
        reasons.append("no fresh Rust dump for %s" % ckpt)
    geom = dump_geometry if isinstance(dump_geometry, dict) else None
    if fresh and not geom:
        reasons.append("the Rust dump has no usable geometry")
    if fresh and geom:
        want_window = int(geom.get("window") or 0)
        if int(window or 0) != want_window:
            reasons.append(
                "model window %d differs from the dump window %d"
                % (int(window or 0), want_window))
        dump_carry = geom.get("win_kv", geom.get("carry"))
        if dump_carry is not None and int(carry or 0) != int(dump_carry):
            reasons.append(
                "model carry %d differs from the dump carry %s"
                % (int(carry or 0), dump_carry))
    if reasons:
        reason = "; ".join(reasons)
        if requested == "rust":
            raise BackendUnavailable("--backend rust requested but " + reason)
        return "torch", reason
    return "rust", "fresh Rust dump matches checkpoint geometry; think off"


def resolve_backend(requested, ckpt, think_mode, window, carry):
    """Choose the decode path and load its stepper once, or report fallback."""
    dump = dump_status(ckpt)
    backend, reason = decide_backend(
        requested, ckpt, think_mode, dump.get("fresh"), dump.get("geometry"),
        window, carry)
    stepper = None
    if backend == "rust":
        stepper = load_stepper(ckpt)
        if stepper is None:
            reason = "fresh Rust dump exists but the Rust stepper failed to load"
            if requested == "rust":
                raise BackendUnavailable("--backend rust requested but " + reason)
            backend = "torch"
    return backend, reason, stepper, dump


def _print_stats(name, stats):
    if not stats["n"]:
        print("  %-24s n=0" % name)
        return
    ci = stats["exact_ci_pct"]
    print("  %-24s n=%-4d exact %5.1f%%  ci [%.1f-%.1f]  band %s"
          % (name, stats["n"], stats["exact_pct"], ci[0], ci[1],
             stats["band"]))


def _print_summary(summary):
    _print_stats("overall", summary)
    print("by family")
    for name, stats in summary["by_family"].items():
        _print_stats(name, stats)
    print("by level")
    for name, stats in summary["by_level"].items():
        _print_stats(name, stats)
    print("by family x level")
    for group in summary["groups"]:
        _print_stats("%s/%s" % (group["family"], group["level"]), group)


def _write_report(a, report):
    """Write the detailed report and, when asked, one ledger record."""
    if a.out:
        try:
            with open(a.out, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=1)
        except OSError as why:
            raise SystemExit("cannot write the report %s: %s" % (a.out, why))
        print("wrote %s" % a.out)

    if a.runlog:
        import ledger

        record = dict(report)
        record.pop("detail", None)
        record["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        record["kind"] = "eval"
        record["tag"] = a.tag or ("eval-composition-"
                                  + os.path.basename(a.ckpt))
        ledger.append(record, a.runlog)
        print("recorded %s" % record["tag"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--val", default="/data/ornith-byte/composition/val.jsonl")
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_intent_v3d.pt")
    ap.add_argument("--limit", type=int, default=0,
                    help="rows to score; 0 scores every row")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "torch", "rust"],
                    help="decode arithmetic: auto uses the Rust stepper only "
                         "for a fresh dump with exported think off and the "
                         "checkpoint's own geometry, otherwise torch; rust "
                         "fails clearly when unavailable")
    ap.add_argument("--budget", type=int, default=0,
                    help="context offered to the model: 0 is the full context, "
                         ">0 keeps the last N characters, <0 offers no context "
                         "and an empty prompt. Visibility is the intersection of "
                         "this offered text with the checkpoint window")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--window", type=int, default=0,
                    help="the reach to score at; 0 keeps the checkpoint's")
    ap.add_argument("--think-mode", dest="think_mode", default=None,
                    choices=["off", "naive", "damped", "damped_layer", "loop"],
                    help="inference-time thinking; omitted means off unless "
                         "the checkpoint records one, in which case it must be "
                         "given explicitly")
    ap.add_argument("--think-steps", type=int, default=1, dest="think_steps")
    ap.add_argument("--think-anchor", type=float, default=0.0,
                    dest="think_anchor")
    ap.add_argument("--out", default="",
                    help="write the JSON report here")
    ap.add_argument("--runlog", default="",
                    help="optional hub ledger to append one record to")
    ap.add_argument("--tag", default="")
    ap.add_argument("--calibrate-low", type=float, default=CALIBRATE_LOW,
                    dest="calibrate_low")
    ap.add_argument("--calibrate-high", type=float, default=CALIBRATE_HIGH,
                    dest="calibrate_high")
    a = ap.parse_args()

    if a.limit < 0:
        raise SystemExit("--limit must be >= 0, got %d" % a.limit)
    if a.max_new < 1:
        raise SystemExit("--max-new must be >= 1, got %d" % a.max_new)
    if a.window < 0:
        raise SystemExit("--window must be >= 0, got %d" % a.window)
    if a.think_steps < 1:
        raise SystemExit("--think-steps must be >= 1, got %d" % a.think_steps)
    if not 0.0 <= a.think_anchor <= 1.0:
        raise SystemExit("--think-anchor must be in [0, 1], got %r"
                         % a.think_anchor)
    if a.calibrate_low > a.calibrate_high:
        raise SystemExit("--calibrate-low %.1f is above --calibrate-high %.1f"
                         % (a.calibrate_low, a.calibrate_high))

    # Model imports are lazy so this module and its unit suite need no torch.
    import torch
    import train_intent as trainer
    import eval_intent

    if a.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = a.device

    started = time.time()
    model, ck, _kw, pidx = trainer.load_model(a.ckpt, dev)
    saved = ck.get("arm_kw") or {}
    model_keys = ck.get("model") or {}
    refusal = feature_refusal(a.ckpt, saved, model_keys)
    if refusal:
        raise SystemExit(refusal)

    saved_think = saved.get("think") if isinstance(saved.get("think"), dict) else None
    explicit_think = a.think_mode is not None
    requested = a.think_mode if explicit_think else "off"
    if saved_think and not explicit_think:
        raise SystemExit(
            "checkpoint %s records think %r; pass --think-mode explicitly "
            "(including off) so a score is not silently taken from a "
            "different model" % (a.ckpt, saved_think))
    if requested != "off":
        model.think_mode = requested
        model.think_steps = int(a.think_steps)
        model.think_anchor = float(a.think_anchor)
        if requested == "naive":
            model.n_passes = int(a.think_steps)

    # Respect checkpoint geometry exactly as eval_intent does; --window pins it.
    window = a.window or int(saved.get("window") or 0)
    if window:
        trainer.set_geometry(
            model, window,
            int(saved.get("carry") or saved.get("win_kv") or 0) or window)
    model.eval()
    tile = int(getattr(model, "tile", 0) or 0)
    model_window = int(getattr(model, "window", 0) or 0)

    print("tile    %d" % tile, flush=True)
    print("window  %d, carry %d%s"
          % (model_window,
             int(getattr(model, "win_kv", 0) or 0),
             "" if a.window else " (from the checkpoint)"), flush=True)
    try:
        backend, backend_reason, stepper, dump = resolve_backend(
            a.backend, a.ckpt, requested, model_window,
            int(getattr(model, "win_kv", 0) or 0))
    except BackendUnavailable as why:
        raise SystemExit(str(why))
    print("backend %s (%s)" % (backend, backend_reason), flush=True)

    if a.out:
        parent = os.path.dirname(os.path.abspath(a.out))
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as why:
            raise SystemExit("cannot write the report %s: %s" % (a.out, why))

    try:
        rows = read_rows(a.val, a.limit)
    except (OSError, ValueError) as why:
        raise SystemExit("cannot read rows from %s: %s" % (a.val, why))
    rows_digest = rows_sha(rows)

    if backend == "rust":
        def predict(_row, prompt):
            return decode_rust(stepper, prompt, a.max_new)
    else:
        def predict(_row, prompt):
            return eval_intent.decode(model, prompt, dev, a.max_new, pidx)

    results = []
    for index, row in enumerate(rows):
        results.extend(evaluate([row], predict, budget=a.budget,
                                window=model_window))
        if (index + 1) % 25 == 0:
            print("  %d/%d" % (index + 1, len(rows)), flush=True)

    summary = summarize(results, low=a.calibrate_low, high=a.calibrate_high)
    digest = trainer.weights_sha256(model)
    think_report = {
        "mode": requested,
        "steps": int(a.think_steps),
        "anchor": float(a.think_anchor),
        "explicit": explicit_think,
        "applied": requested != "off",
        "saved": saved_think,
    }
    report = {
        "ckpt": a.ckpt,
        "steps": int(ck.get("steps") or 0),
        "weights_sha256": digest,
        "device": dev,
        "backend": backend,
        "backend_requested": a.backend,
        "backend_reason": backend_reason,
        "dump": dump,
        "tile": tile,
        "window": model_window,
        "carry": int(getattr(model, "win_kv", 0) or 0),
        "budget": int(a.budget),
        "max_new": int(a.max_new),
        "think": think_report,
        "val": a.val,
        "tag": a.tag,
        "rows": len(results),
        "rows_sha": rows_digest,
        "summary": summary,
        "seconds": round(time.time() - started, 1),
        "detail": results,
    }

    print("ckpt    %s (steps %d, weights %s)"
          % (os.path.basename(a.ckpt), report["steps"], digest[:16]))
    print("rows    %d, digest %s, device %s, %.1fs"
          % (len(results), rows_digest, dev, report["seconds"]))
    print("budget  %d, think %s steps %d anchor %.2f%s"
          % (a.budget, requested, a.think_steps, a.think_anchor,
             "" if explicit_think else " (default)"))
    _print_summary(summary)

    _write_report(a, report)

    if not results:
        print("EVAL-COMPOSITION-EMPTY")
        return 1
    print("EVAL-COMPOSITION-OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
