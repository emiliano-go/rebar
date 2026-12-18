#!/usr/bin/env python3
"""Paired quality of two attention profiles on the same rows.

`perf/bench_window_profiles.py` scores each arm on its own validation set, so
its exact column says "this arm still answers at its reach" and cannot say
whether the 2k arm is better or worse than the shipped 128 arm. This script is
the paired instrument: both arms see the identical prompt bytes for every row,
and the report is a per-row join, not two independent rates.

Two things the pairing has to get right:

* **The canonical tail.** The 2k arm records ``trace_format=1`` and emits a
  derivation before `` >> ``. Scoring its raw decode against a plain target
  would count a correct command as a miss, so the primary column is exact
  match on the canonical tail and the raw column is reported beside it. The
  gap between them is the trace-format cost, stated rather than hidden.
* **CE on identical bytes.** Cross-entropy is teacher-forced over the same
  prompt+target sequence for both arms, so it is comparable even where the
  arms' own formats differ. It is a likelihood column, not a sample.

Length is the variable the attention window is supposed to buy, so every row
carries its prompt length and the summary splits by bucket. `--sweep` is the
controlled version of that: the same intent rows wrapped to exact byte lengths,
which isolates reach from content.

Usage:
    TMPDIR=/data/agent-work/tmp /home/eclipse/.venvs/rebar-gpu/bin/python \
        training/eval_profile_pair.py --ckpt-a models/rebar-intent-v3d.pt \
        --ckpt-b /data/ornith-byte/reason_arm8w2048.pt --limit 100 \
        --sweep-lengths 128,512,1024,2048 --out /data/agent-work/tmp/pair.json
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for path in (HERE, REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch  # noqa: E402

import train_intent as T  # noqa: E402

EOT = T.EOT
TOOL_PREFIX = T.TOOL_PREFIX
BUCKETS = ((0, 128), (128, 512), (512, 1024), (1024, 2048), (2048, 1 << 62))


def bucket_of(n):
    for lo, hi in BUCKETS:
        if lo < n <= hi:
            return "%d-%s" % (lo, hi if hi < (1 << 62) else "inf")
    return "0-%d" % BUCKETS[0][1]


def canonical_tail(text):
    """The command a trace-format arm stands behind: after the last `` >> ``."""
    text = (text or "").strip()
    marker = " >> "
    if marker in text:
        return text.rsplit(marker, 1)[-1].strip()
    return text


def normalise(text):
    return " ".join((text or "").strip().lower().split()).strip("\"'` ")


def load_arm(path, dev, window=0, carry=0, tile=0):
    """One arm at the geometry its own checkpoint records (or the pins given)."""
    model, ck, _kw, pidx = T.load_model(path, dev, pointer_head=None)
    arm = ck.get("arm_kw") or {}
    win = int(window or arm.get("window") or 0)
    car = int(carry or arm.get("carry") or 0)
    til = int(tile or arm.get("tile") or 0)
    if win:
        T.set_geometry(model, win, car or win, tile=til)
    model.trace_format = bool(int(arm.get("trace_format", 0) or 0))
    return model, ck, pidx


def ce_of(model, text, target, pidx=None):
    """Next-byte CE over `target` after the serving prompt, on identical bytes."""
    want = list(bytes(target, "utf-8"))
    if not want:
        return None
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    ids = torch.tensor([prompt + want[:-1]], dtype=torch.long)
    ids = ids.to(next(model.parameters()).device)
    with torch.no_grad():
        logits = T.chunked_logits(model, ids, 0, pidx)
    start = len(prompt) - 1
    rows = logits[0, start:start + len(want)].float()
    gold = torch.tensor(want, device=rows.device)
    return float(torch.nn.functional.cross_entropy(rows, gold, reduction="mean"))


def score_arm(model, rows, pidx, max_new):
    """Per-row decode and CE for one arm, in row order."""
    out = []
    for row in rows:
        text = row.get("text", "")
        target = row.get("target") or row.get("answer") or ""
        raw = T.decode_once(model, text, _device(model), pidx=pidx,
                            max_new=max_new)
        tail = canonical_tail(raw)
        ce = ce_of(model, text, target, pidx)
        out.append({
            "prompt_bytes": len(bytes(text, "utf-8")) + len(TOOL_PREFIX),
            "target_bytes": len(bytes(target, "utf-8")),
            "raw": raw,
            "tail": tail,
            # The target itself may carry a derivation (a trace-format
            # corpus), so the tail column compares command to command and the
            # raw column is the only one that compares full format to full
            # format. Comparing tail to a full target scored a correct command
            # as a miss for both arms and made the column say nothing.
            "exact_tail": bool(normalise(target))
            and normalise(tail) == normalise(canonical_tail(target)),
            "exact_raw": bool(normalise(target)) and normalise(raw) == normalise(target),
            "derived": " >> " in raw,
            "ce": None if ce is None else round(ce, 5),
        })
    return out


def _device(model):
    return next(model.parameters()).device


def mcnemar_exact(rows, key_a="exact_tail", key_b="exact_tail"):
    """Two-sided exact McNemar over paired binaries (binomial on discordants)."""
    b = sum(1 for r in rows if r["a"][key_a] and not r["b"][key_b])
    c = sum(1 for r in rows if not r["a"][key_a] and r["b"][key_b])
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p": 1.0}
    k = min(b, c)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"b": b, "c": c, "p": p}


def summarise(pairs):
    """Paired rates overall and per prompt-length bucket."""
    def block(items):
        n = len(items)
        if not n:
            return {"n": 0}
        a = [r["a"] for r in items]
        b = [r["b"] for r in items]
        ces_a = [r["ce_a"] for r in items if r["ce_a"] is not None]
        ces_b = [r["ce_b"] for r in items if r["ce_b"] is not None]
        return {
            "n": n,
            "exact_tail_a": round(100.0 * sum(x["exact_tail"] for x in a) / n, 1),
            "exact_tail_b": round(100.0 * sum(x["exact_tail"] for x in b) / n, 1),
            "exact_raw_a": round(100.0 * sum(x["exact_raw"] for x in a) / n, 1),
            "exact_raw_b": round(100.0 * sum(x["exact_raw"] for x in b) / n, 1),
            "derived_a": round(100.0 * sum(x["derived"] for x in a) / n, 1),
            "derived_b": round(100.0 * sum(x["derived"] for x in b) / n, 1),
            "ce_a": round(statistics.fmean(ces_a), 4) if ces_a else None,
            "ce_b": round(statistics.fmean(ces_b), 4) if ces_b else None,
            "mcnemar_exact_tail": mcnemar_exact(items),
        }
    groups = {}
    for r in pairs:
        groups.setdefault(bucket_of(r["prompt_bytes"]), []).append(r)
    order = ["%d-%s" % (lo, hi if hi < (1 << 62) else "inf")
             for lo, hi in BUCKETS]
    return {"all": block(pairs),
            "buckets": {k: block(groups[k]) for k in order if k in groups}}


def wrap_to(text, length, pos="mid"):
    """`text` inside neutral filler, exactly `length` UTF-8 bytes, or None.

    The wrapper is deterministic per (text, length) so both arms and both runs
    see the same bytes; the filler is polite request prose, the same register
    long_eval.py uses, and carries no command words.
    """
    text = text.strip()
    pre = "when you have a moment, please "
    post = " - thank you, no rush at all."
    need = int(length) - len(pre.encode()) - len(text.encode()) - len(post.encode())
    if need < 8:
        return None
    filler = "i know you are busy so thanks in advance for your time "
    half = filler * (need // len(filler) + 1)
    share = {"tail": 16, "mid": 10, "head": 0}[pos]

    def words(text):
        """Whole words only: a filler cut mid-word corrupts the prompt itself."""
        cut = text.rfind(" ")
        return text[:cut + 1] if cut > 0 else text

    before = words(half[:need * share // 20])
    after = words(half[:need - len(before)])
    after += " " * (need - len(before) - len(after))
    return pre + before + text + after + post


def measure_timing(model, lengths, gen=8, corpus=None):
    """Prefill and per-byte decode cost at each prompt length, plus KV and RSS."""
    from organ.kvcache import SlowStepper
    with open(corpus, "rb") as handle:
        raw = handle.read()
    while len(raw) < max(lengths):
        raw += raw
    rows = []
    for length in lengths:
        prompt = [EOT] + list(raw[:length])
        st = SlowStepper(model, window=int(model.window),
                         band=min(64, int(getattr(model, "tile", 64) or 64)))
        t0 = time.perf_counter()
        logits = st.chunk(torch.tensor([prompt], device=_device(model)))
        prefill = (time.perf_counter() - t0) * 1000.0
        times = []
        nxt = int(logits[0, -1].argmax())
        for _ in range(gen):
            t0 = time.perf_counter()
            logits = st.byte(torch.tensor([[nxt]], device=_device(model)))
            times.append((time.perf_counter() - t0) * 1000.0)
            nxt = int(logits[0, -1].argmax())
        rows.append({"prompt_bytes": length,
                     "prefill_ms": round(prefill, 1),
                     "decode_ms_median": round(statistics.median(times), 2),
                     "kv_mb": round(int(model.window) * 128 * 8 * 2 * 4 / 1e6, 2),
                     "rss_mb": rss_mb()})
    return rows


def rss_mb():
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError):
        pass
    return None


def load_rows(path, limit):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def longctx_rows(path, limit):
    """Document rows: the answer is placed inside the window, not hoped for."""
    rows = load_rows(path, limit)
    out = []
    for row in rows:
        doc = row.get("text") or ""
        at = row.get("answer_at")
        if at is None:
            out.append({"text": doc, "question": row.get("question", ""),
                        "target": row.get("target") or "", "answer_at": None,
                        "family": row.get("family")})
        else:
            out.append({"text": doc, "question": row.get("question", ""),
                        "target": row.get("target") or "",
                        "answer_at": int(at), "family": row.get("family")})
    return out


def place_answer(doc, at, budget, depth):
    """eval_window.place's contract, kept identical so two tools agree.

    Returns (shown tail, sliced, bytes between answer and question, inside).
    """
    doc = doc or ""
    at = max(0, min(int(at), max(0, len(doc) - 1)))
    deep = min(len(doc), budget) if budget > 0 else 0
    sliced = bool(budget > 0 and len(doc) > budget)
    want = int(depth * max(0, deep - 1)) if depth is not None else 0
    start = max(0, min(at - want, max(0, len(doc) - deep)))
    tail = doc[start:start + deep]
    inside = 0 <= (at - start) < len(tail)
    back = len(tail) - (at - start) if tail else None
    return tail, sliced, back, inside


def score_longctx(model, rows, pidx, max_new, budget, depth):
    out = []
    for row in rows:
        if row["answer_at"] is None:
            context = (row["text"][-budget:] if budget > 0 else "")
            visible, back = None, None
        else:
            tail, _sliced, back, visible = place_answer(
                row["text"], row["answer_at"], budget, depth)
            context = tail
        prompt = context + "\n" + row["question"]
        raw = T.decode_once(model, prompt, _device(model), pidx=pidx,
                            max_new=max_new)
        tail_cmd = canonical_tail(raw)
        out.append({"prompt_bytes": len(bytes(prompt, "utf-8")),
                    "target_bytes": len(bytes(row["target"], "utf-8")),
                    "want": row["target"],
                    "raw": raw, "tail": tail_cmd,
                    "visible": visible, "back": back,
                    "family": row["family"],
                    # A row is a negative when the right answer is to name no
                    # command, not when it has no answer offset: reach16k has
                    # no-command rows with a real target too, and counting
                    # those as abstentions flattered the negative column.
                    "negative": normalise(row["target"]) == "none",
                    "exact_tail": bool(normalise(row["target"]))
                    and normalise(tail_cmd) == normalise(row["target"]),
                    "exact_raw": bool(normalise(row["target"]))
                    and normalise(raw) == normalise(row["target"]),
                    "derived": " >> " in raw, "ce": None})
    return out


def longctx_block(items):
    """Rates split the way a reach claim needs: answer in reach, or not."""
    if not items:
        return {"n": 0}
    pos = [r for r in items if not r["negative"]]
    vis = [r for r in pos if r["visible"]]
    miss = [r for r in pos if not r["visible"]]
    neg = [r for r in items if r["negative"]]

    def pct(rows):
        return (round(100.0 * sum(r["exact_tail"] for r in rows) / len(rows), 1)
                if rows else None)
    return {"n": len(items), "positive_n": len(pos),
            "visible_n": len(vis), "out_of_view_n": len(miss),
            "exact_visible": pct(vis), "exact_out_of_view": pct(miss),
            "exact_positive": pct(pos), "exact_negative": pct(neg),
            "exact_all": pct(items),
            "among_answered_visible": (
                round(100.0 * sum(1 for r in vis if r["exact_tail"])
                      / max(1, sum(1 for r in vis if normalise(r["tail"]))), 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", default=os.path.join(REPO, "models", "rebar-intent-v3d.pt"))
    ap.add_argument("--ckpt-b", default="/data/ornith-byte/reason_arm8w2048.pt")
    ap.add_argument("--name-a", default="128", dest="name_a")
    ap.add_argument("--name-b", default="2k", dest="name_b")
    ap.add_argument("--window-a", type=int, default=0, dest="window_a")
    ap.add_argument("--window-b", type=int, default=0, dest="window_b")
    ap.add_argument("--carry-a", type=int, default=0, dest="carry_a")
    ap.add_argument("--carry-b", type=int, default=0, dest="carry_b")
    ap.add_argument("--tile-a", type=int, default=0, dest="tile_a")
    ap.add_argument("--tile-b", type=int, default=0, dest="tile_b")
    ap.add_argument("--suite", nargs="+", default=[
        "intent=/data/ornith-byte/intent/val.jsonl",
        "reason=/data/ornith-byte/reason_long_v6/val.jsonl"],
        help="name=path JSONL suites, scored by both arms")
    ap.add_argument("--limit", type=int, default=100,
                    help="rows per suite; 0 scores every row")
    ap.add_argument("--max-new", type=int, default=120, dest="max_new")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sweep", action="store_true",
                    help="also wrap intent rows to each --sweep-length")
    ap.add_argument("--sweep-lengths", default="128,512,1024,2048",
                    dest="sweep_lengths")
    ap.add_argument("--sweep-rows", type=int, default=30, dest="sweep_rows")
    ap.add_argument("--sweep-pos", default="mid", choices=["tail", "mid", "head"],
                    dest="sweep_pos",
                    help="where the command sits in the wrapped prompt")
    ap.add_argument("--timing", action="store_true",
                    help="also measure prefill/decode/KV/RSS per arm")
    ap.add_argument("--timing-only", action="store_true", dest="timing_only",
                    help="skip the quality suites and measure timing alone, "
                         "which is what a run on a shared GPU needs: timing "
                         "under contention is not a timing")
    ap.add_argument("--no-quality", action="store_true", dest="no_quality",
                    help="alias for --timing-only without implying --timing")
    ap.add_argument("--timing-lengths", default="128,512,1024,2048",
                    dest="timing_lengths")
    ap.add_argument("--corpus", default=os.path.join(REPO, "docs", "architecture", "decoder.md"))
    ap.add_argument("--exclude-train", nargs="*", default=[],
                    dest="exclude_train",
                    help="JSONL files whose row texts must not be scored: a "
                         "validation row that also sits in training measures "
                         "recall, not generalization")
    ap.add_argument("--longctx", default="",
                    help="document QA JSONL (text/question/answer_at/target)")
    ap.add_argument("--longctx-limit", type=int, default=0, dest="longctx_limit")
    ap.add_argument("--doc-budget", type=int, default=2048, dest="doc_budget",
                    help="document bytes presented around the answer")
    ap.add_argument("--depth", type=float, default=0.5,
                    help="where the answer sits in the window (eval_window.place "
                         "semantics: the reach placed before the answer)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = a.device
    torch.set_num_threads(1)

    if a.timing_only:
        a.no_quality = True
        a.timing = True
    excluded = set()
    for path in a.exclude_train:
        excluded |= {normalise(r.get("text")) for r in load_rows(path, 0)}
    suites = []
    for spec in a.suite:
        name, _, path = spec.partition("=")
        if not path:
            name, path = os.path.basename(spec), spec
        if not a.no_quality:
            rows = load_rows(path, 0)
            if excluded:
                kept = [r for r in rows if normalise(r.get("text")) not in excluded]
                print("%s: excluded %d row(s) that are in training"
                      % (name, len(rows) - len(kept)), flush=True)
                rows = kept
            suites.append((name, rows if a.limit <= 0 else rows[:a.limit]))
    sweep_rows = []
    if a.sweep and not a.no_quality:
        base = load_rows("/data/ornith-byte/intent/val.jsonl", a.sweep_rows)
        for length in [int(x) for x in a.sweep_lengths.split(",") if x.strip()]:
            wrapped = []
            for row in base:
                text = wrap_to(row.get("text", ""), length, a.sweep_pos)
                if text:
                    wrapped.append({"text": text, "target": row.get("target", "")})
            if wrapped:
                sweep_rows.append(("sweep-%d" % length, wrapped))

    started = time.time()
    results = {}
    for tag, ckpt, win, car, til in (
            ("a", a.ckpt_a, a.window_a, a.carry_a, a.tile_a),
            ("b", a.ckpt_b, a.window_b, a.carry_b, a.tile_b)):
        model, ck, pidx = load_arm(ckpt, dev, win, car, til)
        entry = {"ckpt": ckpt, "window": int(model.window),
                 "carry": int(getattr(model, "win_kv", 0) or 0),
                 "tile": int(model.tile),
                 "trace_format": bool(getattr(model, "trace_format", False)),
                 "steps": int(ck.get("steps") or 0),
                 "weights_sha256": T.weights_sha256(model),
                 "suites": {}}
        for name, rows in suites + sweep_rows:
            entry["suites"][name] = score_arm(model, rows, pidx, a.max_new)
            done = entry["suites"][name]
            print("%s %-12s n=%d exact_tail=%d ce=%s"
                  % (tag, name, len(done),
                     sum(r["exact_tail"] for r in done),
                     round(statistics.fmean([r["ce"] for r in done
                                             if r["ce"] is not None]), 4)
                     if any(r["ce"] is not None for r in done) else None),
                  flush=True)
        if a.longctx:
            doc_rows = longctx_rows(a.longctx, a.longctx_limit)
            entry["longctx"] = score_longctx(
                model, doc_rows, pidx, a.max_new, a.doc_budget, a.depth)
            print("%s longctx n=%d exact=%d visible=%d"
                  % (tag, len(entry["longctx"]),
                     sum(r["exact_tail"] for r in entry["longctx"]),
                     sum(1 for r in entry["longctx"] if r["visible"])),
                  flush=True)
        if a.timing:
            entry["timing"] = measure_timing(
                model, [int(x) for x in a.timing_lengths.split(",") if x.strip()],
                corpus=a.corpus)
            print("%s timing %s" % (tag, entry["timing"]), flush=True)
        results[tag] = entry
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    report = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "elapsed_s": round(time.time() - started, 1),
              "limit": a.limit, "max_new": a.max_new,
              "arms": {a.name_a: results["a"], a.name_b: results["b"]},
              "paired": {}}
    for name, _rows in suites + sweep_rows:
        ra = results["a"]["suites"][name]
        rb = results["b"]["suites"][name]
        pairs = [{"a": x, "b": y, "ce_a": x["ce"], "ce_b": y["ce"],
                  "prompt_bytes": x["prompt_bytes"]}
                 for x, y in zip(ra, rb)]
        report["paired"][name] = summarise(pairs)
    print("\npaired summary (exact on canonical tail, CE over the same bytes)")
    print("%-14s %5s %8s %8s %8s %8s %6s" % ("suite", "n", "A-tail", "B-tail",
                                             "A-raw", "B-raw", "p"))
    for name, block in report["paired"].items():
        allb = block["all"]
        print("%-14s %5d %8s %8s %8s %8s %6s"
              % (name, allb["n"], allb["exact_tail_a"], allb["exact_tail_b"],
                 allb["exact_raw_a"], allb["exact_raw_b"],
                 allb["mcnemar_exact_tail"]["p"]))
    if a.longctx:
        report["paired_longctx"] = longctx_block(results["a"]["longctx"])
        report["paired_longctx_b"] = longctx_block(results["b"]["longctx"])
        print("longctx A %s" % (report["paired_longctx"],))
        print("longctx B %s" % (report["paired_longctx_b"],))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
