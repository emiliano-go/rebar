"""Measure CopySpec on the real 3.08M intent arm and the intent traces.

For each validation row: greedy baseline decode and CopySpec decode of the same
prompt, byte-for-byte parity, draft acceptance per position, and CPU time.

Run from the repository root:

    TMPDIR=/data/agent-work/tmp .venv/bin/python \
        research/testing/super-transformers/copyspec/run_copyspec.py \
        --rows 150 --k 4 --out research/testing/super-transformers/copyspec/results-k4.json

CPU-only by construction: the arm is loaded on cpu and torch runs with
REBAR_EVAL_THREADS (default 1) threads.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for p in (REBAR, os.path.join(REBAR, "training"), os.path.join(REBAR, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import intent_core  # noqa: E402
import train_intent as trainer  # noqa: E402
from copyspec import NgramDrafter, baseline_decode, self_check, spec_decode  # noqa: E402

EOT = 256
TOOL_PREFIX = b"\ntool> "
STOP = {EOT, 10}


def rows_of(path, limit):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def summarise(per_row, rounds, k):
    drafted = sum(r["drafted"] for r in rounds)
    accepted = sum(r["accepted"] for r in rounds)
    emitted = sum(r["emitted"] for r in rounds)
    reached = [0] * max(1, k - 1)
    matched = [0] * max(1, k - 1)
    for r in rounds:
        for i in range(r["drafted"]):
            reached[i] += 1
            matched[i] += 1 if r["matched"][i] else 0
    hist = {}
    for r in rounds:
        key = "%d/%d" % (r["accepted"], r["drafted"])
        hist[key] = hist.get(key, 0) + 1
    orders = {}
    for r in rounds:
        for i, o in enumerate(r["orders"]):
            cell = orders.setdefault(str(o), {"drafted": 0, "accepted": 0})
            cell["drafted"] += 1
            if i < r["accepted"]:
                cell["accepted"] += 1
    base_cpu = sum(r["base_cpu"] for r in per_row)
    spec_cpu = sum(r["spec_cpu"] for r in per_row)
    base_wall = sum(r["base_wall"] for r in per_row)
    spec_wall = sum(r["spec_wall"] for r in per_row)
    base_bytes = sum(r["base_len"] for r in per_row)
    return {
        "rows": len(per_row),
        "k": k,
        "parity_rows": sum(1 for r in per_row if r["parity"]),
        "baseline_bytes": base_bytes,
        "spec_bytes": sum(r["spec_len"] for r in per_row),
        "rounds": len(rounds),
        "drafted": drafted,
        "accepted": accepted,
        "acceptance": round(accepted / drafted, 4) if drafted else None,
        "emitted": emitted,
        "draft_share_of_emitted": round(accepted / emitted, 4) if emitted else None,
        "mean_emitted_per_round": round(emitted / len(rounds), 4) if rounds else None,
        "per_position_acceptance": [
            round(m / n, 4) if n else None for m, n in zip(matched, reached)],
        "positions_reached": reached,
        "accept_histogram": dict(sorted(hist.items())),
        "by_order": orders,
        "baseline_cpu_s": round(base_cpu, 3),
        "spec_cpu_s": round(spec_cpu, 3),
        "cpu_speedup": round(base_cpu / spec_cpu, 3) if spec_cpu else None,
        "baseline_wall_s": round(base_wall, 3),
        "spec_wall_s": round(spec_wall, 3),
        "wall_speedup": round(base_wall / spec_wall, 3) if spec_wall else None,
        "baseline_bytes_per_cpu_s": round(base_bytes / base_cpu, 1) if base_cpu else None,
        "spec_bytes_per_cpu_s": round(
            sum(r["spec_len"] for r in per_row) / spec_cpu, 1) if spec_cpu else None,
        "room_limited_rounds": sum(1 for r in rounds if r["room_limited"]),
        "rounds_without_draft": sum(1 for r in rounds if r["drafted"] == 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt")
    ap.add_argument("--val", default="/data/ornith-byte/intent/val.jsonl")
    ap.add_argument("--rows", type=int, default=150)
    ap.add_argument("--row-ids", default="", dest="row_ids",
                    help="comma-separated 0-based row indices to decode instead of --rows")
    ap.add_argument("--k", type=int, default=4, help="verify width (drafts at most k-1)")
    ap.add_argument("--max-new", type=int, default=120, dest="max_new")
    ap.add_argument("--orders", default="8,6,4")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.set_num_threads(max(1, a.threads))
    dev = "cpu"
    orders = tuple(int(x) for x in a.orders.split(",") if x.strip())
    model, ck, _kw, _pidx = intent_core.load_model(
        a.ckpt, dev, pointer_head=None, copy_ngram=None)
    model.eval()
    with torch.no_grad():
        gate = self_check(model)
    print("rollback gate (max abs gap, all must be ~0): %s" % gate, flush=True)
    if max(gate.values()) > 1e-4:
        raise SystemExit("SpecStepper rollback gate failed: %s" % gate)
    rows = rows_of(a.val, a.rows)
    if a.row_ids:
        want = [int(x) for x in a.row_ids.split(",") if x.strip()]
        rows = [rows[i] for i in want]
    started = time.time()
    per_row = []
    all_rounds = []
    for i, row in enumerate(rows):
        text = row.get("text", "")
        prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
        # Interleave the two decodes per row so drift hits both.
        t = time.process_time(); w = time.perf_counter()
        base = baseline_decode(model, prompt, a.max_new, STOP)
        base_cpu = time.process_time() - t; base_wall = time.perf_counter() - w
        t = time.process_time(); w = time.perf_counter()
        drafter = NgramDrafter(orders)
        spec, rounds = spec_decode(model, prompt, a.max_new, STOP, drafter, k=a.k)
        spec_cpu = time.process_time() - t; spec_wall = time.perf_counter() - w
        all_rounds.extend(rounds)
        per_row.append({
            "i": i,
            "text": text,
            "target": row.get("target", ""),
            "base": base.decode("utf-8", "replace"),
            "spec": spec.decode("utf-8", "replace"),
            "parity": base == spec,
            "base_len": len(base), "spec_len": len(spec),
            "base_cpu": base_cpu, "spec_cpu": spec_cpu,
            "base_wall": base_wall, "spec_wall": spec_wall,
        })
        if (i + 1) % 25 == 0:
            print("  %d/%d  parity %d  acceptance %.3f  cpu speedup %.2fx"
                  % (i + 1, len(rows),
                     sum(1 for r in per_row if r["parity"]),
                     (sum(r["accepted"] for r in all_rounds)
                      / max(1, sum(r["drafted"] for r in all_rounds))),
                     (sum(r["base_cpu"] for r in per_row)
                      / max(1e-9, sum(r["spec_cpu"] for r in per_row)))),
                  flush=True)
    summary = summarise(per_row, all_rounds, a.k)
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary["rollback_gate"] = gate
    summary["args"] = vars(a)
    summary["weights_sha256"] = trainer.weights_sha256(model)
    summary["rows_sha"] = trainer.rows_digest(rows)
    summary["mismatches"] = [
        {"i": r["i"], "text": r["text"], "base": r["base"], "spec": r["spec"]}
        for r in per_row if not r["parity"]][:10]
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "rows": per_row}, handle, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
