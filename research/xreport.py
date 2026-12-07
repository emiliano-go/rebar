"""Read finished run jsonls and print the table a report section needs.

Every number in a section that comes from a run comes through here, so a
transcription slip shows up as a diff instead of surviving into the report.

Usage:
  xreport.py ts768_stair ts768_band
  xreport.py --all
  xreport.py --traj ts768_stair ts768_band   # eval trajectory, not the final row

Reading one file is a one-liner; the reason this exists is the three things a
hand read gets wrong: a file with several runs in it (takes the last init),
a file whose final record never got written (crashed or still training), and
a `val2` that is present on one arm and absent on its comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = Path("/data/ornith-byte/runs")


def split_runs(lines: list[dict]) -> list[list[dict]]:
    """A second `init` starts a new run in the same file (see rebar/runs.py)."""
    out: list[list[dict]] = []
    for rec in lines:
        if rec.get("stage") == "init" or not out:
            out.append([])
        out[-1].append(rec)
    return out


def distances(rec: dict) -> dict[str, float]:
    """xctx.py logs {"acc": {"32": .., "byte_32": .., ...}} keyed by distance."""
    return {k: v for k, v in (rec.get("acc") or {}).items() if not k.startswith("byte_")}


def read(name: str) -> dict:
    path = RUNS / f"{name}.jsonl"
    if not path.exists():
        return {"name": name, "error": "no jsonl"}
    lines = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    runs = split_runs(lines)
    run = runs[-1]
    init = next((r for r in run if r.get("stage") == "init"), {})
    final = next((r for r in run if r.get("stage") == "final"), None)
    evals = [r for r in run if r.get("stage") == "eval"]
    last_train = next(
        (r for r in reversed(run) if r.get("stage") == "train"), {}
    )
    # four schemas in this repo: xcode logs a loss under "val", xctx logs reach by
    # distance ("dmax" in init), xcarry logs a per-column answer plus a flip score,
    # and the rest log accuracy by width or k.
    if final and "flip" in final:
        kind = "carry"
    elif any("val" in e for e in evals):
        kind = "loss"
    elif "dmax" in init:
        kind = "reach"
    else:
        kind = "acc"
    return {
        "name": name,
        "n_runs": len(runs),
        "kind": kind,
        "init": init,
        "eval": evals,
        "final": final,
        "last_train": last_train,
        "crashed": final is None,
    }


def cell(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def final_table(rows: list[dict]) -> str:
    """One table per log schema; a shared shape would have to drop columns."""
    out: list[str] = []
    loss = [r for r in rows if r.get("kind") == "loss" or "error" in r]
    reach = [r for r in rows if r.get("kind") == "reach"]
    bykey = [r for r in rows if r.get("kind") == "acc"]
    carry = [r for r in rows if r.get("kind") == "carry"]
    if loss:
        out.append(
            "| arm | seq | anchor | steps | ce_byte | bpb | val2 ce_byte | val2 bpb "
            "| bytes_seen | elapsed_s |"
        )
        out.append("|" + "---|" * 10)
        for r in loss:
            if "error" in r:
                out.append(f"| {r['name']} | {r['error']} | | | | | | | | |")
                continue
            i, f = r["init"], r["final"] or {}
            v = f.get("val") or {}
            v2 = f.get("val2") or {}
            mark = "" if not r["crashed"] else " (no final)"
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    r["name"] + mark,
                    cell(i.get("seq")),
                    cell(i.get("anchor", "block64")),
                    cell(f.get("steps", r["last_train"].get("step"))),
                    cell(v.get("ce_byte")),
                    cell(v.get("bits_per_byte")),
                    cell(v2.get("ce_byte")),
                    cell(v2.get("bits_per_byte")),
                    cell(f.get("bytes_seen")),
                    cell(f.get("elapsed_s"), 1),
                )
            )
    if reach:
        if out:
            out.append("")
        ds = sorted({d for r in reach for d in distances(r["final"] or {})}, key=int)
        out.append("| arm | seq | window | win_kv | dmax | elapsed_s | " + " | ".join(f"acc@{d}" for d in ds) + " |")
        out.append("|" + "---|" * (6 + len(ds)))
        for r in reach:
            i, f = r["init"], r["final"] or {}
            acc = distances(f)
            mark = "" if not r["crashed"] else " (no final)"
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    r["name"] + mark,
                    cell(i.get("seq")),
                    cell(i.get("window")),
                    cell(i.get("win_kv")),
                    cell(i.get("dmax")),
                    cell(f.get("elapsed_s"), 1),
                    " | ".join(cell(acc.get(d)) for d in ds),
                )
            )
    if carry:
        if out:
            out.append("")
        out.append("| arm | mode | width | exact | weakest col | flip n | flip exact "
                   "| flip weakest | params | bytes | elapsed_s |")
        out.append("|" + "---|" * 11)
        for r in carry:
            f = r["final"] or {}
            col = f.get("col") or []
            flip = f.get("flip") or {}
            fcol = flip.get("col") or []
            mark = "" if not r["crashed"] else " (no final)"
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    r["name"] + mark,
                    cell(f.get("mode")),
                    cell(f.get("width")),
                    cell(f.get("exact")),
                    cell(min(col)) if col else "-",
                    cell(flip.get("n")),
                    cell(flip.get("exact")),
                    cell(min(fcol)) if fcol else "-",
                    cell(f.get("params")),
                    cell(f.get("supervised_bytes")),
                    cell(f.get("elapsed_s"), 1),
                )
            )
    if bykey:
        if out:
            out.append("")
        keys = sorted({k for r in bykey for k in distances(r["final"] or {})}, key=lambda s: int(s) if s.isdigit() else s)
        out.append("| arm | " + " | ".join(f"acc@{k}" for k in keys) + " |")
        out.append("|" + "---|" * (len(keys) + 1))
        for r in bykey:
            f = r["final"] or {}
            a = distances(f)
            mark = "" if not r["crashed"] else " (no final)"
            out.append(f"| {r['name']}{mark} | " + " | ".join(cell(a.get(k)) for k in keys) + " |")
    return "\n".join(out)


def traj_table(rows: list[dict]) -> str:
    loss = [r for r in rows if r.get("kind") == "loss" and "error" not in r]
    if not loss:
        return ""
    steps = sorted({e["step"] for r in loss for e in r["eval"]})
    out = ["| arm | " + " | ".join(str(s) for s in steps) + " |", "|" + "---|" * (len(steps) + 1)]
    for r in loss:
        by = {e["step"]: (e.get("val") or {}) for e in r["eval"]}
        cells = [cell((by.get(s) or {}).get("ce_byte")) for s in steps]
        out.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--traj", action="store_true")
    a = ap.parse_args()
    names = a.arms
    if a.all:
        names = sorted(p.stem for p in RUNS.glob("*.jsonl"))
    if not names:
        ap.error("name an arm or pass --all")
    rows = [read(n) for n in names]
    for r in rows:
        if "error" not in r and r["n_runs"] > 1:
            print(f"# {r['name']}: {r['n_runs']} runs in one file, showing the last\n")
        if "error" not in r and r["crashed"]:
            print(f"# {r['name']}: no final record (crashed or still training)\n")
    print(final_table(rows))
    if a.traj:
        print()
        print(traj_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
