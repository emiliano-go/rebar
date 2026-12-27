"""Build the T1 results table from run directories and apply the pre-registered gate.

For each size and seed: looped mean call_set_exact over k=1..4 on heldout_schema, minus the
control's k=1 value. Pass when the mean over seeds is at least `gate.margin` and the family
split does not trail by more than `gate.max_family_drop`. Gate values come from each run's
config, which was written before any run.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _load(run: Path, split: str) -> dict[str, Any] | None:
    path = run / f"eval_{split}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _metric(report: dict[str, Any], metric: str, loops: list[int]) -> float:
    return statistics.fmean(report["per_k"][str(k)][metric] for k in loops)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize T1 runs.")
    parser.add_argument("runs")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    rows = []
    GATES: dict[str, dict[str, Any]] = {}
    by_key: dict[tuple[str, str], dict[str, list[float]]] = {}
    for run in sorted(Path(args.runs).glob("*_s*")):
        cfg_path = run / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        m = cfg["matrix"]
        GATES.setdefault(m["size"], cfg["gate"])
        sch, fam = _load(run, "heldout_schema"), _load(run, "heldout_family")
        if sch is None or fam is None:
            rows.append(f"| {cfg['name']} | pending | | | |")
            continue
        loops = cfg["eval"]["loops"]
        metric = cfg["gate"]["metric"]
        s_val = _metric(sch, metric, loops)
        f_val = _metric(fam, metric, loops)
        rows.append(f"| {cfg['name']} | {s_val:.3f} | {f_val:.3f} | {m['looped_params'] if m['arm']=='looped' else m['control_params']} | {report_k(sch, loops)} |")
        by_key.setdefault((m["size"], m["arm"]), {"schema": [], "family": []})
        by_key[(m["size"], m["arm"])]["schema"].append(s_val)
        by_key[(m["size"], m["arm"])]["family"].append(f_val)
    lines = ["| run | heldout_schema | heldout_family | params | per-k schema |", "|---|---|---|---|---|"]
    lines += rows
    lines += ["", "| size | gate | looped - control (schema) | family drop | verdict |", "|---|---|---|---|---|"]
    for size in ("10m", "30m"):
        L = by_key.get((size, "looped"))
        C = by_key.get((size, "control"))
        if not L or not C or len(L["schema"]) < 3 or len(C["schema"]) < 3:
            lines.append(f"| {size} | pending | | | incomplete |")
            continue
        gap = statistics.fmean(L["schema"]) - statistics.fmean(C["schema"])
        drop = statistics.fmean(C["family"]) - statistics.fmean(L["family"])
        gate = GATES.get(size)
        if gate is None:
            lines.append(f"| {size} | no config | | | incomplete |")
            continue
        margin, max_drop = gate["margin"], gate["max_family_drop"]
        verdict = "PASS" if gap >= margin and drop <= max_drop else "FAIL: drop loops at this size"
        lines.append(f"| {size} | margin {margin:+.2f}, family drop <= {max_drop:.2f} | {gap:+.3f} | {drop:+.3f} | {verdict} |")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


def report_k(report: dict[str, Any], loops: list[int]) -> str:
    return " ".join(f"k{k}={report['per_k'][str(k)]['call_set_exact']:.3f}" for k in loops)


if __name__ == "__main__":
    raise SystemExit(main())
