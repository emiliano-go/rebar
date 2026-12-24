"""Pre-registered evaluation of the opt-in image organ on real screenshots.

Reads the corpus manifest built by build_corpus.py, runs the organ in four
conditions (image only, image + full text, text only, values only) and writes
one result row per image plus the aggregate table. The thresholds and the
decision rule are fixed in the pre-registration outside the repository; this
script only computes them.

  TMPDIR=/data/agent-work/tmp HF_HOME=/data/agent-work/tmp/hf \
  /data/agent-work/tmp/vision-venv/bin/python \
    research/jepa-rust/image_organ/eval_image_organ.py \
      --root /data/agent-work/tmp/image-organ \
      --out /data/agent-work/tmp/image-organ-results.json
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from organ.canonical_verify import verify  # noqa: E402
from organ.decoder import battery_templates  # noqa: E402
from organ.image_organ import ClipBackend, describe, labels  # noqa: E402

SEED = "20261221"
TEST_FRACTION = 0.30
MIN_CONF = 0.15
MIN_MARGIN = 0.03
TOPK = 5
DECISION = {"action_em": 0.60, "wrong_valid": 0.05, "p95_ms": 350.0}


def split(rows, fraction=TEST_FRACTION):
    """Stratified per-class split, deterministic from the id and SEED."""
    groups = {}
    for row in rows:
        groups.setdefault(row["class_id"], []).append(row)
    dev, test = [], []
    for class_id in sorted(groups):
        group = sorted(groups[class_id], key=lambda r: r["id"])
        random.Random("%s-%s" % (SEED, class_id)).shuffle(group)
        n_test = max(1, int(round(len(group) * fraction)))
        test.extend(group[:n_test])
        dev.extend(group[n_test:])
    return dev, test


def image_path(row, root):
    path = row["image"]
    return path if os.path.isabs(path) else os.path.join(root, path)


def rate(flags):
    flags = list(flags)
    return (sum(1 for f in flags if f) / len(flags)) if flags else 0.0


def p95(values):
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]


def owner_text(row):
    return row.get("command") or ""


def evaluate(rows, root, registry, backend, battery, split_name):
    out = []
    for index, row in enumerate(rows):
        path = image_path(row, root)
        is_oov = row["class_id"] == "none"
        started = time.perf_counter()
        a = describe(path, "", label_set=registry, backend=backend, topk=TOPK,
                     min_conf=MIN_CONF, min_margin=MIN_MARGIN)
        ms = 1000 * (time.perf_counter() - started)
        text = owner_text(row)
        b = (describe(path, text, label_set=registry, backend=backend, topk=TOPK,
                      min_conf=MIN_CONF, min_margin=MIN_MARGIN) if text else None)
        if text:
            c_cmd, c_rec = verify(text, "", battery)
            c_exact = c_rec["mode"] == "verified" and c_cmd == text
            values_text = " ".join(row.get("values") or [])
            d_cmd, d_rec = verify(values_text, "", battery) if values_text else ("", {"mode": "proposal"})
            d_exact = bool(values_text) and d_rec["mode"] == "verified" and d_cmd == text
        else:
            c_exact = d_exact = None
        record = {
            "id": row["id"], "class_id": row["class_id"], "split": split_name,
            "oov": is_oov, "theme": row.get("theme"), "ms": round(ms, 2),
            "a": {k: a[k] for k in ("status", "reason", "class_id", "template",
                                   "command", "mode", "values", "confidence",
                                   "margin", "oov")},
            "a_topk": [t["class_id"] for t in a["topk"]],
            "b": None if b is None else {k: b[k] for k in (
                "status", "reason", "class_id", "template", "command", "mode",
                "values", "confidence", "margin")},
            "c_text_only_exact": c_exact,
            "d_values_only_exact": d_exact,
        }
        if not is_oov:
            record["a_action_ok"] = a["class_id"] == row["class_id"]
            record["a_template_ok"] = a["template"] == row["template"]
            record["a_shortlist_ok"] = row["template"] in [t["template"] for t in a["topk"]]
            record["a_delivered_ok"] = a["status"] == "ok" and a["class_id"] == row["class_id"]
            record["a_wrong_valid"] = a["command"] is not None and a["command"] != text
            record["b_command_ok"] = b is not None and b["command"] == text
            record["b_args_ok"] = bool(
                record["b_command_ok"]
                and (b.get("values") or []) == (row.get("values") or [])
                and all(v in text for v in (row.get("values") or [])))
            record["b_wrong_valid"] = b is not None and b["command"] is not None and b["command"] != text
        else:
            record["oov_false_accept"] = a["command"] is not None
        out.append(record)
        if index % 25 == 0:
            print("  %s %d/%d" % (split_name, index + 1, len(rows)), file=sys.stderr)
    return out


def summarize(records):
    main = [r for r in records if not r["oov"]]
    oov = [r for r in records if r["oov"]]
    summary = {
        "n_main": len(main), "n_oov": len(oov),
        "a_action_em": rate(r["a_action_ok"] for r in main),
        "a_delivered_action_em": rate(r["a_delivered_ok"] for r in main),
        "a_template_em": rate(r["a_template_ok"] for r in main),
        "a_shortlist_recall": rate(r["a_shortlist_ok"] for r in main),
        "a_abstain": rate(r["a"]["status"] != "ok" for r in main),
        "a_wrong_valid": rate(r["a_wrong_valid"] for r in main),
        "b_command_em": rate(r["b_command_ok"] for r in main),
        "b_argument_copy_em": rate(r["b_args_ok"] for r in main),
        "b_abstain": rate(r["b"]["status"] != "ok" for r in main),
        "b_wrong_valid": rate(r["b_wrong_valid"] for r in main),
        "c_text_only_em": rate(r["c_text_only_exact"] for r in main),
        "d_values_only_em": rate(r["d_values_only_exact"] for r in main),
        "p95_ms": p95([r["ms"] for r in main]),
        "median_ms": sorted(r["ms"] for r in main)[len(main) // 2] if main else 0.0,
        "oov_false_accept": rate(r["oov_false_accept"] for r in oov),
        "oov_abstain": rate(r["a"]["status"] != "ok" for r in oov),
    }
    per_class = {}
    for r in main:
        row = per_class.setdefault(r["class_id"], {"n": 0, "action": 0, "delivered": 0,
                                                   "command": 0, "args": 0})
        row["n"] += 1
        row["action"] += int(r["a_action_ok"])
        row["delivered"] += int(r["a_delivered_ok"])
        row["command"] += int(r["b_command_ok"])
        row["args"] += int(r["b_args_ok"])
    summary["per_class"] = {k: {m: (round(v / row["n"], 3) if m != "n" else v)
                               for m, v in row.items()} for k, row in sorted(per_class.items())}
    confusions = {}
    for r in main:
        if not r["a_action_ok"]:
            key = "%s -> %s" % (r["class_id"], r["a"]["class_id"])
            confusions[key] = confusions.get(key, 0) + 1
    summary["confusions"] = dict(sorted(confusions.items(), key=lambda kv: -kv[1])[:12])
    summary["decision"] = {
        "action_em": round(summary["a_action_em"], 4),
        "wrong_valid": round(summary["a_wrong_valid"], 4),
        "p95_ms": summary["p95_ms"],
        "ship": bool(summary["a_action_em"] >= DECISION["action_em"]
                     and summary["a_wrong_valid"] <= DECISION["wrong_valid"]
                     and summary["p95_ms"] <= DECISION["p95_ms"]),
    }
    return summary


def sensitivity(records):
    """Secondary: the threshold pair with the best dev delivered action EM."""
    best = None
    for conf in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for margin in (0.0, 0.03, 0.05, 0.10):
            dev = [r for r in records if r["split"] == "dev" and not r["oov"]]
            score = rate(r["a"]["confidence"] >= conf and r["a"]["margin"] >= margin
                         and r["a"]["class_id"] == r["class_id"] for r in dev)
            if best is None or score > best[0]:
                best = (score, conf, margin)
    if best is None:
        return None
    _, conf, margin = best
    test = [r for r in records if r["split"] == "test" and not r["oov"]]
    return {"min_conf": conf, "min_margin": margin,
            "dev_delivered_action_em": round(best[0], 4),
            "test_delivered_action_em": round(rate(
                r["a"]["confidence"] >= conf and r["a"]["margin"] >= margin
                and r["a"]["class_id"] == r["class_id"] for r in test), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/agent-work/tmp/image-organ")
    ap.add_argument("--out", default="/data/agent-work/tmp/image-organ-results.json")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    with open(os.path.join(args.root, "manifest.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    dev, test = split(rows)
    registry = labels(args.labels)
    battery = battery_templates()
    backend = ClipBackend()
    warm = rows[0]
    describe(image_path(warm, args.root), "", label_set=registry, backend=backend)
    print("registry=%d battery=%d dev=%d test=%d"
          % (len(registry), len(battery), len(dev), len(test)), file=sys.stderr)
    records = []
    for name, group in (("dev", dev), ("test", test)):
        records.extend(evaluate(group, args.root, registry, backend, battery, name))
    result = {"prereg": "/data/agent-work/tmp/image-organ-prereg.txt",
              "seed": SEED, "min_conf": MIN_CONF, "min_margin": MIN_MARGIN, "topk": TOPK,
              "backend": backend.name,
              "splits": {name: summarize([r for r in records if r["split"] == name])
                         for name in ("dev", "test")},
              "sensitivity": sensitivity(records),
              "rows": records}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    for name in ("dev", "test"):
        s = result["splits"][name]
        print("\n[%s] main=%d oov=%d" % (name, s["n_main"], s["n_oov"]))
        print("  A image only : action %.3f (delivered %.3f) template %.3f r@5 %.3f "
              "abstain %.3f wrong-valid %.3f p95 %.1f ms"
              % (s["a_action_em"], s["a_delivered_action_em"], s["a_template_em"],
                 s["a_shortlist_recall"], s["a_abstain"], s["a_wrong_valid"], s["p95_ms"]))
        print("  B image+text : command %.3f arg-copy %.3f abstain %.3f wrong-valid %.3f"
              % (s["b_command_em"], s["b_argument_copy_em"], s["b_abstain"], s["b_wrong_valid"]))
        print("  C text only  : exact %.3f" % s["c_text_only_em"])
        print("  D values only: exact %.3f" % s["d_values_only_em"])
        print("  OOV          : false accept %.3f abstain %.3f"
              % (s["oov_false_accept"], s["oov_abstain"]))
    test = result["splits"]["test"]
    decision = test["decision"]
    print("\ndecision (pre-registered): %s  action %.3f wrong-valid %.3f p95 %.1f"
          % ("SHIP" if decision["ship"] else "STAY", decision["action_em"],
             decision["wrong_valid"], decision["p95_ms"]))
    print("sensitivity (secondary): %s" % result["sensitivity"])
    print("per class (test): %s" % json.dumps(test["per_class"], sort_keys=True))
    print("top confusions (test): %s" % json.dumps(test["confusions"], sort_keys=True))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
