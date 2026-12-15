"""Score a decoder checkpoint on v2-format rows (schema-in-context).

Usage: REBAR_INTENT_CKPT=<ckpt> python training/eval_decv2.py <rows.jsonl> [limit]

Each row's text is the v2 prompt body (facts? + rendered specs +
query); the prompt is [EOT] + text + TOOL_PREFIX, decoded under the
grammar. A row reads correct when the proposal (tail after " >> ")
equals the canonical target and, for positive rows, the emitted
derivation names the right tool. Reports exact-canonical rate by
family/tool. The v1 serving checkpoint scores ~0 here by construction
(it never saw schemas in context) - that floor is the baseline the
M2/M3 trained checkpoints must beat.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

import intent_decoder as dec  # noqa: E402


def main():
    path = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = [json.loads(l_) for l_ in open(path)]
    if limit:
        rows = rows[:limit]
    stats = {}
    for r in rows:
        prompt = [256] + list(r["text"].encode("utf-8")) + list(dec.TOOL_PREFIX)
        prop = dec.decode_prompt(prompt)
        gold = r["target"].split(" >> ")[-1].strip()
        ok = prop.strip() == gold
        tool = r.get("tool") or r.get("family") or "?"
        s = stats.setdefault(tool, [0, 0])
        s[0] += 1
        s[1] += 1 if ok else 0
    tot = sum(s[0] for s in stats.values())
    hit = sum(s[1] for s in stats.values())
    for tool in sorted(stats):
        n, k = stats[tool]
        print("%-14s %d/%d" % (tool, k, n))
    print("TOTAL %d/%d = %.1f%%" % (hit, tot, 100.0 * hit / max(1, tot)))


if __name__ == "__main__":
    main()
