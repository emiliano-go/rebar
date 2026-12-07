"""Pass agreement in the ten-pass arms: do ten passes say ten different things?"""
import json


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    for name in ("d10_p10", "d10_p10_long"):
        ev = [r for r in rows("/data/ornith-byte/runs/%s.jsonl" % name)
              if r.get("stage") == "eval"]
        last = ev[-1]
        pa = last["pass_agree"]
        flat = [v for k, vs in pa.items() for v in vs]
        print(name, "step", last["step"], "pairs", len(flat),
              "min %.4f max %.4f mean %.4f" % (min(flat), max(flat), sum(flat) / len(flat)))
        print("   by pass index:", {k: round(sum(v) / len(v), 3) for k, v in pa.items()})
        tr = [r for r in rows("/data/ornith-byte/runs/%s.jsonl" % name)
              if r.get("stage") == "train"]
        means = [(r["step"], round(r["pass_agree"], 3)) for r in tr[:: max(1, len(tr) // 6)]]
        print("   train pass_agree:", means)


if __name__ == "__main__":
    main()
