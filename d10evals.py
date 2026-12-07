"""Every eval row's mean accuracy, so a run's trajectory can be quoted exactly."""
import json


def main() -> None:
    for name in ("d10_p10", "d10_p10_long"):
        with open("/data/ornith-byte/runs/%s.jsonl" % name) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        ev = [r for r in rows if r.get("stage") == "eval"]
        print(name)
        for r in ev:
            acc = {int(k): v for k, v in r["acc"].items()}
            print("   step %6d  mean %.4f  k1 %.3f  k2 %.3f  k10 %.3f"
                  % (r["step"], r["mean"], acc[1], acc[2], acc[10]))


if __name__ == "__main__":
    main()
