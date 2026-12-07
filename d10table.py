"""Print the depth curves that section 66 quotes, straight from the JSONL logs."""
import json


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def final(path):
    r = [x for x in rows(path) if x.get("stage") == "final"]
    return r[-1]


def curve(name):
    r = final("/data/ornith-byte/runs/%s.jsonl" % name)
    acc = {int(k): v for k, v in r["acc"].items()}
    ks = sorted(acc)
    vals = [acc[k] for k in ks]
    return vals, sum(vals) / len(vals), r


def main() -> None:
    for name in ("d10_p1", "d10_p10", "d10_p10_long"):
        vals, mean, r = curve(name)
        print("%-13s n=%d  k=1..%d  %s  mean %.4f  elapsed %ss"
              % (name, len(vals), len(vals),
                 " ".join("%.3f" % v for v in vals), mean, r.get("elapsed_s")))
    # compute-normalised: pass-steps = steps x passes
    for name, steps, passes in (("d10_p1", 48000, 1), ("d10_p10", 4800, 10),
                                ("d10_p10_long", 14400, 10)):
        _v, mean, _r = curve(name)
        print("%-13s %6d pass-steps  mean %.4f  mean per 1k pass-steps %.5f"
              % (name, steps * passes, mean, mean / (steps * passes / 1000)))


if __name__ == "__main__":
    main()
