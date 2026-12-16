"""The distillation loop, end to end: rows -> training set -> arm -> battery -> gate.

`distill.py` owns the two ends of the loop: `rows()` turns the capture journal
into accepted-repair pairs, and `decide()` is the promotion gate. `training/
train_intent.py` owns the middle: it fine-tunes an arm from `train.jsonl` /
`val.jsonl`. This module is the glue, and nothing else - every stage calls the
existing implementation instead of growing a second one.

Commands:
  export --journal P --out P
      accepted repairs via `distill.rows`, one JSONL row per pair. A row is
      kept only when the journal recorded the replay outcome beside the
      accepted proposal, written as `check` (status/tool/action): an accepted
      repair with no recorded outcome cannot be checked, so it is not a
      training row.
  train --rows P --base CKPT --out CKPT --steps N [--window W]
      stage the rows as the trainer's `{text,target}` JSONL and run
      `training/train_intent.py` on them (CPU, batch 1).
  score --ckpt P [--out P]
      replay the paraphrase battery with this checkpoint as the serving
      decoder and write the recall/precision pair `decide()` reads.
  decide --incumbent R.json --candidate R.json [--moments M.json] [--promote CKPT]
      call `distill.decide`, print the verdict and reasons, and (optionally)
      write the pointer when the verdict is promote.

Run: python tool_system/distill_pipeline.py <command> ...
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import distill  # noqa: E402

TRAINER = os.path.join(ROOT, "training", "train_intent.py")
CHECK_KEYS = ("status", "tool", "action")
# What training/train_intent.py reads: intent_build.enc() encodes row["text"]
# and row["target"] (training/intent_build.py:15), train.jsonl at
# training/train_intent.py:1398 and val.jsonl at :1465.
TRAIN_ROW_FORMAT = ('{"text": <prompt>, "target": <accepted repair>} '
                    "- one JSON object per line")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_rows(journal=None):
    """Accepted repairs that carry the replay outcome, as pipeline rows.

    The accepted pairs come from `distill.rows` (deduped, accepted only). The
    `check` beside each one is the replay the journal recorded for that pair:
    the fields the battery's gold contract compares (`status`, `tool`,
    `action`). A pair with no replay has nothing to check it against and is
    skipped rather than trained on blind.
    """
    import rebartools.capture as capture
    base = distill.rows(journal=journal or None)
    checks = {}
    for e in capture.read(journal or None):
        if e.get("verdict") != capture.ACCEPTED:
            continue
        text = (e.get("text") or "").strip()
        prop = (e.get("proposal") or "").strip()
        replay = e.get("replay") or {}
        check = {k: replay[k] for k in CHECK_KEYS if replay.get(k)}
        if text and prop and check:
            checks.setdefault((text.lower(), prop.lower()), check)
    out = []
    for r in base:
        text = str(r.get("text") or "").strip()
        target = str(r.get("target") or "").strip()
        check = checks.get((text.lower(), target.lower()))
        if not text or not target or not check:
            continue
        out.append({"prompt": text, "target": target, "check": check})
    return out


def cmd_export(journal, out):
    rows = export_rows(journal)
    write_jsonl(out, rows)
    print(json.dumps({"rows": len(rows), "out": out,
                      "min_moments": distill.MIN_MOMENTS,
                      "clears_min_moments": len(rows) >= distill.MIN_MOMENTS},
                     indent=2))
    return 0


def trainer_rows(raw):
    """Map pipeline rows to the trainer's `{text,target}` rows.

    Returns (rows, bad): `bad` is the first row that is not trainer-shaped.
    `prompt` is accepted as an alias for `text`; every other key (`check`
    included) is dropped because the trainer ignores it.
    """
    rows, bad = [], None
    for r in raw:
        text = r.get("text") if r.get("text") is not None else r.get("prompt")
        target = r.get("target")
        if (not isinstance(text, str) or not text.strip()
                or not isinstance(target, str) or not target.strip()):
            bad = bad if bad is not None else r
            continue
        rows.append({"text": text.strip(), "target": target.strip()})
    return rows, bad


def cmd_train(rows_path, base, out, steps, window=None):
    raw = read_jsonl(rows_path)
    rows, bad = trainer_rows(raw)
    if bad is not None or not rows:
        sys.stderr.write("distill_pipeline: %s is not a trainer file\n"
                         % rows_path)
        if bad is not None:
            sys.stderr.write("  first bad row: %s\n"
                             % json.dumps(bad, ensure_ascii=False))
        sys.stderr.write("  training/train_intent.py expects %s\n"
                         % TRAIN_ROW_FORMAT)
        return 2
    if int(steps) < 2:
        # --save-every is mandatory and must satisfy 0 < N < --steps
        # (train_intent.py:1054-1059, checked at :1108), so one step is not a
        # run the trainer accepts.
        sys.stderr.write("distill_pipeline: train_intent.py needs --steps >= 2 "
                         "(it requires 0 < --save-every < --steps)\n")
        return 2
    data = tempfile.mkdtemp(prefix="rebar_distill_rows_")
    write_jsonl(os.path.join(data, "train.jsonl"), rows)
    # val.jsonl is read unconditionally (train_intent.py:1465): the tail fifth,
    # and at least one row, so a one-row export can still be trained.
    n_val = max(1, len(rows) // 5)
    write_jsonl(os.path.join(data, "val.jsonl"), rows[-n_val:])
    parent = os.path.dirname(os.path.abspath(out))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    cmd = [sys.executable, TRAINER,
           "--data", data, "--ckpt", base, "--out", out,
           "--steps", str(int(steps)),
           "--save-every", str(max(1, min(100, int(steps) // 4))),
           "--device", "cpu", "--batch", "1", "--seq", "256",
           "--runlog", os.path.join(data, "runs.jsonl")]
    if window:
        # A window that disagrees with the arm's own geometry is refused
        # unless --allow-regauge (train_intent.py:883-887); widening is the
        # point of this arm, so the caller's --window is taken as meant.
        cmd += ["--window", str(int(window)), "--carry", str(int(window)),
                "--allow-regauge"]
    print(json.dumps({"trainer": TRAINER, "rows": len(rows),
                      "data": data, "argv": cmd}, indent=2))
    sys.stdout.flush()
    return subprocess.call(cmd)


def battery_score(ckpt):
    """Score the paraphrase battery with `ckpt` as the serving decoder.

    The battery's own `score()` replays every item through a fresh ToolCtl
    (paraphrase_battery.py:226). Pointing REBAR_INTENT_CKPT at the checkpoint
    and turning the decoder on is what makes that replay the checkpoint's,
    not the rules-only handler's: the doorman's abstention goes to
    `_intent_fallback` (core_py/fallback.py:215) which decodes with this arm.
    """
    p = os.path.abspath(os.path.expanduser(str(ckpt)))
    if not os.path.isfile(p):
        raise SystemExit("distill_pipeline: no checkpoint at %s" % p)
    keys = ("REBAR_DECODER", "REBAR_INTENT_CKPT", "REBAR_CAPTURE")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["REBAR_DECODER"] = "1"
        os.environ["REBAR_INTENT_CKPT"] = p
        os.environ.pop("REBAR_CAPTURE", None)  # scoring is not a capture turn
        import paraphrase_battery as PB
        got = PB.score()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"ckpt": p,
            "recall": got["recall"], "recall_total": got["recall_total"],
            "precision": got["precision"],
            "precision_total": got["precision_total"]}


def cmd_score(ckpt, out=""):
    rep = battery_score(ckpt)
    if out:
        parent = os.path.dirname(os.path.abspath(out))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(out, "w") as fh:
            json.dump(rep, fh, indent=1)
            fh.write("\n")
    print(json.dumps(rep, indent=2))
    return 0


def _load(path):
    if not path:
        return {}
    try:
        with open(path) as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def cmd_decide(incumbent, candidate, moments="", promote=""):
    rep = distill.decide(_load(moments), _load(incumbent), _load(candidate))
    out = dict(rep)
    if promote:
        out["promoted"] = (distill.promote(promote) if rep["promote"]
                           else {"ok": False, "reason": "refused"})
    print(json.dumps(out, indent=2))
    ok = rep["promote"] and (not promote or out["promoted"].get("ok"))
    return 0 if ok else 1


def _parser():
    ap = argparse.ArgumentParser(prog="distill_pipeline.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="accepted repairs -> JSONL")
    e.add_argument("--journal", required=True)
    e.add_argument("--out", required=True)
    t = sub.add_parser("train", help="fine-tune an arm on exported rows")
    t.add_argument("--rows", required=True)
    t.add_argument("--base", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--window", type=int, default=None)
    s = sub.add_parser("score", help="paraphrase battery against a checkpoint")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="")
    d = sub.add_parser("decide", help="the promotion gate")
    d.add_argument("--incumbent", required=True)
    d.add_argument("--candidate", required=True)
    d.add_argument("--moments", default="")
    d.add_argument("--promote", default="")
    return ap


def main(argv=None):
    a = _parser().parse_args(argv)
    if a.cmd == "export":
        return cmd_export(a.journal, a.out)
    if a.cmd == "train":
        return cmd_train(a.rows, a.base, a.out, a.steps, a.window)
    if a.cmd == "score":
        return cmd_score(a.ckpt, a.out)
    if a.cmd == "decide":
        return cmd_decide(a.incumbent, a.candidate, a.moments, a.promote)
    return 2


if __name__ == "__main__":
    sys.exit(main())
