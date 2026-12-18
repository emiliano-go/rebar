"""The documented numbers come from one file, so this suite proves the file rules them.

M1 the source is complete: every required category, every required field per
   metric, no pending metric carrying a made-up value, no duplicate id.
M2 every marked number in the docs matches the source (the drift gate).
M3 the gate can fail: a changed value, an unknown marker, an unclosed marker
   and a broken source each produce a failure rather than a pass.
M4 the withdrawn 857 tok/s README claim is gone: the page now cites the
   recorded full-window figure instead of an unsourced one.
I1 the inventory ledger covers every hand-written markdown page.
I2 a numeric literal added to prose fails until it is migrated or the ledger
   is updated deliberately, so no page carries an undocumented number.
"""

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen_metrics  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)
        if detail:
            print("      " + str(detail)[:600])


def base_data():
    with open(os.path.join(REPO, "docs", "metrics.json")) as fh:
        return json.load(fh)


def temp_repo(data, readme):
    root = tempfile.mkdtemp(prefix="metrics-docs-")
    os.makedirs(os.path.join(root, "docs"))
    with open(os.path.join(root, "docs", "metrics.json"), "w") as fh:
        json.dump(data, fh, indent=1)
    with open(os.path.join(root, "README.md"), "w") as fh:
        fh.write(readme)
    return root


def main():
    data = base_data()

    # M1: the source as committed is complete.
    problems = gen_metrics.validate(data)
    check("M1 metrics.json validates", not problems, problems)
    def in_category(mid, cat):
        return mid.split(".", 1)[0] in (cat, cat.replace("-", "_"))

    check("M1 every category has a metric",
          all(any(in_category(mid, cat) for mid in data["metrics"])
              for cat in gen_metrics.CATEGORIES))
    pending = {mid: m for mid, m in data["metrics"].items() if m["status"] == "pending"}
    check("M1 pending metrics carry no value",
          all(m["value"] is None for m in pending.values()), sorted(pending))
    check("M1 the source records at least one pending metric honestly",
          bool(pending), "no metric is marked pending")

    # M2: the drift gate passes on the checkout.
    report = gen_metrics.run(root=REPO)
    check("M2 docs match metrics.json", report["code"] == 0,
          {"drift": report["drift"][:5], "problems": report["problems"][:5]})
    check("M2 the gate actually covers marked numbers", report["markers"] > 0,
          "no markers found: the gate would pass vacuously")

    ledger_path = os.path.join(REPO, gen_metrics.INVENTORY_REL)
    with open(ledger_path) as fh:
        ledger = json.load(fh)
    current = gen_metrics.inventory(REPO)
    check("I1 the inventory covers every hand-written markdown page",
          bool(current["files"]) and set(current["files"]) == set(ledger["files"]),
          sorted(set(current["files"]) ^ set(ledger["files"])))
    check("I2 no un-migrated literal drifted", not gen_metrics.inventory_diff(current, ledger),
          gen_metrics.inventory_diff(current, ledger)[:3])

    with open(os.path.join(REPO, "README.md")) as fh:
        readme = fh.read()

    # M3: each way the gate could be vacuous is exercised.
    bad = base_data()
    first = "decode.rust.full_tok_s"
    bad["metrics"][first]["value"] = "999999"
    root = temp_repo(bad, readme)
    try:
        rep = gen_metrics.run(root=root)
        check("M3 a changed value is drift", rep["code"] == 1 and bool(rep["drift"]),
              {"code": rep["code"], "drift": rep["drift"][:2]})
        # --write repairs exactly the marked number. The inventory ledger is
        # regenerated because this copy never carried one.
        gen_metrics.run(root=root, write=True)
        gen_metrics.run(root=root, update_inventory=True)
        rep = gen_metrics.run(root=root)
        check("M3 --write repairs the drift", rep["code"] == 0,
              {"drift": rep["drift"][:2], "inventory": rep["inventory_drift"][:2]})
    finally:
        shutil.rmtree(root)

    broken = base_data()
    del broken["metrics"][first]["source"]
    check("M3 a missing required field is refused",
          any("source" in p for p in gen_metrics.validate(broken)))
    broken = base_data()
    broken["metrics"][first]["status"] = "pending"
    check("M3 pending with a value is refused",
          any("pending" in p for p in gen_metrics.validate(broken)))
    broken = base_data()
    broken["metrics"][first]["status"] = "imagined"
    check("M3 an unknown status is refused",
          any("status" in p for p in gen_metrics.validate(broken)))
    broken = base_data()
    broken["categories"] = [c for c in broken["categories"] if c != "reasoning"]
    check("M3 a missing category is refused",
          any("reasoning" in p for p in gen_metrics.validate(broken)))

    root = temp_repo(base_data(), "a number <!--m:no.such.metric-->1<!--/m-->\n")
    try:
        rep = gen_metrics.run(root=root)
        check("M3 an unknown marker id is refused",
              rep["code"] == 1 and any("unknown metric" in p for p in rep["problems"]),
              rep["problems"])
    finally:
        shutil.rmtree(root)

    root = temp_repo(base_data(), "an unclosed <!--m:%s-->1\n" % first)
    try:
        rep = gen_metrics.run(root=root)
        check("M3 an unclosed marker is refused",
              rep["code"] == 1 and any("unclosed" in p for p in rep["problems"]),
              rep["problems"])
    finally:
        shutil.rmtree(root)

    # I1/I2 on a copy: a number added after the ledger was written must fail.
    data_now = base_data()
    rendered = gen_metrics.render(
        "decode.rust.full_tok_s",
        data_now["metrics"]["decode.rust.full_tok_s"])
    prose = ("the decoder records <!--m:decode.rust.full_tok_s-->%s<!--/m--> tok/s\n"
             % rendered)
    root = temp_repo(base_data(), prose)
    try:
        os.makedirs(os.path.join(root, "docs", "_generated"))
        with open(os.path.join(root, gen_metrics.INVENTORY_REL), "w") as fh:
            json.dump(gen_metrics.inventory(root), fh)
        rep = gen_metrics.run(root=root)
        check("I2 a clean page passes the inventory", rep["code"] == 0,
              rep["inventory_drift"])
        with open(os.path.join(root, "README.md"), "a") as fh:
            fh.write("and 77 widgets\n")
        rep = gen_metrics.run(root=root)
        check("I2 a new prose number fails the inventory",
              rep["code"] == 1 and any(row["literal"] == "77" for row in rep["inventory_drift"]),
              {"code": rep["code"], "drift": rep["inventory_drift"]})
    finally:
        shutil.rmtree(root)

    # M4: the stale duplicate claim is gone from the README.
    check("M4 README no longer claims 857 tok/s", "857 tokens per second" not in readme)
    check("M4 README cites the recorded full-window decode",
          "decode.rust.full_tok_s" in readme)

    print()
    if FAILS:
        print("METRICS-DOCS-FAILED %d" % len(FAILS))
        return 1
    print("METRICS-DOCS-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
