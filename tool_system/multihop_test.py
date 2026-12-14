"""Context-dependent sales queries resolved through the facts graph.

"Give me the sales of Solar's provider" needs two reads no single-step
path makes: Solar's provider is Solaris LTD (a taught relation), and
Solaris LTD's sales are its invoice records. _multihop_answer walks
the facts store (alias edges from plain titles, relation edges from
possessive titles), expanding aliases when a direct edge is missing,
then sums invoices for the resolved entity - with every hop cited in
`rationale`. Missing, ambiguous, or cyclic links abstain naming the
step that stopped. Gates here pin each of those behaviours plus the
ordinary-turn regression.
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: F401  before the engine puts model/ on sys.path

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-52s %s %s" % (name, "ok" if ok else "FAIL",
                          "" if ok else str(detail)[:120]), flush=True)


def fresh(invoices=()):
    import paraphrase_battery as PB
    from rebartools.tool_ctl import ToolCtl
    root = "/tmp/rebar_multihop_item"
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    json.dump(list(invoices), open(os.path.join(user, "invoices.json"), "w"))
    for _ in range(20):
        try:
            return root, ToolCtl(user="default", data=root)
        except ValueError as e:
            missing = re.findall(r"archive file '([^']+)'", str(e))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    json.dump([], open(p, "w"))
    raise RuntimeError("registry still invalid after seeding")


def inv(i, title, amount):
    return {"id": "i%d" % i, "title": title, "amount": amount,
            "due": "2026-12-20", "done": True}


def ask(ctl, text):
    r = ctl.handle(text)
    if r.get("status") == "pending_confirm":
        r = ctl.handle("confirm")
    return r


def sales_of(r):
    recs = r.get("records") or []
    return recs[0].get("sales") if recs else None


def main():
    solar_inv = [inv(1, "Solaris LTD invoice A", 100),
                 inv(2, "Solaris LTD invoice B", 250),
                 inv(3, "OtherCorp invoice", 999)]

    # 1. alias: "Solar" is Solaris LTD
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar is Solaris LTD")
    r = ask(ctl, "what are the sales of Solar")
    gate("alias sales summed", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("alias rationale cites record", any(
        "Solar is Solaris LTD" in s for s in r.get("rationale") or []), r)

    # 2. one relation hop: Solar's provider
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar's provider is Solaris LTD")
    r = ask(ctl, "Give me the sales of Solar's provider")
    gate("provider sales summed", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("provider rationale cites hop", any(
        "provider" in s for s in r.get("rationale") or []), r)

    # 3. two hops: provider's parent
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solar's provider is Solaris LTD")
    ctl.handle("remember that Solaris LTD's parent is Helios Group")
    r = ask(ctl, "sales of Solar's provider's parent")
    gate("two-hop parent sales", r.get("status") == "done"
         and sales_of(r) == 70, r)
    gate("two-hop rationale has both hops",
         len(r.get("rationale") or []) >= 3, r)

    # 4. alias expansion then relation
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solar is Solaris LTD")
    ctl.handle("remember that Solaris LTD's provider is Helios Group")
    r = ask(ctl, "sales of Solar's provider")
    gate("alias-then-relation sales", r.get("status") == "done"
         and sales_of(r) == 70, r)

    # 5. missing link abstains, names the stop, writes nothing
    root, ctl = fresh(solar_inv)
    r = ask(ctl, "sales of Lunar's provider")
    gate("missing link abstains", r.get("status") == "abstain"
         and sales_of(r) is None, r)
    shop = json.load(open(os.path.join(root, "users", "default",
                                       "invoices.json")))
    gate("missing link wrote nothing", len(shop) == 3, shop)

    # 6. ambiguous relation abstains (seeded directly: teaching the
    # same title twice updates one record, duplicates only arise from
    # hand-edited or imported stores - which is when ambiguity bites)
    root, ctl = fresh(solar_inv)
    fpath = os.path.join(root, "users", "default", "facts.json")
    json.dump([
        {"id": "f1", "title": "solar's provider", "value": "Solaris LTD"},
        {"id": "f2", "title": "solar's provider", "value": "OtherCorp"},
    ], open(fpath, "w"))
    r = ask(ctl, "sales of Solar's provider")
    gate("ambiguous provider abstains", r.get("status") == "abstain"
         and "ambiguous" in str(r.get("note", "")), r)

    # 7. cycle abstains
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Alpha's provider is Beta")
    ctl.handle("remember that Beta's provider is Alpha")
    r = ask(ctl, "sales of Alpha's provider's provider's provider")
    gate("cycle abstains", r.get("status") == "abstain"
         and "cycles" in str(r.get("note", "")), r)

    # 8. resolved entity with no invoices: honest zero
    _, ctl = fresh([])
    ctl.handle("remember that Solar is Solaris LTD")
    r = ask(ctl, "what are the sales of Solar")
    gate("no invoices -> done zero", r.get("status") == "done"
         and sales_of(r) == 0, r)

    # 9. direct entity, no chain needed
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what are the sales of Solaris LTD")
    gate("direct entity sales", r.get("status") == "done"
         and sales_of(r) == 350, r)

    # 9b. three hops: provider -> parent -> owner
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70),
                                inv(5, "Apollo Holdings invoice", 55)])
    ctl.handle("remember that Solar's provider is Solaris LTD")
    ctl.handle("remember that Solaris LTD's parent is Helios Group")
    ctl.handle("remember that Helios Group's owner is Apollo Holdings")
    r = ask(ctl, "sales of Solar's provider's parent's owner")
    gate("three-hop owner sales", r.get("status") == "done"
         and sales_of(r) == 55, r)

    # 9c. relation synonym: taught "vendor", asked "provider"
    _, ctl = fresh(solar_inv)
    ctl.handle("remember that Solar's vendor is Solaris LTD")
    r = ask(ctl, "sales of Solar's provider")
    gate("vendor/provider synonym", r.get("status") == "done"
         and sales_of(r) == 350, r)

    # 9d. untaught similarity inference: Solar ~ Solaris LTD from the
    # invoice titles alone, rationale labelled as inference
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what are the sales of Solar")
    gate("untaught alias inferred sales", r.get("status") == "done"
         and sales_of(r) == 350, r)
    gate("untaught alias rationale says inferred", any(
        "inferred" in s and "Solaris LTD" in s
        for s in r.get("rationale") or []), r)

    # 9e. untaught alias + taught relation chain
    _, ctl = fresh(solar_inv + [inv(4, "Helios Group invoice", 70)])
    ctl.handle("remember that Solaris LTD's provider is Helios Group")
    r = ask(ctl, "sales of Solar's provider")
    gate("untaught alias + taught relation", r.get("status") == "done"
         and sales_of(r) == 70, r)

    # 9f. ambiguous similarity abstains (SolarEast also matches "Solar")
    _, ctl = fresh(solar_inv + [inv(6, "SolarEast invoice", 10)])
    r = ask(ctl, "sales of Solar")
    gate("ambiguous similarity abstains", r.get("status") == "abstain"
         and "ambiguous" in str(r.get("note", "")), r)

    # 9g. spreadsheets: provider edge + sales sum from ingested CSVs,
    # untaught alias inferred from the sheet's own entity names
    root, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "providers.csv"), "w").write(
        "company,provider\nSolaris LTD,Helios Group\nOtherCorp,Shell\n")
    open(os.path.join(inbox, "sales.csv"), "w").write(
        "company,revenue\nHelios Group,70\nSolaris LTD,350\n")
    r = ask(ctl, "Give me the sales of Solar's provider")
    gate("spreadsheet provider sales", r.get("status") == "done"
         and sales_of(r) == 70, r)
    gate("spreadsheet rationale cites files", any(
        "providers.csv" in s for s in r.get("rationale") or [])
         and any("sales.csv" in s for s in r.get("rationale") or []), r)
    r = ask(ctl, "what are the sales of Solar")
    gate("spreadsheet direct sales inferred", r.get("status") == "done"
         and sales_of(r) == 350
         and any("inferred" in s for s in r.get("rationale") or []), r)

    # 10. ordinary turn unaffected
    _, ctl = fresh(solar_inv)
    r = ask(ctl, "what is on my shopping list")
    gate("ordinary turn unaffected", r.get("status") == "done"
         and r.get("tool") == "shopping", r)

    print("multihop_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"),
          flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
