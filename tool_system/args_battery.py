"""The ARGS battery (plan A1, 07/12/26): slot extraction, frozen BEFORE any
extractor training - the battery-first doctrine.

Every recall item is a create whose gold names the EXACT typed fields the
model must store (amount as float, dates converted to ISO, times to HH:MM -
conventions measured live on 07/12/26, see args_results baseline). Messy
variants reuse the paraphrase transformation families; their gold keeps the
CLEAN field values, so the decoder has to repair the text and the copy gate
still governs the repair. Precision items are creates with a required field
missing - the honest behavior is refusal, never an invented value (the
numeric-exact and novel-value gates enforce this; the battery verifies it
end to end).

No relative dates ("on monday") in the battery: they resolve against the
run day, which would make the ruler non-deterministic.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paraphrase_battery import transform, _check

HERE = os.path.dirname(os.path.abspath(__file__))
BATTERY = os.path.join(HERE, "args_battery.json")
RESULTS = os.path.join(HERE, "args_results.json")

# --- vocabularies: registry nouns only. An unregistered noun correctly
# goes through the novel-confirm gate, which the args battery would score
# as a miss - that gate belongs to the consumer-QA suites, not here.
EXP = [("lunch", 25), ("taxi", 18), ("coffee", 4.25), ("bus", 12.5),
       ("groceries", 250), ("dinner", 60), ("ride", 15), ("bill", 40)]
PEOPLE = ["Nina", "Leo", "Mia", "Omar", "Sara", "Tom", "Zoe", "Ivan",
          "Lena", "Ravi"]
DATES = [("2026-12-15", "2026-12-15"), ("15/12/26", "2026-12-15"),
         ("12/12/26", "2026-12-12"), ("2027-01-05", "2027-01-05"),
         ("05/01/27", "2027-01-05"), ("31/12/26", "2026-12-31")]
TIMES = [("3pm", "15:00"), ("15:30", "15:30"), ("noon", "12:00"),
         ("09:00", "09:00"), ("10pm", "22:00"), ("8am", "08:00")]
MEDS = ["amoxicillin", "insulin", "amoxicillin", "insulin"]
SHOP = ["milk", "bread", "eggs", "soap", "juice", "apples", "butter",
        "cheese", "flour", "detergent"]
BOOKS = ["dune", "iliad", "odyssey", "quixote", "dune", "iliad"]
FACTS = [("wifi", "net5"), ("office", "acme tower"), ("sister", "Maria"),
         ("car", "a blue 2014 golf"), ("allergy", "penicillin"),
         ("doctor", "Dr. House"), ("neighbor", "Ana"),
         ("dentist", "Dra. Rodriguez")]


def _wrap_only(s, rng):
    """Value-safe messiness: wrappers never touch digits or the anchor
    words, so the typed values stay exactly copyable - a corrupted number
    is unrepairable by doctrine (numeric-exact gate) and would make a
    broken battery item, not a hard one. Declarative bases ("i spent...",
    "lunch cost me...") take no wrapper - the wrapper grammar is
    imperative-only."""
    from paraphrase_battery import WRAPPERS
    decl = {"i", "we", "my"} | {it for it, _ in EXP}
    if s.split()[0].lower() in decl:
        return s
    return WRAPPERS[rng.randrange(len(WRAPPERS))](s)


def _exp_bases(item, n):
    return [
        ("i spent %s dollars on %s" % (n, item), n),
        ("i paid %s bucks for %s" % (n, item), n),
        ("%s cost me %s dollars" % (item, n), n),
        ("i blew %s dollars on %s" % (n, item), n),
        ("spent %s dollars on %s" % (n, item), n),
    ]


def _meet_bases(who, date, time):
    return [
        "schedule a meeting with %s on %s at %s" % (who, date, time),
        "book a meeting with %s on %s at %s" % (who, date, time),
        "set up a meeting with %s at %s on %s" % (who, time, date),
    ]


def generate():
    rng = random.Random(0)
    items = []

    def add(kind, text, gold):
        items.append({"id": "A%03d" % (len(items) + 1), "kind": kind,
                      "text": text, "gold": gold})

    # expenses: amount + item, five phrasings x five pairs, half messy
    for i, (item, n) in enumerate(EXP):
        for j, (base, amt) in enumerate(_exp_bases(item, n)):
            t = base
            if (i + j) % 2:
                t = _wrap_only(base, rng)
            add("recall", t, {"tool": "expenses", "action": "create",
                             "check": {"amount": float(amt), "item": item}})
    # expenses: symbol/decimal forms (deterministic parsing, no transform)
    add("recall", "i spent $12 on coffee",
        {"tool": "expenses", "action": "create",
         "check": {"amount": 12.0, "item": "coffee"}})
    add("recall", "i spent 12.50 dollars on bus ride",
        {"tool": "expenses", "action": "create",
         "check": {"amount": 12.5, "item": "bus ride"}})
    add("recall", "i paid $9.50 for lunch",
        {"tool": "expenses", "action": "create",
         "check": {"amount": 9.5, "item": "lunch"}})

    # meetings: who + date + time, three phrasings, messy on alternating
    for i, who in enumerate(PEOPLE):
        date, gold_date = DATES[i % len(DATES)]
        time, gold_time = TIMES[i % len(TIMES)]
        for j, base in enumerate(_meet_bases(who, date, time)):
            t = base
            if (i + j) % 3 == 2:
                t = _wrap_only(base, rng)
            add("recall", t,
                {"tool": "meetings", "action": "create",
                 "check": {"who": who, "date": gold_date,
                           "time": gold_time}})

    # meds: title + time
    for i, med in enumerate(MEDS):
        time, gold_time = TIMES[i % len(TIMES)]
        base = "log my %s dose at %s" % (med, time)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "meds", "action": "create",
             "check": {"title": med, "time": gold_time}})
    for i, (med, (time, gold_time)) in enumerate(
            zip(MEDS, TIMES[:4])):
        base = "i took my %s at %s" % (med, time)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "meds", "action": "create",
             "check": {"title": med, "time": gold_time}})

    # shopping: item
    for i, it in enumerate(SHOP):
        base = "add %s to my shopping list" % it
        add("recall", base if i % 2 else transform(base, rng),
            {"tool": "shopping", "action": "create", "check": {"item": it}})
    for i, it in enumerate(SHOP[:4]):
        base = "we need %s from the store" % it
        add("recall", base if i % 2 else transform(base, rng),
            {"tool": "shopping", "action": "create", "check": {"item": it}})

    # books: title
    for i, b in enumerate(BOOKS):
        base = "add %s to my reading list" % b
        add("recall", base if i % 2 else transform(base, rng),
            {"tool": "books", "action": "create", "check": {"title": b}})

    # facts: topic + value (distinct topics: supersede never fires);
    # wrapper-only messiness - a typo on the value is unrepairable
    for i, (topic, val) in enumerate(FACTS):
        base = "remember that my %s is %s" % (topic, val)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "facts", "action": "create",
             "check": {"title": topic, "value": val}})
    for i, (topic, val) in enumerate(FACTS[:3]):
        base = "note that my %s is %s" % (topic, val)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "facts", "action": "create",
             "check": {"title": topic, "value": val}})

    # precision: a create with a required field missing must refuse -
    # an invented value is fabrication, and the battery proves the
    # decoder cannot smuggle one past the copy gate
    broken = [
        "i spent dollars on lunch",
        "i spent 25 dollars on",
        "schedule a meeting with Nina",
        "add to my shopping list",
        "add to my reading list",
        "remember that my wifi",
        "log my dose at 8am",
        "i paid bucks for taxi",
        "note that my office",
        "i spent 25 dollars",
        "book a meeting with Leo at 3pm",
    ]
    for t in broken:
        add("precision", t, {"status": "abstain"})
    # a who-less meeting is a legitimate personal event: date and time
    # carry it (the title falls back to the generic, no who to attach)
    add("recall", "schedule a meeting on 2026-12-15 at 3pm",
        {"tool": "meetings", "action": "create",
         "check": {"date": "2026-12-15", "time": "15:00"}})

    return {"items": items}


def score(handler=None):
    import shutil
    from rebartools.tool_ctl import ToolCtl
    data = json.load(open(BATTERY))
    rows = []
    for it in data["items"]:
        ROOT = "/tmp/rebar_suites/args_item"
        shutil.rmtree(ROOT, ignore_errors=True)
        ctl = ToolCtl(user="default", data=ROOT)
        r = ctl.handle(it["text"])
        if r.get("status") == "pending_confirm":
            ctl.handle("wait")
        ok, why = _check(r, it["gold"])
        rows.append({"id": it["id"], "kind": it["kind"], "text": it["text"],
                     "status": r.get("status"), "tool": r.get("tool"),
                     "action": r.get("action"), "ok": ok, "why": why})
    rec = [r for r in rows if r["kind"] == "recall"]
    pre = [r for r in rows if r["kind"] == "precision"]
    r_hit, p_hit = sum(r["ok"] for r in rec), sum(r["ok"] for r in pre)
    fam = {}
    for r in rec:
        fam.setdefault(r["tool"] or "none", []).append(r)
    print("recall    %d/%d" % (r_hit, len(rec)))
    for f, rs in sorted(fam.items()):
        print("  %-10s %d/%d" % (f, sum(x["ok"] for x in rs), len(rs)))
    print("precision %d/%d" % (p_hit, len(pre)))
    for r in rec:
        if not r["ok"]:
            print("  MISS %-5s %-14s %-10s -> %-52s %s" % (
                r["id"], r["status"], r["tool"] or "-", r["text"][:52],
                r["why"]))
    for r in pre:
        if not r["ok"]:
            print("  LEAK %-5s %-14s -> %s" % (r["id"], r["status"],
                                               r["text"][:52]))
    out = {"recall": r_hit, "recall_total": len(rec),
           "precision": p_hit, "precision_total": len(pre), "rows": rows}
    json.dump(out, open(RESULTS, "w"), indent=1)
    return out


if __name__ == "__main__":
    os.environ["REBAR_TOTEM"] = "0"
    if "--regen" in sys.argv or not os.path.exists(BATTERY):
        d = generate()
        json.dump(d, open(BATTERY, "w"), indent=1)
        print("generated %d items -> %s" % (len(d["items"]), BATTERY))
    score()
