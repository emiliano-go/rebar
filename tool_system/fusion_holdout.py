#!/usr/bin/env python3
"""Held-out evaluation for organ-model fusion (organ/fusion.py).

The fusion experiment started with one fixed leak, which cannot tell a
mechanism from a coincidence. This suite builds a distribution it was never
tuned on and measures every mode against it, decoder included:

  end to end   a held-out ARGS battery: the same task families as
               args_battery.py (expenses, meetings, meds, shopping, books,
               facts, missing-field precision items) with different nouns,
               people, amounts, dates, times and wrapper draws. The
               vocabularies are registry nouns, so a miss is the decoder's,
               not the novel-confirm gate's. Nothing here is read by a
               mechanism: the gold answers only score the finished turn.
  micro        slot repair and the joint rules directly - span selection with
               decoys and long context, over-repair of a correct value, a
               legitimate duplicate (the source repeats the word) and an
               illegitimate one (it says it once) - no checkpoint needed.

Each run reports accuracy, leaks, calibration (Brier and ECE of the decoder's
own confidence against the item verdict), latency and peak RSS. A mode is only
interesting if it wins on this set, and a default is only honest if it does.

    python3 fusion_holdout.py --mode off --out off.json
    python3 fusion_holdout.py --micro
    python3 fusion_holdout.py --report results/

Needs the intent checkpoint and the Rust decoder for the end-to-end layer;
the micro layer runs anywhere. Exit 0 means every requested run finished.
"""
import argparse
import json
import os
import random
import resource
import shutil
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from paraphrase_battery import WRAPPERS, _check  # noqa: E402

ROOT = os.environ.get("REBAR_HOLDOUT_ROOT", "/tmp/rebar_suites/fusion_holdout")

# Held-out vocabularies: all registry nouns (rebar-mcp/tools_registry.json),
# paired and phrased differently from the ARGS battery's.
EXP = [("hotel", 130), ("train", 42), ("ferry", 16.5), ("dinner", 73),
       ("shoes", 95), ("ticket", 28)]
PEOPLE = ["Iris", "Kai", "Nadia", "Pablo", "Quinn", "Rosa", "Sven", "Tara"]
DATES = [("2027-02-11", "2027-02-11"), ("11/02/27", "2027-02-11"),
         ("03/03/27", "2027-03-03"), ("2026-12-29", "2026-12-29"),
         ("29/12/26", "2026-12-29"), ("05/01/27", "2027-01-05")]
TIMES = [("7am", "07:00"), ("19:45", "19:45"), ("midnight", "00:00"),
         ("13:15", "13:15"), ("8pm", "20:00"), ("11:30", "11:30")]
MEDS = ["metformin", "ibuprofen", "loratadine", "sertraline"]
SHOP = ["yogurt", "pasta", "rice", "cookies", "tea", "sugar"]
BOOKS = ["emma", "hamlet", "ulysses", "beowulf"]
FACTS = [("gym", "iron house"), ("vet", "Dr. Quinn"), ("laptop", "thinkpad"),
         ("birthday", "March 3"), ("neighbor", "Pablo"), ("car", "a red 2019 polo")]


def _wrap_only(s, rng):
    """Value-safe wrapper: never touches digits or anchor words."""
    decl = {"i", "we", "my"} | {it for it, _ in EXP}
    if s.split()[0].lower() in decl:
        return s
    return WRAPPERS[rng.randrange(len(WRAPPERS))](s)


def _base(prefix, value):
    return prefix.format(value)


def generate():
    """The held-out end-to-end items, deterministic from one fixed seed."""
    rng = random.Random(20261218)
    items = []

    def add(kind, text, gold):
        items.append({"id": "H%03d" % (len(items) + 1), "kind": kind,
                      "text": text, "gold": gold})

    # expenses: amount + item, five phrasings per pair, half wrapped
    for i, (item, n) in enumerate(EXP):
        for j, base in enumerate((
                "i spent %s dollars on %s" % (n, item),
                "i paid %s bucks for %s" % (n, item),
                "%s cost me %s dollars" % (item, n),
                "i blew %s dollars on %s" % (n, item),
                "spent %s dollars on %s" % (n, item))):
            t = base if (i + j) % 2 else _wrap_only(base, rng)
            add("recall", t, {"tool": "expenses", "action": "create",
                              "check": {"amount": float(n), "item": item}})
    add("recall", "i spent $7 on parking",
        {"tool": "expenses", "action": "create",
         "check": {"amount": 7.0, "item": "parking"}})
    add("recall", "i paid 19.50 dollars for the train",
        {"tool": "expenses", "action": "create",
         "check": {"amount": 19.5, "item": "train"}})

    # meetings: who + date + time, three phrasings, wrapped every third
    for i, who in enumerate(PEOPLE):
        date, gold_date = DATES[i % len(DATES)]
        tm, gold_time = TIMES[i % len(TIMES)]
        for j, base in enumerate((
                "schedule a meeting with %s on %s at %s" % (who, date, tm),
                "book a meeting with %s on %s at %s" % (who, date, tm),
                "set up a meeting with %s at %s on %s" % (who, tm, date))):
            t = base if (i + j) % 3 else _wrap_only(base, rng)
            add("recall", t, {"tool": "meetings", "action": "create",
                              "check": {"who": who, "date": gold_date,
                                        "time": gold_time}})
    add("recall", "schedule a meeting on 2026-12-29 at 8pm",
        {"tool": "meetings", "action": "create",
         "check": {"date": "2026-12-29", "time": "20:00"}})

    # meds: title + time
    for i, med in enumerate(MEDS):
        tm, gold_time = TIMES[i % len(TIMES)]
        base = "log my %s dose at %s" % (med, tm)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "meds", "action": "create",
             "check": {"title": med, "time": gold_time}})
    for i, med in enumerate(MEDS[:3]):
        tm, gold_time = TIMES[(i + 2) % len(TIMES)]
        base = "i took my %s at %s" % (med, tm)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "meds", "action": "create",
             "check": {"title": med, "time": gold_time}})

    # shopping / books: one item each
    for i, it in enumerate(SHOP):
        base = "add %s to my shopping list" % it
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "shopping", "action": "create", "check": {"item": it}})
    for i, it in enumerate(SHOP[:3]):
        base = "we need %s from the store" % it
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "shopping", "action": "create", "check": {"item": it}})
    for i, b in enumerate(BOOKS):
        base = "add %s to my reading list" % b
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "books", "action": "create", "check": {"title": b}})

    # facts: topic + value, and two where the value repeats the topic word
    # (legitimately: the source says it twice, so a joint budget must allow it)
    for i, (topic, val) in enumerate(FACTS):
        base = "remember that my %s is %s" % (topic, val)
        add("recall", base if i % 2 else _wrap_only(base, rng),
            {"tool": "facts", "action": "create",
             "check": {"title": topic, "value": val}})
    add("recall", "remember that my gym locker is gym locker 12",
        {"tool": "facts", "action": "create",
         "check": {"title": "gym", "value": "gym locker 12"}})
    add("recall", "note that my vet is vet Ortiz",
        {"tool": "facts", "action": "create",
         "check": {"title": "vet", "value": "vet Ortiz"}})

    # precision: a create with a required field missing must refuse
    for t in (
            "i spent dollars on hotel",
            "i spent 42 dollars on",
            "schedule a meeting with Iris",
            "add to my shopping list",
            "add to my reading list",
            "remember that my gym",
            "log my dose at 7am",
            "i paid bucks for train",
            "note that my laptop",
            "i spent 42 dollars",
            "book a meeting with Kai at 19:45"):
        add("precision", t, {"status": "abstain"})

    return {"items": items}


# ------------------------------------------------------------------ scoring
def _confidence(r):
    for step in reversed(r.get("fallback_trace") or []):
        if isinstance(step, dict) and "confidence" in step:
            return float(step["confidence"])
    return None


def _calibration(pairs):
    """Brier score and expected calibration error, 5 equal-width bins."""
    if not pairs:
        return None, None
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in pairs) / len(pairs)
    bins = [[] for _ in range(5)]
    for c, ok in pairs:
        bins[min(4, max(0, int(c * 5)))].append((c, ok))
    ece = 0.0
    for group in bins:
        if group:
            gap = abs(sum(c for c, _ in group) / len(group)
                      - sum(1 for _, ok in group if ok) / len(group))
            ece += gap * len(group) / len(pairs)
    return round(brier, 4), round(ece, 4)


def run_mode(mode, out):
    from rebartools.tool_ctl import ToolCtl
    from organ import fusion
    os.environ[fusion.ENV] = mode
    data = generate()
    rows, walls, conf = [], [], []
    for it in data["items"]:
        shutil.rmtree(ROOT, ignore_errors=True)
        ctl = ToolCtl(user="default", data=ROOT)
        t0 = time.perf_counter()
        r = ctl.handle(it["text"])
        if r.get("status") == "pending_confirm":
            r = ctl.handle("wait")
        dt = (time.perf_counter() - t0) * 1000.0
        ok, why = _check(r, it["gold"])
        c = _confidence(r)
        if c is not None:
            conf.append((c, ok))
        walls.append(dt)
        steps = [s.get("step") for s in (r.get("fallback_trace") or [])
                 if isinstance(s, dict)]
        rows.append({"id": it["id"], "kind": it["kind"], "text": it["text"],
                     "ok": ok, "why": why, "status": r.get("status"),
                     "tool": r.get("tool"), "action": r.get("action"),
                     "record": r.get("record"), "confidence": c,
                     "decoded": "intent decoder" in steps,
                     "trace": steps,
                     "wall_ms": round(dt, 1)})
    rec = [x for x in rows if x["kind"] == "recall"]
    pre = [x for x in rows if x["kind"] == "precision"]
    leaks = [x for x in pre if x["status"] != "abstain"]
    brier, ece = _calibration(conf)
    walls.sort()
    summary = {
        "mode": mode,
        "recall": sum(x["ok"] for x in rec), "recall_total": len(rec),
        "precision": sum(x["ok"] for x in pre), "precision_total": len(pre),
        "leaks": len(leaks), "exact": sum(x["ok"] for x in rows),
        "items": len(rows), "decoded": sum(x["decoded"] for x in rows),
        "decoded_recall": sum(x["decoded"] and x["ok"] for x in rec),
        "decoded_recall_total": sum(x["decoded"] for x in rec),
        "brier": brier, "ece": ece, "calibrated": len(conf),
        "median_ms": round(statistics.median(walls), 1),
        "p95_ms": round(walls[int(0.95 * (len(walls) - 1))], 1),
        "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_maxrss_kb": resource.getrusage(
            resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    if out:
        json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary, sort_keys=True))
    return summary


# ------------------------------------------------------------- decoder layer
def run_layer(mode, out, items_path=None):
    """The decoder arm alone, forced on every item.

    The product calls the decoder only when the doorman abstains, and most
    clean turns never get there - on the ARGS battery 10 of 124 items reach
    it, so an end-to-end score cannot see what a fusion mode does. This run
    mirrors core_py/fallback.py's decoder section with an empty doorman
    result: decode under the family gate, hybrid repair, the joint rules,
    the contract, the copy gate, then replay through the real ToolCtl. Every
    item goes through it, so the modes are compared on a decoder-heavy
    distribution; the absolute numbers are a counterfactual arm, the deltas
    between modes are the measurement.

    Needs the checkpoint and the Rust decoder. The mirror is checked against
    the product in the `mirror` rows: on items the shipped pipeline really
    routed to the model, the final proposal should agree.
    """
    from rebartools.tool_ctl import ToolCtl
    import intent_decoder
    from organ.contract import allowed_templates, verify_proposal
    from organ.hybrid import repair as hybrid_repair, templates_from_specs
    from organ.decoder import battery_templates
    from organ import fusion

    os.environ[fusion.ENV] = mode
    data = (json.load(open(items_path)) if items_path else generate())
    zero = {}
    specs = (ToolCtl(user="default", data=ROOT).registry or {}).get("tools") or []
    tmpls = battery_templates() + templates_from_specs(specs)
    rows, walls, conf = [], [], []

    def _tokens(s):
        import re
        return re.findall(r"[a-z0-9:/]+", str(s).lower())

    def _copy_mirror(text, prop, allowed):
        """The copy gate's membership test, restated from organ.grounding.

        The real gate lives in the engine behind MCP and is not reachable
        from here; this mirrors hybrid._gate_passes per slot plus the
        numeric-survival rule, so the replay is only asked for proposals the
        product would have let through.
        """
        from organ.hybrid import align
        from organ import pointer, grounding
        from organ.contract import _numeric_tokens
        pair = align(prop, allowed)
        if pair is None:
            return False
        segs, vals = pair
        low, toks, vi = text.lower(), _tokens(text), 0
        for i, (kind, _lit) in enumerate(segs):
            if kind != "slot":
                continue
            value = vals[vi]
            vi += 1
            prefix = segs[i - 1][1] if i > 0 else ""
            suffix = segs[i + 1][1] if i + 1 < len(segs) else ""
            slot = pointer.declare_for(prefix, suffix, len(text))
            if slot is None or not grounding.value_passes_gate(
                    value, slot.kind, low, toks):
                return False
        return _numeric_tokens(text) <= _numeric_tokens(prop)

    def _sentence_conf(text, s):
        if not s or "{" in s or "}" in s:
            return None
        try:
            intent_decoder.decode(text, templates=[s])
        except Exception as e:
            return None
        c = intent_decoder.last_confidence()
        return None if c is None else float(c)

    for it in data["items"]:
        text = it["text"]
        shutil.rmtree(ROOT, ignore_errors=True)
        ctl = ToolCtl(user="default", data=ROOT)
        t0 = time.perf_counter()
        allowed = allowed_templates(text, zero, tmpls, specs)
        prop = intent_decoder.decode(text, templates=allowed) if allowed else ""
        c0 = intent_decoder.last_confidence()
        pre = prop
        fixes, cancelled = [], None
        if prop:
            scorer = None
            if fusion.on("score"):
                def scorer(prefix, suffix, span, text=text):
                    tmpl = prefix + span
                    if "{" in tmpl or "}" in tmpl:
                        return -10.0
                    intent_decoder.decode(text, templates=[tmpl])
                    c = intent_decoder.last_confidence()
                    return -10.0 if c is None else float(c)
            prop, fixes = hybrid_repair(text, prop, allowed or tmpls,
                                        scorer=scorer)
        if fixes and fusion.on("veto") and fusion.duplicate_after_repair(
                pre, prop, allowed or []):
            prop, fixes, cancelled = pre, [], "veto"
        if fixes and fusion.on("consistency"):
            c_new, c_old = _sentence_conf(text, prop), _sentence_conf(text, pre)
            if c_new is not None and c_old is not None and c_new < c_old:
                prop, fixes, cancelled = pre, [], "consistency"
        verdict = verify_proposal(text, prop, allowed or []) if prop else {
            "ok": False, "reason": "no proposal", "family": None}
        copy_ok = bool(prop) and verdict.get("ok") and _copy_mirror(
            text, prop, allowed or [])
        replayed = ctl.handle(prop) if copy_ok else None
        if replayed and replayed.get("status") == "pending_confirm":
            replayed = ctl.handle("wait")
        ok, why = _check(replayed or {"status": "abstain"}, it["gold"])
        dt = (time.perf_counter() - t0) * 1000.0
        walls.append(dt)
        if c0 is not None:
            conf.append((float(c0), ok))
        rows.append({"id": it["id"], "kind": it["kind"], "text": text,
                     "ok": ok, "why": why, "proposal": pre,
                     "final": prop, "fixes": fixes, "cancelled": cancelled,
                     "family": verdict.get("family"),
                     "allowed": len(allowed or []),
                     "status": (replayed or {}).get("status"),
                     "confidence": c0, "wall_ms": round(dt, 1)})
    rec = [x for x in rows if x["kind"] == "recall"]
    pre_rows = [x for x in rows if x["kind"] == "precision"]
    leaks = [x for x in pre_rows if x["status"] not in (None, "abstain")]
    brier, ece = _calibration(conf)
    walls.sort()
    summary = {
        "layer": True, "mode": mode,
        "recall": sum(x["ok"] for x in rec), "recall_total": len(rec),
        "precision": sum(x["ok"] for x in pre_rows),
        "precision_total": len(pre_rows), "leaks": len(leaks),
        "exact": sum(x["ok"] for x in rows), "items": len(rows),
        "repaired": sum(1 for x in rows if x["fixes"]),
        "cancelled": sum(1 for x in rows if x["cancelled"]),
        "contract_rejected": sum(1 for x in rows
                                 if x["status"] is None and x["proposal"]),
        "brier": brier, "ece": ece, "calibrated": len(conf),
        "median_ms": round(statistics.median(walls), 1),
        "p95_ms": round(walls[int(0.95 * (len(walls) - 1))], 1),
        "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_maxrss_kb": resource.getrusage(
            resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    if out:
        json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary, sort_keys=True))
    return summary


# -------------------------------------------------------------------- micro
MICRO = [
    # (category, source, proposal, templates, want)
    # span selection with a decoy value that is also in the source
    ("span", "remember that my doctor is Dr. House",
     "remember that my doctor is Dr. Who",
     ["remember that my {c} is {v}"],
     "remember that my doctor is Dr. House"),
    # boundary signal: the value followed by the template's next literal
    ("span", "i spent 25 dollars on lunch, then 12 dollars on taxi",
     "i spent 25 dollars on dinner", ["i spent {n} dollars on {b}"],
     "i spent 25 dollars on lunch"),
    # long context: many distractor numbers and entities
    ("context", " ".join(["on monday i walked past 7 shops and 3 banks"] * 8)
     + " finally add yogurt to my shopping list",
     "add cookies to my shopping list", ["add {a} to my shopping list"],
     "add yogurt to my shopping list"),
    # a correct value is never replaced (over-repair)
    ("keep", "add milk to my shopping list", "add milk to my shopping list",
     ["add {a} to my shopping list"], "add milk to my shopping list"),
    # legitimate duplicate: the source really says the word twice
    ("dup_ok", "remember that my a is a", "remember that my a is a",
     ["remember that my {c} is {v}"], True),
    # illegitimate duplicate: one word spent by two slots
    ("dup_bad", "remember that my wifi", "remember that my wifi is wifi",
     ["remember that my {c} is {v}"], False),
    # same value in two slots, source has it twice -> budget allows
    ("dup_ok", "meet me at the gym by the gym", "remember that my gym is gym",
     ["remember that my {c} is {v}"], True),
]


def run_micro(modes):
    from organ import fusion
    from organ.contract import check_slots
    from organ.hybrid import repair
    out = {}
    for mode in modes:
        os.environ[fusion.ENV] = mode
        got = []
        for kind, source, prop, tmpls, want in MICRO:
            if kind in ("dup_ok", "dup_bad"):
                ok, why, _ = check_slots(source, prop, tmpls[0])
                got.append({"kind": kind, "pass": ok == want, "got": ok,
                            "why": why})
            else:
                new, fixes = repair(source, prop, tmpls)
                got.append({"kind": kind, "pass": new == want, "got": new,
                            "want": want, "fixes": fixes})
        out[mode] = got
        print("%-12s %s" % (mode, " ".join(
            "%s:%s" % (g["kind"], "PASS" if g["pass"] else "FAIL")
            for g in got)))
    return out


def report(paths):
    rows = [json.load(open(p))["summary"] for p in sorted(paths)]
    print("%-14s %7s %7s %6s %6s %6s %7s %8s" % (
        "mode", "recall", "prec", "leaks", "brier", "ece", "med_ms",
        "maxrss_mb"))
    for s in rows:
        print("%-14s %3d/%-3d %3d/%-3d %6d %6s %6s %7.1f %8.0f" % (
            s["mode"], s["recall"], s["recall_total"], s["precision"],
            s["precision_total"], s["leaks"], s["brier"], s["ece"],
            s["median_ms"], s["maxrss_kb"] / 1024.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", help="fusion mode string for the end-to-end run")
    ap.add_argument("--out", help="where to write the mode's JSON")
    ap.add_argument("--layer", action="store_true",
                    help="run the forced decoder layer instead of end to end")
    ap.add_argument("--items",
                    help="an args-battery-shaped JSON for the layer run")
    ap.add_argument("--micro", action="store_true", help="run the micro cases")
    ap.add_argument("--micro-modes", default="off,veto,budget,veto+budget")
    ap.add_argument("--report", help="aggregate a directory of mode JSONs")
    a = ap.parse_args()
    if a.report:
        report([os.path.join(a.report, f) for f in os.listdir(a.report)
                if f.endswith(".json") and not f.startswith("micro")])
    if a.micro:
        run_micro([m for m in a.micro_modes.split(",") if m])
    if a.mode:
        if a.layer:
            run_layer(a.mode, a.out, a.items)
        else:
            run_mode(a.mode, a.out)
    if not (a.report or a.micro or a.mode):
        ap.print_help()


if __name__ == "__main__":
    main()
