"""Fallback battery: the fixed target for the intent decoder on the sentences
it actually sees.

The paraphrase battery scores a *handler*, so every decoder arm ties there:
the handler answers most paraphrases itself and the decoder is never asked.
This battery is fallback-only - every sentence is first run through the
deterministic doorman (no decoder), and it is kept only when the doorman
abstains with a reason the intent fallback handles. Those are exactly the
sentences that reach ``organ.decoder.decode`` in normal use:

  handle() -> _handle_route() found no tool (or a tool but no usable action)
           -> abstain with reason in ALLOWED_REASONS
           -> _intent_fallback() -> intent_decoder.decode(text)

  generate()  deterministic (seed 0): canonical commands x {wrapper, reorder,
              typo} x the fallback filter -> fallback_battery.json (the FIXED
              file; nothing regenerates it implicitly) plus adversarial
              sentences (nonsense, questions, personal statements) that must
              decode to no command.
  score()     replays the battery through ONE arm via organ.decoder.decode()
              (not the handler) and writes fallback_results.json.

Gold follows the paraphrase battery's contract (``check.*`` fields are
checked only where present):

  {"command": "<expected canonical>", "tool": ..., "action": ...,
   "check": {<record field>: <value>}}          a sentence that must decode
  {"status": "abstain"}                         a sentence that must not

Run:  python3 fallback_battery.py --regen                 # regenerate
      python3 fallback_battery.py --ckpt models/rebar-intent-v3d.pt
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BATTERY = os.path.join(HERE, "fallback_battery.json")
RESULTS = os.path.join(HERE, "fallback_results.json")

# The reaches-decoder reasons, copied from core_py/fallback.py:_intent_fallback
# (the wrapper-only pair is added there only after a wrapper was stripped).
ALLOWED_REASONS = ("no_tool", "no_action", "no_subject", "no_value",
                   "action_not_allowed", "ambiguous", "unsupported_field")
WRAPPER_REASONS = ("no_record", "nonexistent")

MAX_BYTES = 110      # organ.decoder.MAX_TEXT is 120 bytes; stay clear of it
SEED = 0

# --------------------------------------------------------------- canonicals
# (canonical template, tool, action, {slot: record field}). The templates are
# the doorman-parseable canonicals the decoder is trained to emit; the record
# field names are what a handler response would carry for the same command.
SPECS = [
    ("add {a} to my shopping list", "shopping", "create", {"a": "item"}),
    ("what is on my shopping list", "shopping", "query", {}),
    ("mark {a} as bought", "shopping", "edit", {"a": "item"}),
    ("remove {a} from my shopping list", "shopping", "delete", {"a": "item"}),
    ("i spent {n} dollars on {b}", "expenses", "create",
     {"n": "amount", "b": "item"}),
    ("how much did i spend", "expenses", "query", {}),
    ("how much did i spend on {b}", "expenses", "query", {"b": "item"}),
    ("schedule a meeting with {p} on {d} at {t}", "meetings", "create",
     {"p": "who", "d": "date", "t": "time"}),
    ("what meetings do i have", "meetings", "query", {}),
    ("log my {m} dose at {t}", "meds", "create", {"m": "title", "t": "time"}),
    ("what meds did i take", "meds", "query", {}),
    ("add {bk} to my reading list", "books", "create", {"bk": "title"}),
    ("what books am i reading", "books", "query", {}),
    ("remember that my {c} is {v}", "facts", "create",
     {"c": "title", "v": "value"}),
]

# One meaning-preserving paraphrase pool per canonical (the same family the
# training data draws from). The canonical itself leads each pool.
BASES = {
    "add {a} to my shopping list": [
        "add {a} to my shopping list", "put {a} on my shopping list",
        "grab some {a} for the shopping list", "we need {a} from the store",
        "can you get {a} next time you shop", "shopping list: {a}",
        "i'm out of {a}", "note down {a} for groceries",
        "toss {a} onto the list", "pick up {a} when you shop",
        "{a} for the grocery run"],
    "what is on my shopping list": [
        "what is on my shopping list", "what do i need to buy",
        "show me the shopping list", "anything on my grocery list",
        "what's left to buy", "read me the list",
        "do i need anything from the store"],
    "mark {a} as bought": [
        "mark {a} as bought", "i got the {a}",
        "{a} is done, check it off", "already bought the {a}",
        "flag {a} as purchased", "we picked up the {a} already"],
    "remove {a} from my shopping list": [
        "remove {a} from my shopping list", "take {a} off the list",
        "cross {a} off my shopping list", "forget the {a}, we have it",
        "delete {a} from the list", "drop {a} from my groceries"],
    "i spent {n} dollars on {b}": [
        "i spent {n} dollars on {b}", "blew {n} bucks on {b}",
        "{b} cost me {n} dollars", "paid {n} dollars for {b}",
        "{n} dollars for {b} today", "my {b} was {n} dollars"],
    "how much did i spend": [
        "how much did i spend", "what have i been spending",
        "total of my expenses", "how much money went out",
        "add up my spending", "expenses summary please"],
    "how much did i spend on {b}": [
        "how much did i spend on {b}", "what did i spend on {b}",
        "how much have i spent on {b}", "spending on {b} so far",
        "how much went to {b}", "my {b} spending"],
    "schedule a meeting with {p} on {d} at {t}": [
        "schedule a meeting with {p} on {d} at {t}",
        "set up a meeting with {p} for {d} at {t}",
        "i need to see {p} on {d}, around {t}",
        "book time with {p} {d} at {t}",
        "meeting with {p} on {d} at {t}",
        "put a meeting with {p} on the calendar for {d} at {t}"],
    "what meetings do i have": [
        "what meetings do i have", "whats on my calendar",
        "any meetings coming up", "show my meetings",
        "do i have anything scheduled", "what's my schedule like"],
    "log my {m} dose at {t}": [
        "log my {m} dose at {t}", "i took my {m} at {t}",
        "took {m} at {t} today", "{m} dose taken at {t}",
        "register a {m} dose at {t}"],
    "what meds did i take": [
        "what meds did i take", "show my med log",
        "which pills did i take", "any doses logged today",
        "my medication history"],
    "add {bk} to my reading list": [
        "add {bk} to my reading list", "put {bk} on my reading list",
        "i want to read {bk}", "queue up {bk} for later",
        "{bk} - add it to the reading queue", "save {bk} for my next read"],
    "what books am i reading": [
        "what books am i reading", "whats on my reading list",
        "show my books", "what am i reading these days",
        "my reading queue please"],
    "remember that my {c} is {v}": [
        "remember that my {c} is {v}", "note that my {c} is {v}",
        "keep in mind my {c} is {v}", "my {c} is {v}, don't forget",
        "for the record, my {c} is {v}", "store this: my {c} is {v}"],
}

SLOT_VALUES = {
    "a": ["milk", "bread", "eggs", "soap", "juice", "apples"],
    "n": ["25", "12", "40", "8", "60"],
    "b": ["lunch", "coffee", "taxi", "dinner", "bus"],
    "p": ["Nina", "Sam", "Ana", "Leo", "Marco"],
    "d": ["Friday", "Monday", "Tuesday", "Wednesday"],
    "t": ["2pm", "9am", "3pm", "11am", "8am"],
    "m": ["amoxicillin", "ibuprofen", "metformin", "insulin"],
    "bk": ["dune", "martian", "siren", "neuromancer"],
    "c": ["wifi", "office", "sister", "dentist"],
    "v": ["net5", "acme tower", "Maria", "Dr. House"],
}

PREFIX_WRAPPERS = [
    lambda s: "hey, can you %s" % s,
    lambda s: "please %s" % s,
    lambda s: "could you %s for me" % s,
    lambda s: "i need you to %s" % s,
]
SUFFIX_WRAPPERS = [
    lambda s: "%s please" % s,
    lambda s: "quick one: %s" % s,
    lambda s: "%s, if you don't mind" % s,
]
_IMPERATIVE = re.compile(
    r"^(add|put|grab|note|toss|pick|mark|flag|remove|take|cross|delete|drop|"
    r"log|register|schedule|set|book|remember|store|queue|save|show|read)\b")

# Adversarial sentences: they reach the decoder (the doorman cannot place
# them) and it must propose NO command. Curated, then filtered by the same
# reaches-decoder test so the file only holds genuine fallback inputs.
ADVERSARIAL = [
    ("nonsense", "flurbo wibbles the zorp"),
    ("nonsense", "the glimvax is quite ploonish today"),
    ("nonsense", "snerk blorf quandle"),
    ("nonsense", "wibble wobble zizzle fop"),
    ("nonsense", "mimsy were the borogoves"),
    ("question", "what is the meaning of life"),
    ("question", "what sound does a purple giraffe make"),
    ("question", "why is the sky blue"),
    ("question", "how many planets fit in the sun"),
    ("question", "who painted the mona lisa"),
    ("personal", "my cousin visited last weekend and we talked for hours"),
    ("personal", "the kitchen needs repainting"),
    ("personal", "i read three articles today"),
    ("personal", "i had a weird morning"),
    ("personal", "i feel like pasta tonight"),
    ("personal", "coffee smells amazing"),
]

FAMILIES = ("wrapper", "reorder", "typo")
PER_FAMILY = 2        # accepted variants per (canonical, family), at most
MAX_ATTEMPTS = 60     # deterministic cap per (canonical, family)


# ------------------------------------------------------------------ helpers
def _typo(s, rng):
    """One realistic keyboard slip inside a single word."""
    words = [w for w in s.split(" ") if len(w) > 3]
    if not words:
        return s
    w = rng.choice(words)
    kind = rng.choice(["drop", "swap", "dup"])
    if kind == "drop":
        i = rng.randrange(1, len(w) - 1)
        w2 = w[:i] + w[i + 1:]
    elif kind == "swap":
        i = rng.randrange(1, len(w) - 2)
        w2 = w[:i] + w[i + 1] + w[i] + w[i + 2:]
    else:
        i = rng.randrange(1, len(w))
        w2 = w[:i] + w[i] + w[i:]
    return s.replace(w, w2, 1)


def _reorder(s):
    """Move a clause: 'add X to Y' -> 'Y to, add X'; else front the PP."""
    m = re.match(r"^(add|put|grab|log|toss|note) (.+?) (to|from|on) (.+)$", s)
    if m:
        return "%s %s, %s %s" % (m.group(4), m.group(3), m.group(1), m.group(2))
    m = re.match(r"^(.*?)\s+((?:on|at|with|for|from|to)\s+.*)$", s)
    if m:
        return "%s %s" % (m.group(2), m.group(1))
    return s


def _variant(base, family, rng):
    if family == "wrapper":
        wrap = (PREFIX_WRAPPERS if _IMPERATIVE.match(base)
                else SUFFIX_WRAPPERS)
        return rng.choice(wrap)(base)
    if family == "reorder":
        return _reorder(base)
    t = base
    for _ in range(rng.choice([2, 2, 3])):
        t = _typo(t, rng)
    return t


def _seed_root(root):
    """The paraphrase battery's SEED archives, so every tool resolves."""
    from paraphrase_battery import SEED as SEED_RECORDS
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in SEED_RECORDS.items():
        with open(os.path.join(user, fn), "w") as fh:
            json.dump(recs, fh)
    for _ in range(20):
        try:
            from rebartools.tool_ctl import ToolCtl
            return ToolCtl(user="default", data=root)
        except ValueError as e:
            missing = re.findall(r"archive file '([^']+)'", str(e))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    with open(p, "w") as fh:
                        json.dump([], fh)
    raise RuntimeError("registry still invalid after seeding")


def _reaches_decoder(text):
    """True iff the deterministic doorman hands this sentence to the decoder.

    One fresh seeded controller per sentence, decoder disabled: the only
    thing read is the abstain reason (plus the wrapper flag, which is what
    widens the reason set in _intent_fallback).
    """
    ctl = _seed_root("/tmp/rebar_fallback_probe")
    r = ctl.handle(text)
    reason = (r or {}).get("reason")
    if (r or {}).get("status") != "abstain":
        return False
    allowed = ALLOWED_REASONS
    if getattr(ctl, "_wrapper_stripped", False):
        allowed = ALLOWED_REASONS + WRAPPER_REASONS
    return reason in allowed


# --------------------------------------------------------------- generation
def generate():
    rng = random.Random(SEED)
    items, seen = [], set()
    for template, tool, action, fields in SPECS:
        slots = {name: rng.choice(pool)
                 for name, pool in SLOT_VALUES.items()
                 if "{%s}" % name in template}
        canonical = template.format(**slots)
        check = {fields[name]: slots[name] for name in fields if name in slots}
        gold = {"command": canonical, "tool": tool, "action": action}
        if check:
            gold["check"] = check
        for family in FAMILIES:
            got, attempts = 0, 0
            while got < PER_FAMILY and attempts < MAX_ATTEMPTS:
                attempts += 1
                base = (canonical if family == "typo"
                        else rng.choice(BASES[template]).format(**slots))
                cand = _variant(base, family, rng)
                if cand == canonical or cand == base or cand in seen:
                    continue
                if len(cand.encode("utf-8")) > MAX_BYTES:
                    continue
                if not _reaches_decoder(cand):
                    continue
                seen.add(cand)
                items.append({"id": "F%03d" % (len(items) + 1),
                              "kind": "fallback", "family": family,
                              "text": cand, "gold": gold})
                got += 1
    for family, text in ADVERSARIAL:
        if text in seen or len(text.encode("utf-8")) > MAX_BYTES:
            continue
        if not _reaches_decoder(text):
            continue
        seen.add(text)
        items.append({"id": "N%03d" % (len(items) + 1),
                      "kind": "adversarial", "family": family,
                      "text": text, "gold": {"status": "abstain"}})
    data = {"version": 1, "seed": SEED, "fallback_only": True,
            "note": ("fixed target - every sentence is one the deterministic "
                     "doorman hands to the intent decoder; regenerate only "
                     "with --regen"),
            "items": items}
    with open(BATTERY, "w") as fh:
        json.dump(data, fh, indent=1)
    return data


# ------------------------------------------------------------------ scoring
def _compile(template):
    parts = re.split(r"(\{[a-z]+\})", template)
    out = []
    for p in parts:
        m = re.fullmatch(r"\{([a-z]+)\}", p)
        if m:
            out.append(r"(?P<%s>.+?)" % m.group(1))
        else:
            out.append(re.escape(p))
    return re.compile("^%s$" % "".join(out), re.IGNORECASE)


_SPEC_RX = [(_compile(s[0]), s) for s in SPECS]


def _parse_command(prop):
    """Canonical text -> (spec, slots), or None when it is not a command."""
    text = " ".join((prop or "").split())
    for rx, spec in _SPEC_RX:
        m = rx.fullmatch(text)
        if m:
            return spec, m.groupdict()
    return None


def _has_command(prop):
    return bool((prop or "").strip()) and prop.strip().lower() != "none"


def _norm(field, value):
    if field == "amount":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def _check(prop, gold):
    """The paraphrase-battery contract: each present key is checked."""
    if gold.get("status") == "abstain":
        if _has_command(prop):
            return False, "decoded %r" % prop
        return True, ""
    parsed = _parse_command(prop)
    if parsed is None:
        return False, "not a canonical command: %r" % prop
    spec, slots = parsed
    if "tool" in gold and spec[1] != gold["tool"]:
        return False, "tool %s != %s" % (spec[1], gold["tool"])
    if "action" in gold and spec[2] != gold["action"]:
        return False, "action %s != %s" % (spec[2], gold["action"])
    for field, expected in (gold.get("check") or {}).items():
        slot = next((s for s, f in spec[3].items() if f == field), None)
        if slot is None:
            return False, "field %s not carried by %s" % (field, spec[0])
        got = _norm(field, slots.get(slot))
        if got != _norm(field, expected):
            return False, "field %s=%r != %r" % (field, slots.get(slot),
                                               expected)
    return True, ""


def _ckpt_facts(ckpt):
    """Window and weights digest as recorded on the checkpoint itself."""
    try:
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:
        return {"window": None, "weights_sha256": None}
    arm = ck.get("arm_kw") if isinstance(ck.get("arm_kw"), dict) else {}
    return {"window": int(arm.get("window", 128)),
            "weights_sha256": ck.get("weights_sha256")}


def score(ckpt):
    if not os.path.exists(BATTERY):
        raise SystemExit("no battery at %s - run with --regen first" % BATTERY)
    if not os.path.exists(ckpt):
        raise SystemExit("no checkpoint at %s" % ckpt)
    os.environ["REBAR_INTENT_CKPT"] = ckpt
    from organ import decoder
    if not decoder.available():
        raise SystemExit("decoder cannot load %s" % ckpt)
    data = json.load(open(BATTERY))
    decoder.decode("warm up the decoder before the timed battery")  # load
    rows = []
    for it in data["items"]:
        t0 = time.perf_counter()
        prop = decoder.decode(it["text"])
        ms = (time.perf_counter() - t0) * 1000.0
        ok, why = _check(prop, it["gold"])
        has = _has_command(prop)
        if it["gold"].get("status") == "abstain":
            outcome = "wrong" if has else "empty"
        else:
            outcome = ("exact" if has and prop.strip() ==
                       it["gold"]["command"] else
                       "wrong" if has else "empty")
        rows.append({"id": it["id"], "kind": it["kind"],
                     "family": it["family"], "text": it["text"],
                     "proposal": prop, "outcome": outcome,
                     "check": ok, "why": why, "ms": round(ms, 2)})
    pos = [r for r in rows if r["kind"] == "fallback"]
    neg = [r for r in rows if r["kind"] == "adversarial"]
    decoded = sum(1 for r in rows if r["outcome"] != "empty")
    exact = sum(1 for r in pos if r["outcome"] == "exact")
    wrong = (sum(1 for r in pos if r["outcome"] == "wrong")
             + sum(1 for r in neg if r["outcome"] == "wrong"))
    empty = sum(1 for r in rows if r["outcome"] == "empty")
    neg_decoded = sum(1 for r in neg if r["outcome"] == "wrong")
    check_pass = sum(1 for r in pos if r["check"])
    facts = _ckpt_facts(ckpt)
    metrics = {
        "window": facts["window"],
        "total": len(rows),
        "positive_total": len(pos),
        "negative_total": len(neg),
        "decoded": decoded,
        "exact_command": exact,
        "wrong_command": wrong,
        "empty_proposal": empty,
        "recall": round(exact / len(pos), 4) if pos else None,
        "wrong_command_rate": round(wrong / len(rows), 4),
        "empty_proposal_rate": round(empty / len(rows), 4),
        "false_positive_rate": (round(neg_decoded / len(neg), 4)
                                if neg else None),
        "check_pass": check_pass,
        "check_total": len(pos),
        "median_ms": round(statistics.median(r["ms"] for r in rows), 1),
        "by_family": {},
    }
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        metrics["by_family"][fam] = {
            "total": len(sub),
            "exact": sum(1 for r in sub if r["outcome"] == "exact"),
            "wrong": sum(1 for r in sub if r["outcome"] == "wrong"),
            "empty": sum(1 for r in sub if r["outcome"] == "empty"),
        }
    record = {"checkpoint": ckpt,
              "weights_sha256": facts["weights_sha256"],
              "metrics": metrics, "rows": rows}
    out = {"version": 1, "arms": {}}
    try:
        with open(RESULTS) as fh:
            old = json.load(fh)
        if isinstance(old.get("arms"), dict):
            out["arms"] = old["arms"]
    except Exception:
        pass
    out["arms"][ckpt] = record
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=1)
    label = os.path.basename(ckpt).replace(".pt", "")[:18]
    print("%-18s %6s %5s %7s %5s %5s %5s %6s %7s %7s" % (
        "ARM", "window", "total", "decoded", "exact", "wrong", "empty",
        "recall", "check", "med_ms"))
    print("%-18s %6s %5d %7d %5d %5d %5d %6s %7s %7s" % (
        label, metrics["window"], metrics["total"], decoded, exact, wrong,
        empty, metrics["recall"], "%d/%d" % (check_pass, len(pos)),
        metrics["median_ms"]))
    for r in rows:
        if r["outcome"] == "wrong" and r["kind"] == "fallback":
            print("  MISS %-4s %-7s %s -> %s  (%s)" % (
                r["id"], r["family"], r["text"][:44],
                r["proposal"][:44], r["why"]))
    for r in rows:
        if r["outcome"] == "wrong" and r["kind"] == "adversarial":
            print("  LEAK %-4s %-7s %s -> %s" % (
                r["id"], r["family"], r["text"][:44], r["proposal"][:44]))
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", action="store_true",
                    help="regenerate the fixed battery (seed %d)" % SEED)
    ap.add_argument("--ckpt", help="checkpoint to score (one arm per process)")
    args = ap.parse_args(argv)
    if args.regen:
        d = generate()
        kinds = {}
        fams = {}
        for it in d["items"]:
            kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
            fams[it["family"]] = fams.get(it["family"], 0) + 1
        print("generated %d items -> %s" % (len(d["items"]), BATTERY))
        print("  kinds: %s" % kinds)
        print("  families: %s" % fams)
        return d
    from organ import decoder
    score(args.ckpt or decoder._ckpt())


if __name__ == "__main__":
    main()
