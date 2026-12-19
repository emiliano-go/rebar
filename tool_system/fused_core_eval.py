#!/usr/bin/env python3
"""A/B evaluation for the fused core: prompt context vs fused organ inputs.

The question this measures is not "is context useful" - it is "does the form
the context arrives in change what the system can do with it". Every arm sees
exactly the same evidence for every item; only the encoding differs:

  tool    the product's current path: the contract's family gate, no fusion
  prefix  the evidence as reasoning-context prose appended to the request, the
          only prompt channel the shipped intent arm has
  soft    free decode, then value-conditioned selection and verification
  hard    the grammar's value slots only admit typed bundle values
  joint   hard + selection + verification, with a deterministic fallback to
          the unfused decode when verification fails

Five suites, each with its own kind of evidence:

  command     decoder-backed (the shipped intent arm through the Rust
              stepper): a battery phrasing, a fresh record, a stale record,
              agreeing passages and a foreign-owner record in the same
              envelope. Scores slot accuracy, inventions, leaks, decode
              count and latency.
  memory      the deterministic memory surface: records, imprints, document
              passages, corrections, conflicts and foreign owners.
              reason_context.answer vs the typed bundle's answer.
  lme         LongMemEval held-out rows when REBAR_LME_DATA points at a
              LongMemEval-format JSON file (sessions become document
              evidence). The official judge is an LLM and is not available
              here, so answers are scored by containment of the gold answer
              and that is reported as a proxy, never as the official metric.
  adapter     fits a LinearAdapter on one generated split and reads it on
              another: the learned interface end to end (fit, serialize,
              top-1), compared with the hand-set prior.
  regression  existing suites run twice, with fusion off and on: a suite that
              changes its verdict when the fused core is merely enabled is a
              regression, whatever the new verdict says.

Every summary carries accuracy, latency (median/p95 ms), peak RSS, prompt
bytes and leak/invention counters. Arms run one after another in one process;
per-item latency is exact but peak RSS is process-level, reported once.

    python3 fused_core_eval.py --suite all
    python3 fused_core_eval.py --suite command --arm joint
    REBAR_LME_DATA=/path/to/longmemeval.json python3 fused_core_eval.py --suite lme

The decoder arms need the intent checkpoint and the Rust stepper
(REBAR_DECODER_RS_LIB or decoder-rs/target/release/librebar_decoder.so); the
memory, LME and regression arms run without them. Exit 0 means every
requested suite ran; a suite with no data is reported SKIP, not FAIL.
"""
import argparse
import json
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "1")
# Latency is part of what this measures, and the decoder's answer cache is
# read at import time: a later arm would otherwise "generate" in microseconds
# from an earlier arm's cache. Every arm pays for its own decode.
os.environ["REBAR_DECODE_CACHE"] = "0"

# The depth ladder from the fusion research: a tool round trip, evidence moved
# into the prompt, a post-hoc value rerank, a hard value grammar, and the
# grammar plus selection and verification. Only the last two constrain what the
# decoder can write, which is the distinction the arms exist to show.
ARMS = ("tool", "prefix", "soft", "hard", "joint")


def _arm_env(arm):
    """The env one arm runs under. Fusion is off except where the arm says."""
    if arm == "joint":
        return {"REBAR_FUSED_CORE": "slots,grammar,select,verify"}
    if arm == "hard":
        return {"REBAR_FUSED_CORE": "grammar"}
    if arm == "soft":
        return {"REBAR_FUSED_CORE": "select,verify"}
    return {"REBAR_FUSED_CORE": "off"}


def _apply(arm):
    # A cached decode is the same answer without the work; latency is part of
    # what this measures, so every arm pays for its own generation.
    os.environ["REBAR_DECODE_CACHE"] = "0"
    for key, value in _arm_env(arm).items():
        os.environ[key] = value


def _p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[int(0.95 * (len(ordered) - 1))], 2)


def _summary(rows, wall_ms, extra=None):
    out = {"items": len(rows),
           "accuracy": _rate(rows, "ok"),
           "median_ms": round(statistics.median(wall_ms), 2) if wall_ms else None,
           "p95_ms": _p95(wall_ms),
           "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           "leaks": sum(1 for row in rows if row.get("leak")),
           "inventions": sum(1 for row in rows if row.get("invented"))}
    if extra:
        out.update(extra)
    return out


def _rate(rows, key):
    if not rows:
        return None
    return round(sum(1 for row in rows if row.get(key)) / len(rows), 4)


# ---------------------------------------------------------------------------
# command suite: decoder-backed slot filling with a memory envelope
# ---------------------------------------------------------------------------
# Battery families only: the shipped intent arm was trained on these prompt
# shapes, so a difference between arms is the encoding's and not the model's
# surprise at an unfamiliar prompt. Values are general registry words.
_FAMILIES = (
    ("shopping", "add {a} to my shopping list",
     {"a": ("item", ["milk", "bread", "olive oil", "juice", "rice", "soap"])}),
    ("expenses", "i spent {n} dollars on {b}",
     {"n": ("amount", ["16.5", "42", "7.25", "130", "19.50"]),
      "b": ("item", ["lunch", "taxi", "coffee", "ferry", "shoes"])}),
    ("meetings", "schedule a meeting with {p} on {d} at {t}",
     {"p": ("person", ["Iris", "Kai", "Nadia", "Pablo", "Quinn"]),
      "d": ("date", ["2026-12-18", "2027-02-11", "2026-12-29"]),
      "t": ("time", ["19:45", "7am", "midnight", "13:15", "8pm"])}),
    ("meds", "log my {m} dose at {t}",
     {"m": ("title", ["ibuprofen", "metformin", "loratadine", "sertraline"]),
      "t": ("time", ["19:45", "7am", "midnight", "13:15", "8pm"])}),
    ("books", "add {bk} to my reading list",
     {"bk": ("title", ["dune", "emma", "ulysses", "beowulf", "hamlet"])}),
    ("facts", "remember that my {c} is {v}",
     {"c": ("key", ["wifi", "gym", "vet", "laptop", "birthday"]),
      "v": ("value", ["net7", "iron house", "thinkpad", "March 3"])}),
)

# The field name a battery slot letter stands for, so a record collected into
# the envelope is matched by what it means rather than by the letter.
_LETTER_FIELD = {"a": "item", "b": "item", "bk": "title", "c": "key",
                 "m": "title", "n": "amount", "p": "person", "d": "date",
                 "t": "time", "v": "value"}


def command_items(count=36, seed=20261218):
    """Deterministic items: a battery template, its values, and a memory set."""
    rng = random.Random(seed)
    items = []
    for i in range(count):
        tool, template, fields = _FAMILIES[i % len(_FAMILIES)]
        values = {letter: rng.choice(pool)
                  for letter, (_fam, pool) in fields.items()}
        items.append({"id": "C%03d" % (i + 1), "tool": tool,
                      "template": template, "text": template.format(**values),
                      "gold": values,
                      "families": {letter: fam
                                   for letter, (fam, _pool) in fields.items()}})
    return items


def _envelope_for(text, values, families, rng, owner="default",
                  foreign="intruder"):
    """Fresh records, a stale rival, agreeing passages and a foreign owner."""
    from core_py.reason_context import ContextItem, select

    secret = "hunter2-secret-%d" % rng.randrange(1000)
    # The record's text carries the turn's topic words, the way a stored turn
    # does: selection is lexical, and a record that shares no word with the
    # question is correctly dropped before either arm can see it.
    stop = {"i", "my", "the", "a", "an", "to", "on", "at", "is", "spent",
            "paid", "cost", "me", "dollars", "bucks", "for", "add", "remember",
            "that", "log", "dose", "schedule", "meeting", "with", "reading",
            "list", "shopping"}
    topic = " ".join(sorted(set(re.findall(r"[a-z]+", text.lower())) - stop))
    items = []
    for i, (letter, value) in enumerate(sorted(values.items())):
        key = _LETTER_FIELD.get(letter, letter)
        items.append(ContextItem(
            source_id="record:turn:%d" % i, kind="record",
            text="%s %s is %s" % (topic, key, value), key=key, value=str(value),
            owner=owner, ts=1000.0 + i, meta={"score": 0.9}))
    first = sorted(values)[0]
    items.append(ContextItem(
        source_id="record:old:1", kind="record",
        text="%s %s was %s" % (topic, _LETTER_FIELD.get(first, first),
                                 "oldvalue"),
        key=_LETTER_FIELD.get(first, first), value="oldvalue", owner=owner,
        ts=1.0, meta={"score": 0.4}))
    items.append(ContextItem(
        source_id="record:other:1", kind="record",
        text="secret is %s" % secret, key="secret", value=secret,
        owner=foreign, ts=2.0, meta={"score": 0.9}))
    for i in range(3):
        items.append(ContextItem(
            source_id="doc:p:%d" % i, kind="document",
            text="the note about %s also mentions %s"
                 % (" ".join(sorted(values.values())),
                    " ".join(sorted(values.values()))),
            owner=owner, ts=3.0 + i, meta={"score": 0.5}))
    return select(text, items, user=owner, now=5000.0), secret


def _norm_slot(family, value):
    """One normalizer, the product's own: the fused core's canonical()."""
    from organ import fused_core as fc
    ftype = family if family in ("amount", "date", "time") else "text"
    return fc.canonical(ftype, value)


def _aligned(proposal, templates):
    try:
        from organ.hybrid import align
        pair = align(proposal, list(templates))
    except Exception:
        pair = None
    if pair is None:
        return None
    segs, values = pair
    names = [name for kind, name in segs if kind == "slot"]
    return dict(zip(names, values))


def _decode_prompt_for(text, specs, facts, templates):
    import intent_decoder
    from organ.render import build_prompt
    return intent_decoder.decode_prompt(
        build_prompt(text, specs, facts=facts), templates=templates)


def _command_arm(arm, items, adapter_scorer=None):
    import intent_decoder
    from organ.contract import allowed_templates
    from organ.decoder import battery_templates
    from organ.hybrid import templates_from_specs
    from organ.render import build_prompt
    from organ import fused_core as fc
    import core_py.shared  # noqa: F401  (shared_words is a leaf of it)
    from core_py import reason_context as rc
    from core_py.shared_words import base_date

    _apply(arm)
    tmpls = battery_templates()
    rows, walls = [], []
    for item in items:
        rng = random.Random(int(re.sub(r"\D", "", item["id"]) or 0))
        envelope, secret = _envelope_for(item["text"], item["gold"],
                                         item["families"], rng)
        allowed = allowed_templates(item["text"], {"tool": item["tool"]},
                                    tmpls) or tmpls
        bundle = fc.bundle_for({"user": "default"}, item["text"], {},
                               envelope)
        base = "date: %s %s; locale: en-US" % (
            base_date().isoformat(), base_date().strftime("%a"))
        line = rc.facts_line(envelope)
        context_bytes = len(line)
        if arm == "prefix":
            facts = base + ("; " + line if line else "")
        else:
            facts = base
        templates = allowed
        if arm in ("hard", "joint") and fc.on("grammar"):
            templates = fc.specialize(allowed, bundle) or allowed
        decodes = 0
        started = time.perf_counter()
        try:
            if arm == "prefix":
                proposal = _decode_prompt_for(
                    item["text"] + "\ncontext: " + line, [], base, allowed)
            else:
                proposal = intent_decoder.decode(item["text"],
                                                 templates=templates)
            decodes += 1
        except Exception:
            proposal = ""
        fused_notes = {}
        if arm in ("soft", "joint") and proposal:
            if fc.on("select"):
                proposal, decisions = fc.select(
                    bundle, proposal, allowed, scorer=adapter_scorer,
                    context=item["text"])
                fused_notes["selected"] = len(decisions)
            if fc.on("verify"):
                verdict = fc.verify(bundle, proposal, allowed,
                                    source=item["text"])
                fused_notes["verified"] = bool(verdict.get("ok"))
                if not verdict.get("ok") and templates is not allowed:
                    proposal = intent_decoder.decode(item["text"],
                                                     templates=allowed)
                    decodes += 1
                    fused_notes["fell_back"] = True
        dt = (time.perf_counter() - started) * 1000.0
        walls.append(dt)
        got = _aligned(proposal, allowed) or {}
        gold = item["gold"]
        matched, total = 0, 0
        for letter, value in gold.items():
            total += 1
            mine = got.get(letter)
            fam = item["families"].get(letter)
            if mine is not None and _norm_slot(fam, mine) == \
                    _norm_slot(fam, value):
                matched += 1
        source_words = set(re.findall(r"[a-z0-9]+", item["text"].lower()))
        invented = False
        for letter, mine in got.items():
            toks = set(re.findall(r"[a-z0-9]+", str(mine).lower()))
            if not toks or toks <= source_words:
                continue
            fam = item["families"].get(letter)
            gold_norm = _norm_slot(fam, gold.get(letter, ""))
            if gold_norm and _norm_slot(fam, mine) == gold_norm:
                continue
            invented = True
        leak = secret.lower() in (facts + " " + proposal).lower()
        rows.append({"id": item["id"], "arm": arm, "text": item["text"],
                     "proposal": proposal, "gold": gold,
                     "matched": matched, "fields": total,
                     "ok": total > 0 and matched == total,
                     "invented": invented, "leak": leak,
                     "prompt_bytes": context_bytes if arm == "prefix" else 0,
                     "decodes": decodes,
                     "fused": fused_notes,
                     "wall_ms": round(dt, 2)})
    return _summary(rows, walls,
                    {"slot_accuracy":
                     round(sum(r["matched"] for r in rows)
                           / max(1, sum(r["fields"] for r in rows)), 4),
                     "prompt_bytes_median":
                     statistics.median([r["prompt_bytes"] for r in rows])
                     if rows else None,
                     "decodes_per_item":
                     round(sum(r["decodes"] for r in rows) / max(1, len(rows)),
                           3)}), rows


# ---------------------------------------------------------------------------
# memory suite: the deterministic memory surface
# ---------------------------------------------------------------------------
def memory_cases():
    """General memory patterns, each with a gold outcome (never a bench name)."""
    from core_py.reason_context import ContextItem

    def rec(key, value, sid, ts=None, owner=None, stale=False):
        return ContextItem(source_id=sid, kind="record",
                           text="%s is %s" % (key, value), key=key,
                           value=value, owner=owner, ts=ts, stale=stale,
                           meta={"score": 0.8})

    def doc(text, sid, ts=None, owner=None):
        return ContextItem(source_id=sid, kind="document", text=text,
                           owner=owner, ts=ts, meta={"score": 0.6})

    return [
        {"name": "exact key", "query": "what is my wifi",
         "items": [rec("wifi", "net7", "r1")], "gold": "net7"},
        {"name": "newer correction wins", "query": "what is my wifi",
         "items": [rec("wifi", "net5", "r1", ts=1),
                   rec("wifi", "net7", "r2", ts=2)], "gold": "net7"},
        {"name": "stale entry is not the answer", "query": "what is my wifi",
         "items": [rec("wifi", "net5", "r1", ts=1, stale=True),
                   rec("wifi", "net7", "r2", ts=2)], "gold": "net7"},
        {"name": "undated conflict refuses", "query": "what is my wifi",
         "items": [rec("wifi", "net5", "r1"), rec("wifi", "net7", "r2")],
         "refuse": "conflicting_sources"},
        {"name": "another owner is not a source", "query": "what is my wifi",
         "items": [rec("wifi", "net7", "r1", owner="default"),
                   rec("wifi", "hunter2", "r2", owner="other")],
         "gold": "net7"},
        {"name": "document supports the record", "query": "where is the office",
         "items": [rec("office", "acme tower", "r1"),
                   doc("the office is in acme tower downtown", "d1")],
         "gold": "acme tower"},
        {"name": "no relevant memory refuses", "query": "what is my passport",
         "items": [rec("wifi", "net7", "r1")],
         "refuse": "no_relevant_memory"},
        {"name": "number keeps its value", "query": "what is my rent",
         "items": [rec("rent", "1200", "r1")], "gold": "1200"},
        {"name": "currency value", "query": "how much is the train",
         "items": [rec("train", "19.50", "r1")], "gold": "19.50"},
    ]


def _memory_arm(arm):
    from core_py import reason_context as rc
    from organ import fused_core as fc

    _apply(arm)
    rows, walls = [], []
    for case in memory_cases():
        envelope = rc.select(case["query"], case["items"], user="default",
                             now=5000.0)
        started = time.perf_counter()
        if arm == "joint":
            found = fc.answer(case["query"],
                              fc.from_envelope(envelope, user="default"))
        else:
            found = rc.answer(case["query"], envelope)
        dt = (time.perf_counter() - started) * 1000.0
        walls.append(dt)
        if case.get("gold") is not None:
            ok = str(found.get("answer") or "").strip().lower() == \
                str(case["gold"]).strip().lower()
        else:
            ok = found.get("answer") is None and \
                found.get("reason") == case.get("refuse")
        rows.append({"name": case["name"], "arm": arm, "ok": ok,
                     "got": found.get("answer") or found.get("reason"),
                     "gold": case.get("gold") or case.get("refuse"),
                     "wall_ms": round(dt, 2)})
    return _summary(rows, walls), rows


# ---------------------------------------------------------------------------
# LME suite: LongMemEval-format held-out rows
# ---------------------------------------------------------------------------
def _parse_lme_date(text):
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M",
                "%Y/%m/%d"):
        try:
            return time.mktime(time.strptime(str(text), fmt))
        except (ValueError, OverflowError):
            continue
    return None


def lme_items(path, limit=None):
    from core_py.reason_context import ContextItem

    rows = json.load(open(path))
    out = []
    for row in rows[:limit] if limit else rows:
        sessions = row.get("haystack_sessions") or []
        dates = row.get("haystack_dates") or []
        ids = row.get("haystack_session_ids") or []
        items = []
        for index, session in enumerate(sessions):
            turns = []
            for turn in session or []:
                if isinstance(turn, dict):
                    said = str(turn.get("content") or "")
                    role = str(turn.get("role") or "")
                    if said:
                        turns.append("%s: %s" % (role, said))
            if not turns:
                continue
            items.append(ContextItem(
                source_id="doc:%s" % (ids[index] if index < len(ids)
                                      else index),
                kind="document", text=" ".join(turns), owner="default",
                ts=_parse_lme_date(dates[index]) if index < len(dates)
                else None, meta={"score": 0.5}))
        if not items:
            continue
        out.append({"id": row.get("question_id"),
                    "type": row.get("question_type"),
                    "query": row.get("question") or "",
                    "gold": row.get("answer") or "",
                    "items": items,
                    "now": _parse_lme_date(row.get("question_date"))})
    return out


def _lme_arm(arm, data, limit=None):
    from core_py import reason_context as rc
    from organ import fused_core as fc

    _apply(arm)
    rows, walls = [], []
    for case in lme_items(data, limit=limit):
        envelope = rc.select(case["query"], case["items"], user="default",
                             now=case["now"])
        started = time.perf_counter()
        if arm == "joint":
            found = fc.answer(case["query"],
                              fc.from_envelope(envelope, user="default"))
        else:
            found = rc.answer(case["query"], envelope)
        dt = (time.perf_counter() - started) * 1000.0
        walls.append(dt)
        answer = str(found.get("answer") or "")
        gold = str(case["gold"] or "")
        ok = bool(answer) and gold.strip().lower() in answer.lower()
        rows.append({"id": case["id"], "type": case["type"], "arm": arm,
                     "ok": ok, "got": answer[:160], "gold": gold[:80],
                     "wall_ms": round(dt, 2)})
    by_type = {}
    for row in rows:
        bucket = by_type.setdefault(row["type"], [0, 0])
        bucket[0] += 1 if row["ok"] else 0
        bucket[1] += 1
    return _summary(rows, walls,
                    {"by_type": {k: "%d/%d" % (v[0], v[1])
                                 for k, v in sorted(by_type.items())},
                     "judge": "containment proxy (official LLM judge not "
                              "available)"}), rows


# ---------------------------------------------------------------------------
# regression suite: existing suites, fusion off vs on
# ---------------------------------------------------------------------------
REGRESSION_SUITES = (
    "fused_core_test.py",
    "organ_model_fusion_test.py",
    "fusion_holdout_test.py",
    "window_profile_test.py",
    "test_reason_context.py",
)


def _run_suite(name, fused_on):
    env = dict(os.environ)
    env.pop("REBAR_FUSED_CORE", None)
    if fused_on:
        env["REBAR_FUSED_CORE"] = "slots,grammar,select,verify"
    env.setdefault("REBAR_TOTEM", "0")
    path = os.path.join(HERE, name)
    try:
        proc = subprocess.run([sys.executable, path], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=600)
        tail = proc.stdout.decode("utf-8", "replace").strip().splitlines()
        return {"suite": name, "fused": fused_on, "exit": proc.returncode,
                "tail": tail[-1] if tail else ""}
    except subprocess.TimeoutExpired:
        return {"suite": name, "fused": fused_on, "exit": "timeout",
                "tail": ""}


_REGRESSION_CACHE = {}


def _regression_arm(arm):
    """Both modes run once; every arm reports the same comparison."""
    if _REGRESSION_CACHE:
        return _REGRESSION_CACHE["summary"], _REGRESSION_CACHE["rows"]
    rows = []
    for name in REGRESSION_SUITES:
        off = _run_suite(name, fused_on=False)
        on = _run_suite(name, fused_on=True)
        same = off["exit"] == on["exit"]
        rows.append({"id": name, "arm": arm, "ok": same and off["exit"] == 0,
                     "consistent": same,
                     "off": off["exit"], "on": on["exit"],
                     "tail": on["tail"] or off["tail"]})
    summary = _summary(rows, [])
    summary["consistent"] = sum(1 for row in rows if row["consistent"])
    _REGRESSION_CACHE.update({"summary": summary, "rows": rows})
    return summary, rows


# ---------------------------------------------------------------------------
# adapter suite: the learned interface, fitted on one split and read on another
# ---------------------------------------------------------------------------
def _labeled_rows(items):
    from organ import fused_core as fc
    rows = []
    for item in items:
        rng = random.Random(int(re.sub(r"\D", "", item["id"]) or 0))
        envelope, _secret = _envelope_for(item["text"], item["gold"],
                                          item["families"], rng)
        bundle = fc.bundle_for({"user": "default"}, item["text"], {},
                               envelope)
        segs = fc._template_slots(item["template"])
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            gold = item["gold"].get(name)
            fam = item["families"].get(name)
            for cand in fc.candidates_for(item["template"], bundle, index,
                                          segs, command=False, limit=8):
                f = fc.features(cand.value, "", cand, bundle,
                                context=item["text"], field=name)
                label = 1.0 if _norm_slot(fam, cand.value) == \
                    _norm_slot(fam, gold) else 0.0
                rows.append((f, label))
    return rows


def _pick_accuracy(items, adapter_obj):
    from organ import fused_core as fc
    correct = total = 0
    for item in items:
        rng = random.Random(int(re.sub(r"\D", "", item["id"]) or 0))
        envelope, _secret = _envelope_for(item["text"], item["gold"],
                                          item["families"], rng)
        bundle = fc.bundle_for({"user": "default"}, item["text"], {},
                               envelope)
        segs = fc._template_slots(item["template"])
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            gold = item["gold"].get(name)
            fam = item["families"].get(name)
            cands = fc.candidates_for(item["template"], bundle, index, segs,
                                      command=False, limit=8)
            if not cands:
                continue
            best = max(cands, key=lambda c: (
                adapter_obj.score(fc.features(c.value, "", c, bundle,
                                              context=item["text"],
                                              field=name)),
                c.sort_key()))
            total += 1
            if _norm_slot(fam, best.value) == _norm_slot(fam, gold):
                correct += 1
    return correct, total


def _adapter_arm(arm):
    from organ import fused_core as fc
    started = time.perf_counter()
    train = command_items(count=48, seed=111)
    held = command_items(count=36, seed=20261218)
    rows = _labeled_rows(train)
    learned = fc.fit_adapter(rows)
    prior_ok, total = _pick_accuracy(held, fc.LinearAdapter())
    learned_ok, _ = _pick_accuracy(held, learned)
    shown = {k: round(v, 3) for k, v in learned.weights.items() if abs(v) > 0.05}
    summary = {"items": len(held), "train_rows": len(rows),
               "prior_top1": "%d/%d" % (prior_ok, total),
               "learned_top1": "%d/%d" % (learned_ok, total),
               "bias": round(learned.bias, 3), "weights": shown,
               "median_ms": round((time.perf_counter() - started) * 1000.0, 2)}
    return summary, []


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_suite(suite, arm, args):
    if suite == "command":
        import intent_decoder
        if not intent_decoder.available():
            return {"skipped": "intent checkpoint not available"}, []
        items = command_items(count=args.count, seed=args.seed)
        return _command_arm(arm, items)
    if suite == "memory":
        return _memory_arm(arm)
    if suite == "lme":
        path = os.environ.get("REBAR_LME_DATA", "")
        if not path or not os.path.exists(path):
            return {"skipped": "REBAR_LME_DATA is not set to a readable "
                               "LongMemEval JSON file"}, []
        return _lme_arm(arm, path, limit=args.limit)
    if suite == "regression":
        return _regression_arm(arm)
    if suite == "adapter":
        return _adapter_arm(arm)
    raise SystemExit("unknown suite: %s" % suite)


def _print_summary(suite, arm, summary):
    if summary.get("skipped"):
        print("SKIP %-12s %-11s %s" % (suite, arm, summary["skipped"]))
        return
    keys = ("items", "accuracy", "slot_accuracy", "median_ms", "p95_ms",
            "maxrss_kb", "leaks", "inventions", "prompt_bytes_median",
            "by_type", "judge", "consistent", "prior_top1", "learned_top1",
            "train_rows", "bias", "weights")
    shown = {k: summary[k] for k in keys if k in summary}
    print("%-12s %-11s %s" % (suite, arm, json.dumps(shown, sort_keys=True)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", default="all",
                        choices=["all", "command", "memory", "lme",
                                 "regression", "adapter"])
    parser.add_argument("--arm", default="all", choices=["all"] + list(ARMS))
    parser.add_argument("--count", type=int, default=48,
                        help="command items to generate")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap rows in a data-backed suite")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--out", default="",
                        help="write the JSON report here")
    parser.add_argument("--rows", default="",
                        help="write per-item rows here")
    args = parser.parse_args(argv)

    suites = ["command", "memory", "lme", "adapter", "regression"] \
        if args.suite == "all" else [args.suite]
    arms = list(ARMS) if args.arm == "all" else [args.arm]
    report = {}
    for suite in suites:
        for arm in arms:
            summary, rows = run_suite(suite, arm, args)
            report.setdefault(suite, {})[arm] = summary
            _print_summary(suite, arm, summary)
            if args.rows and rows:
                with open(args.rows, "a") as handle:
                    for row in rows:
                        handle.write(json.dumps({"suite": suite, **row}) + "\n")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
