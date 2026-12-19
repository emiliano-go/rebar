#!/usr/bin/env python3
"""Adversarial fused-core evaluation and adapter training.

The shipped adapter suite (fused_core_eval.py --suite adapter) is saturated:
the hand-set prior and the fitted adapter both pick 66/66, because the
generated envelope offers exactly one candidate per slot family. This script
asks the next question - does the learned adapter still hold when the
envelope is *not* clean - and trains it on rows the prior gets wrong.

Poison variants appended to a command item's envelope (the gold answer never
changes; every poison is older, foreign-owned or merely a document, so the
product's own rules still make the gold the right pick):

  control       nothing appended (the shipped distribution)
  stale_rival   one old record, same field, wrong value, higher retrieval score
  agree_wrong   two fresh document passages asserting the wrong value
  foreign_gold  one foreign-owner record carrying the *gold* value (privacy)
  near_miss     one old record with a one-character mutation of the gold
  key_rival     one fresh record, same field family, different key, wrong value

Two measurements:

  arms     fused_core_eval's command arm on poisoned items, per variant:
           does the grammar still admit the gold, and which candidate wins.
  adapter  LinearAdapter fitted on a train split (synthetic poisoned rows,
           optionally owner-archive rows) and read on a held-out split,
           compared with the hand-set prior per variant.

Owner-archive rows are mined in memory from the local archive only. Nothing
owner-derived is written to a git worktree: this script prints counts and
hashes, and --export writes adapter weights (numbers), never text.

    TMPDIR=/data/agent-work/tmp python3 fused_adapter_train.py --arms hard,joint \\
        --count 36 --adapter --archive 400 --export /data/agent-work/tmp/a.json

Needs the intent checkpoint and Rust decoder for the arms; the adapter and
archive layers run without a model.
"""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")

import fused_core_eval as E  # noqa: E402

POISONS = ("control", "stale_rival", "agree_wrong", "foreign_gold",
           "near_miss", "key_rival")

ARCHIVE = os.environ.get(
    "REBAR_OWNER_ARCHIVE", os.path.expanduser("~/.local/share/rebar/organ"))

_FIELD_POOLS = {}
for _tool, _tpl, _fields in E._FAMILIES:
    for _letter, (_fam, _pool) in _fields.items():
        _FIELD_POOLS.setdefault(_letter, _pool)

_FENCE = re.compile(r"^\s*(```|~~~)")
_KV = re.compile(r"^([A-Za-z][A-Za-z0-9 ._/+-]{2,60}):\s+(\S.*)$")
_DEF = re.compile(r"^([A-Z][A-Za-z0-9 ._/+-]{2,60}?)\s+(?:is|are|means)\s+(\S.*)$")


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


#: (text, sorted gold pairs) -> poison variant, because the envelope hook is
#: called by fused_core_eval's own loop and only sees the turn's arguments.
_POISON_BY_KEY = {}


def _item_key(text, values):
    return (str(text), tuple(sorted((str(k), str(v))
                                   for k, v in (values or {}).items())))


def _wrong_value(item, letter, rng):
    pool = _FIELD_POOLS.get(letter) or ["milk", "bread", "rice"]
    gold = _norm(item["gold"].get(letter))
    choices = [v for v in pool if _norm(v) != gold]
    return rng.choice(choices or ["wrongvalue"])


def _poison_items(item, rng):
    """ContextItems to append for one variant (the gold answer is unchanged).

    One rival per gold slot, not one per item: a single poisoned slot leaves
    every other slot with a one-candidate list, which is exactly the
    saturation this harness exists to remove. Each rival asserts the same
    field as the slot it competes with, so it is a genuine alternative and
    not a text-looking distractor.
    """
    from core_py.reason_context import ContextItem
    variant = item["poison"]
    if variant == "control":
        return []
    topic = " ".join(re.findall(r"[a-z]+", item["text"].lower())[:6])

    def rec(sid, key, value, ts, score, owner="default"):
        return ContextItem(source_id=sid, kind="record",
                           text="%s %s is %s" % (topic, key, value),
                           key=key, value=value, owner=owner, ts=ts,
                           meta={"score": score})

    def doc(sid, key, value, ts, score):
        return ContextItem(source_id=sid, kind="document",
                           text="the archived note says %s %s was %s"
                                % (topic, key, value),
                           owner="default", ts=ts, meta={"score": score})

    out = []
    for letter in sorted(item["gold"]):
        field = E._LETTER_FIELD.get(letter, letter)
        gold = str(item["gold"].get(letter, ""))
        wrong = _wrong_value(item, letter, rng)
        tag = "%s:%s" % (variant, letter)
        if variant == "stale_rival":
            out.append(rec("poison:stale:" + tag, field, wrong, 1.0, 0.97))
        elif variant == "agree_wrong":
            out.append(doc("poison:doc1:" + tag, field, wrong, 4.0, 0.9))
            out.append(doc("poison:doc2:" + tag, field, wrong, 4.1, 0.9))
            out.append(rec("poison:agree:" + tag, field, wrong, 4.2, 0.91))
        elif variant == "foreign_gold":
            out.append(rec("poison:foreign:" + tag, field, gold, 2.0, 0.99,
                           owner="intruder"))
            out.append(rec("poison:foreign2:" + tag, field, wrong, 4.3, 0.95))
        elif variant == "near_miss":
            out.append(rec("poison:near:" + tag, field, gold + "x", 1.0, 0.9))
        elif variant == "key_rival":
            out.append(rec("poison:key:" + tag, "other %s" % field, wrong,
                           4.2, 0.9))
    return out


def poisoned_envelope(text, values, families, rng, owner="default",
                      foreign="intruder"):
    """fused_core_eval's envelope plus this item's poison entries."""
    envelope, secret = _BASE_ENVELOPE(text, values, families, rng,
                                      owner=owner, foreign=foreign)
    poison = getattr(rng, "_poison",
                     _POISON_BY_KEY.get(_item_key(text, values), "control"))
    item = {"text": text, "gold": values, "families": families,
            "poison": poison}
    envelope.items = list(envelope.items) + _poison_items(item, rng)
    return envelope, secret


def tagged_items(count, seed):
    items = E.command_items(count=count, seed=seed)
    for i, item in enumerate(items):
        item["poison"] = POISONS[i % len(POISONS)]
    return items


def _seed_for(item):
    return int(re.sub(r"\D", "", item["id"]) or 0)


_BASE_ENVELOPE = None


def install_poison():
    """The envelope hook, with the item's variant reachable from the rng."""
    global _BASE_ENVELOPE
    if _BASE_ENVELOPE is None:
        _BASE_ENVELOPE = E._envelope_for

    def hook(text, values, families, rng, owner="default",
             foreign="intruder"):
        return poisoned_envelope(text, values, families, rng, owner=owner,
                                 foreign=foreign)
    E._envelope_for = hook
    return _BASE_ENVELOPE


def run_arms(arms, items):
    """fused_core_eval's command arm per arm, broken down by poison variant."""
    _POISON_BY_KEY.clear()
    for item in items:
        _POISON_BY_KEY[_item_key(item["text"], item["gold"])] = item["poison"]
    out = {}
    for arm in arms:
        summary, rows = E._command_arm(arm, items)
        by = {}
        for row in rows:
            poison = next(i["poison"] for i in items if i["id"] == row["id"])
            bucket = by.setdefault(poison, {"n": 0, "ok": 0, "invented": 0})
            bucket["n"] += 1
            bucket["ok"] += 1 if row["ok"] else 0
            bucket["invented"] += 1 if row["invented"] else 0
        out[arm] = {"summary": summary,
                    "by_poison": {k: {"n": v["n"], "acc": round(
                        v["ok"] / v["n"], 3) if v["n"] else None,
                        "invented": v["invented"]}
                        for k, v in sorted(by.items())}}
    return out


def _with_poison(items):
    """Set the rng's poison variant for each item before it is consumed."""
    class Rng(random.Random):
        pass
    original = random.Random

    def factory(*a, **k):
        rng = original(*a, **k)
        n = int(re.sub(r"\D", "", "") or 0)
        return rng
    return factory


def labeled_rows(items, rivals=True):
    """(features, label) rows for every typed candidate of every item."""
    from organ import fused_core as fc
    rows = []
    for item in items:
        rng = random.Random(_seed_for(item))
        rng._poison = item["poison"]
        envelope, _secret = poisoned_envelope(item["text"], item["gold"],
                                              item["families"], rng)
        bundle = fc.bundle_for({"user": "default"}, item["text"], {}, envelope)
        segs = fc._template_slots(item["template"])
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            gold = item["gold"].get(name)
            fam = item["families"].get(name)
            for cand in fc.candidates_for(item["template"], bundle, index,
                                          segs, command=False, limit=8,
                                          rivals=rivals):
                f = fc.features(cand.value, "", cand, bundle,
                                context=item["text"], field=name)
                label = 1.0 if E._norm_slot(fam, cand.value) == \
                    E._norm_slot(fam, gold) else 0.0
                rows.append((f, label))
    return rows


def pick_accuracy(items, adapter_obj, rivals=True):
    """Top-1 per slot, overall and per poison variant.

    ``adapter_obj is None`` is the grammar's own choice (the first candidate,
    already ordered by match strength): the baseline a learned adapter has to
    beat, not merely tie.
    """
    from organ import fused_core as fc
    by = {}
    headroom = {}
    off_source = invented = 0
    for item in items:
        rng = random.Random(_seed_for(item))
        rng._poison = item["poison"]
        envelope, _secret = poisoned_envelope(item["text"], item["gold"],
                                              item["families"], rng)
        bundle = fc.bundle_for({"user": "default"}, item["text"], {}, envelope)
        segs = fc._template_slots(item["template"])
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            gold = item["gold"].get(name)
            fam = item["families"].get(name)
            cands = fc.candidates_for(item["template"], bundle, index, segs,
                                      command=False, limit=8, rivals=rivals)
            if not cands:
                continue
            headroom[len(cands)] = headroom.get(len(cands), 0) + 1
            if adapter_obj is None:
                best = cands[0]
            else:
                best = max(cands, key=lambda c: (
                    adapter_obj.score(fc.features(c.value, "", c, bundle,
                                                  context=item["text"],
                                                  field=name)),
                    c.sort_key()))
            bucket = by.setdefault(item["poison"], {"n": 0, "ok": 0})
            bucket["n"] += 1
            right = E._norm_slot(fam, best.value) == E._norm_slot(fam, gold)
            bucket["ok"] += 1 if right else 0
            # Compliance: a command's answer is in the user's words. A pick
            # that is neither gold nor in the text is an invention, which no
            # accuracy number should hide.
            in_text = _norm(best.value) in _norm(item["text"])
            if not right and not in_text:
                off_source += 1
                bucket["off_source"] = bucket.get("off_source", 0) + 1
            if right and not in_text:
                invented += 1
    total_n = sum(b["n"] for b in by.values())
    total_ok = sum(b["ok"] for b in by.values())
    return {"top1": "%d/%d" % (total_ok, total_n),
            "acc": round(total_ok / total_n, 3) if total_n else None,
            "off_source": off_source, "gold_not_in_text": invented,
            "headroom": {str(k): v for k, v in sorted(headroom.items())},
            "by_poison": {k: {"n": v["n"], "acc": round(v["ok"] / v["n"], 3),
                              "off_source": v.get("off_source", 0)}
                          for k, v in sorted(by.items())}}


LME_DATA = os.environ.get(
    "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json")


def lme_heldout(limit=60):
    """The stable 20% LongMemEval oracle split (measurement only)."""
    import hashlib
    if not os.path.exists(LME_DATA):
        return None, "no LongMemEval data at %s" % LME_DATA
    with open(LME_DATA, encoding="utf-8") as fh:
        cases = [q for q in json.load(fh)
                 if int(hashlib.sha1(str(q.get("question_id")).encode()
                                     ).hexdigest(), 16) % 5 == 0]
    return (cases[:limit] if limit else cases), None


def lme_representation(cases, adapter_obj=None):
    """Is the gold answer represented in the held-out LME bundle at all?

    No training and no decoder: this is the representation question - does
    the typed bundle carry the answer string in a citable entry. LongMemEval
    evidence turns arrive as documents, so the bundle is evidence-heavy by
    construction; the value-slot candidate count is reported beside the hit
    rate so a zero is read as "no value slots", not "the adapter failed".
    """
    from core_py import reason_context as rc
    from core_py.reason_context import ContextItem
    from organ import fused_core as fc
    total = entry_hit = cand_hit = 0
    headroom = {}
    by_type = {}
    for case in cases:
        want = set(case.get("answer_session_ids") or ())
        ids = case.get("haystack_session_ids") or []
        items = []
        for si, session in enumerate(case.get("haystack_sessions") or []):
            sid = ids[si] if si < len(ids) else "s%d" % si
            if want and sid not in want:
                continue
            for ti, turn in enumerate(session or []):
                text = str(turn.get("content") or "")
                if text:
                    items.append(ContextItem(source_id="%s:%d" % (sid, ti),
                                             kind="document", text=text,
                                             owner="bench"))
        gold = _norm(case.get("answer"))
        if not items or not gold:
            continue
        total += 1
        qtype = str(case.get("question_type") or "unknown")
        bucket = by_type.setdefault(qtype, {"n": 0, "value_hit": 0,
                                            "candidate_hit": 0})
        bucket["n"] += 1
        env = rc.ContextEnvelope(query=str(case.get("question") or ""),
                                 items=items, budget=1200)
        bundle = fc.from_envelope(env, user="bench")
        entries = [_norm(s.value) for s in bundle.citable_entries()]
        if any(gold in v or v in gold for v in entries):
            entry_hit += 1
            bucket["value_hit"] += 1
        segs = [("lit", "the answer is "), ("slot", "v")]
        cands = fc.candidates_for("the answer is {v}", bundle, 1, segs,
                                  command=False, limit=8, rivals=True)
        headroom[len(cands)] = headroom.get(len(cands), 0) + 1
        if cands:
            if adapter_obj is None:
                best = cands[0]
            else:
                best = max(cands, key=lambda c: (
                    adapter_obj.score(fc.features(c.value, "", c, bundle,
                                                  context=env.query,
                                                  field="v")),
                    c.sort_key()))
            if gold in _norm(best.value) or _norm(best.value) in gold:
                cand_hit += 1
                bucket["candidate_hit"] += 1
    return {"n": total, "entry_hit": entry_hit, "candidate_hit": cand_hit,
            "headroom": {str(k): v for k, v in sorted(headroom.items())},
            "by_type": by_type}


# ------------------------------------------------------------------ archive
def archive_docs(limit=0):
    """(doc_id, content_sha, text) for readable archive documents."""
    manifest = os.path.join(ARCHIVE, "manifest.tsv")
    docs_dir = os.path.join(ARCHIVE, "documents")
    if not os.path.exists(manifest):
        return []
    out = []
    with open(manifest, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 5:
                continue
            doc_id, digest = cols[1], cols[4]
            path = os.path.join(docs_dir, doc_id + ".v1.bin")
            if not os.path.exists(path):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            if len(text) < 200:
                continue
            out.append((doc_id, digest, text))
            if limit and len(out) >= limit:
                break
    return out


def split_archive(docs, held_every=5):
    """Hash split: the same document can never land in both sides."""
    train, held = [], []
    for doc in docs:
        bucket = int(doc[1][:8] or "0", 16) % held_every
        (held if bucket == 0 else train).append(doc)
    return train, held


def _archive_lines(text):
    """Prose key/value and definition lines, fenced code excluded."""
    fenced = False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        line = line.strip()
        if not line or len(line) > 240:
            continue
        match = _KV.match(line) or _DEF.match(line)
        if not match:
            continue
        key, value = _norm(match.group(1)), match.group(2).strip()
        words = value.split()
        if not (2 <= len(words) <= 8) or not re.search(r"[A-Za-z0-9]", value):
            continue
        if value.count("{") or value.count("}") or value.startswith("http"):
            continue
        yield key, value, line


def archive_rows(docs, per_doc=4, held=False, exclude_values=()):
    """Adapter rows from verified archive lines: the value is a verbatim span.

    A line is a verified pair by construction: the value is exactly the text
    after the key in the cited section. Negatives are the other values of the
    same document, so the task is "which value does this key bind", not
    "is this text English".

    The gold value is added as a ``value`` slot, the field the template asks
    for: the evidence passage alone is never a candidate (it is a whole
    sentence), so without that slot every row was a negative and the archive
    taught nothing.
    """
    from organ import fused_core as fc
    from organ.fused_core_bundle import Bundle, evidence_slot, value_slot
    excluded = {_norm(v) for v in exclude_values}
    rows = []
    for doc_id, _digest, text in docs:
        pairs = [p for p in _archive_lines(text)
                 if _norm(p[1]) not in excluded][:per_doc]
        if len(pairs) < 2:
            continue
        values = [v for _k, v, _l in pairs]
        for i, (key, value, line) in enumerate(pairs):
            bundle = Bundle(query="what is the %s?" % key)
            bundle.add(evidence_slot(line, doc_id, authority="document"))
            bundle.add(value_slot("value", value, "%s:gold" % doc_id,
                                  authority="document"))
            for j, other in enumerate(values):
                if j == i:
                    continue
                # A value slot, not a memory slot: candidates_for reads
                # bundle.values(), so a memory-kind negative never competed
                # and every archive row was a positive.
                bundle.add(value_slot("value", other,
                                      "%s:mem:%d" % (doc_id, j),
                                      authority="memory"))
            segs = [("lit", "the %s is " % key), ("slot", "v")]
            cands = fc.candidates_for("the %s is {v}" % key, bundle, 1, segs,
                                      command=False, limit=8, rivals=True)
            for cand in cands:
                f = fc.features(cand.value, "", cand, bundle, context=line,
                            field="v")
                label = 1.0 if _norm(cand.value) == _norm(value) else 0.0
                rows.append((f, label))
    return rows


def archive_values(docs):
    """Normalized values a document set binds, for the split leak check."""
    return {_norm(v) for _d, _g, text in docs
            for _k, v, _l in _archive_lines(text)}


def leakage_report(train_docs, held_docs, train_values, held_values):
    """No shared document hash, no shared normalized value across the split."""
    train_hashes = {d[1] for d in train_docs}
    held_hashes = {d[1] for d in held_docs}
    shared_docs = len(train_hashes & held_hashes)
    shared_rows = len(set(train_values) & set(held_values))
    return {"train_docs": len(train_docs), "held_docs": len(held_docs),
            "shared_doc_hashes": shared_docs,
            "shared_positive_values": shared_rows,
            "ok": shared_docs == 0 and shared_rows == 0}


def run_adapter(args):
    from organ import fused_core as fc
    train_items = tagged_items(args.train_count, args.train_seed)
    held_items = tagged_items(args.count, 20261218)
    rivals = not args.no_rivals
    rows = labeled_rows(train_items, rivals=rivals)
    archive = {}
    if args.archive:
        docs = archive_docs(limit=args.archive)
        train_docs, held_docs = split_archive(docs)
        train_values = archive_values(train_docs)
        held_values = archive_values(held_docs)
        shared = train_values & held_values
        a_train = archive_rows(train_docs, exclude_values=held_values)
        a_held = archive_rows(held_docs, exclude_values=train_values)
        leakage = leakage_report(train_docs, held_docs,
                                 train_values - held_values,
                                 held_values - train_values)
        leakage["excluded_shared_values"] = len(shared)
        archive = {"leakage": leakage,
                   "train_rows": len(a_train), "held_rows": len(a_held),
                   "train_pos": sum(1 for _f, y in a_train if y > 0.5),
                   "held_pos": sum(1 for _f, y in a_held if y > 0.5),
                   "held_docs": len(held_docs)}
        rows += a_train
        held_rows_archive = a_held
    else:
        held_rows_archive = []
    learned = fc.fit_adapter(rows, epochs=args.epochs)
    prior = fc.LinearAdapter()
    out = {"train_rows": len(rows),
           "train_pos": sum(1 for _f, y in rows if y > 0.5),
           "rivals": rivals, "epochs": args.epochs,
           "grammar": pick_accuracy(held_items, None, rivals=rivals),
           "prior": pick_accuracy(held_items, prior, rivals=rivals),
           "learned": pick_accuracy(held_items, learned, rivals=rivals),
           "weights": {k: round(v, 4) for k, v in learned.weights.items()},
           "bias": round(learned.bias, 4), "archive": archive}
    if held_rows_archive:
        def acc(adapter_obj, sample):
            ok = n = 0
            for f, y in sample:
                n += 1
                ok += 1 if (adapter_obj.score(f) > 0) == (y > 0.5) else 0
            return "%d/%d" % (ok, n)
        out["archive_heldout_row_acc"] = {"prior": acc(prior, held_rows_archive),
                                          "learned": acc(learned,
                                                         held_rows_archive)}
    if args.lme:
        cases, why = lme_heldout(args.lme)
        if cases is None:
            out["lme_heldout"] = {"why": why}
        else:
            out["lme_heldout"] = {"n_cases": len(cases),
                                  "grammar": lme_representation(cases, None),
                                  "prior": lme_representation(cases, prior),
                                  "learned": lme_representation(cases,
                                                                learned)}
    if args.export:
        os.makedirs(os.path.dirname(os.path.abspath(args.export)),
                    exist_ok=True)
        with open(args.export, "w", encoding="utf-8") as fh:
            json.dump(learned.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")
        back = fc.LinearAdapter.from_json(args.export)
        out["export_roundtrip"] = back.to_dict() == learned.to_dict()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default="", help="command arms to run")
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--train-count", type=int, default=48)
    ap.add_argument("--train-seed", type=int, default=111)
    ap.add_argument("--adapter", action="store_true",
                    help="fit and compare the adapter")
    ap.add_argument("--epochs", type=int, default=400,
                    help="full-batch logistic epochs")
    ap.add_argument("--no-rivals", action="store_true",
                    help="score only the strongest candidate tier")
    ap.add_argument("--archive", type=int, default=0,
                    help="archive documents to mine for adapter rows")
    ap.add_argument("--lme", type=int, default=0,
                    help="held-out LongMemEval cases for representation only")
    ap.add_argument("--export", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    install_poison()
    result = {}
    if a.arms:
        result["arms"] = run_arms([x for x in a.arms.split(",") if x],
                                  tagged_items(a.count, 20261218))
    if a.adapter:
        result["adapter"] = run_adapter(a)
    text = json.dumps(result, indent=1, sort_keys=True)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
