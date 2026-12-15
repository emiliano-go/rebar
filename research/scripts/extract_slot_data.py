"""Training data for the byte-level slot extractor (args wall build).

Emits {"text": ..., "spans": [[start, end, kind], ...]} rows where a
span is an exact character range of the text (== byte range for the
ASCII-only rows kept here) and kind is "num" (digits) or "str".

Sources:
- SNIPS 2017 CIE TRAIN splits only: segmented utterances give the
  spans directly (entity segments are the slot text). The validate
  splits are the bench eval set and are NEVER emitted, so the SNIPS
  gate stays an unseen-text generalization measure.
- BFCL v3 simple: gold args, each acceptable value located as a
  word-boundary substring of the question (fit protocol, same as the
  decoder arms).
- BFCL v3 irrelevance: all-O negatives - most text is not a value.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tool_system"))

BFCL = "/data/bfcl_v3"
SNIPS = "/data/nlu-benchmark/2017-06-custom-intent-engines"
OUT = "/data/ornith-byte/slot_x"

INTENTS = ["AddToPlaylist", "BookRestaurant", "GetWeather", "PlayMusic",
           "RateBook", "SearchCreativeWork", "SearchScreeningEvent"]

RE_NUM = re.compile(r"-?\d+(?:\.\d+)?\Z")

# SNIPS annotates possessives and pronouns as slots (playlist_owner
# "my", object_select "this"); they are noise for a value tagger.
JUNK_VALS = {"my", "our", "the", "a", "an", "me", "i", "it", "this",
             "that", "one", "some", "any", "us", "you", "we"}


def kind_of(v):
    return "num" if RE_NUM.match(str(v).strip()) else "str"


def snips_rows():
    rows, skipped = [], 0
    for intent in INTENTS:
        # the _full train corpora (~2k utterances per intent, the
        # 13k benchmark) - the plain train_*.json is a 300-row subset.
        # One intent's full file is Latin-1 encoded (known corpus quirk):
        # read bytes and try utf-8 then latin-1. The validate splits stay
        # untouched as the honest gate.
        p = os.path.join(SNIPS, intent, "train_%s_full.json" % intent)
        raw = open(p, "rb").read()
        try:
            data = json.loads(raw.decode("utf-8"))[intent]
        except UnicodeDecodeError:
            data = json.loads(raw.decode("latin-1"))[intent]
        for item in data:
            text, spans = "", []
            for seg in item["data"]:
                if "entity" in seg:
                    s0, raw = len(text), seg["text"]
                    core = raw.strip()
                    if core and core.lower() not in JUNK_VALS:
                        off = raw.index(core)
                        spans.append([s0 + off, s0 + off + len(core),
                                      kind_of(core)])
                text += seg["text"]
            if not text.isascii():
                skipped += 1
                continue
            # drop overlaps (an entity inside an earlier span)
            spans.sort()
            keep, last_end = [], -1
            for s, e, k in spans:
                if s >= last_end:
                    keep.append([s, e, k])
                    last_end = e
            rows.append({"text": text, "spans": keep})
    return rows, skipped


def bfcl_rows():
    rows = []
    insts = [json.loads(l_) for l_ in
             open(os.path.join(BFCL, "BFCL_v3_simple.json")) if l_.strip()]
    gold = {}
    for line in open(os.path.join(BFCL, "gold_simple.json")):
        if line.strip():
            d = json.loads(line)
            gold[d["id"]] = d["ground_truth"]
    for inst in insts:
        q = inst["question"][0][0]["content"]
        spans = []
        for gt in gold.get(inst["id"], []):
            for fn, args in gt.items():
                for arg, vals in args.items():
                    for v in vals:
                        v = str(v).strip()
                        if not v or len(v) < 1:
                            continue
                        m = re.search(r"\b%s\b" % re.escape(v), q,
                                      re.IGNORECASE)
                        if m:
                            spans.append([m.start(), m.end(), kind_of(v)])
        spans.sort()
        keep, last_end = [], -1
        for s, e, k in spans:
            if s >= last_end:
                keep.append([s, e, k])
                last_end = e
        rows.append({"text": q, "spans": keep})
    for inst in [json.loads(l_) for l_ in
                 open(os.path.join(BFCL, "BFCL_v3_irrelevance.json"))
                 if l_.strip()]:
        rows.append({"text": inst["question"][0][0]["content"],
                     "spans": []})
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    srows, skipped = snips_rows()
    brows = bfcl_rows()
    rows = srows + brows
    # dedupe by text
    seen, uniq = set(), []
    for r in rows:
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        uniq.append(r)
    # held-out val: 3% of SNIPS train + 20 BFCL rows
    rng = __import__("random").Random(0)
    sidx = [i for i, r in enumerate(uniq) if r in srows]
    val_idx = set(rng.sample(sidx, max(1, len(sidx) * 3 // 100)))
    bidx = [i for i, r in enumerate(uniq) if r in brows and r["spans"]]
    val_idx.update(rng.sample(bidx, min(20, len(bidx))))
    tr = [r for i, r in enumerate(uniq) if i not in val_idx]
    va = [r for i, r in enumerate(uniq) if i in val_idx]
    with open(os.path.join(OUT, "train.jsonl"), "w") as f:
        for r in tr:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "val.jsonl"), "w") as f:
        for r in va:
            f.write(json.dumps(r) + "\n")
    n_span = sum(1 for r in tr if r["spans"])
    n_allO = len(tr) - n_span
    print("slot-data: train %d (%d with spans, %d all-O) val %d "
          "snips-skipped-nonascii %d" %
          (len(tr), n_span, n_allO, len(va), skipped))


if __name__ == "__main__":
    main()
