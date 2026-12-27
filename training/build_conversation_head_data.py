#!/usr/bin/env python3
"""Open-data build for the multilingual conversation-type head.

Sources (no benchmark episodes, no BFCL gold):
- MASSIVE 1.1 (AmazonScience, CC-BY-4.0): 51 languages, 60 assistant intents,
  18 scenarios.  Fine label = intent; coarse type from the dataset's intent
  taxonomy (greet -> social, music liking/disliking -> preference, rest action).
- MRDA via SILICONE (CC-BY-SA-4.0): 5 general dialogue acts
  (statement/question/backchannel/follow-me/declarative question).
"""
import argparse, csv, glob, json, os, random
from collections import Counter, defaultdict

COARSE_INTENT = {
    "general_greet": "social",
    "music_likeness": "preference",
    "music_dislikeness": "preference",
}
COARSE_ACT = {"b": "social", "s": "statement", "q": "request",
              "d": "request", "f": "request"}
MWOZ_SOCIAL = {"general-thank", "general-bye", "general-greet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--massive-dir", default="/data/agent-work/tmp/massive/1.1/data")
    ap.add_argument("--mrda-dir", default="/data/agent-work/tmp/mrda")
    ap.add_argument("--out-dir", default="/data/agent-work/tmp")
    ap.add_argument("--per-lang-intent", type=int, default=25)
    ap.add_argument("--eval-per-lang", type=int, default=80)
    ap.add_argument("--mrda-train", type=int, default=14000)
    ap.add_argument("--mrda-eval", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    train, eval_rows = [], []
    intent_paths = sorted(glob.glob(os.path.join(args.massive_dir, "*.jsonl")))
    per_lang = defaultdict(lambda: defaultdict(list))
    per_lang_test = defaultdict(list)
    for path in intent_paths:
        lang = os.path.basename(path).replace(".jsonl", "")
        with open(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("partition") == "train":
                    per_lang[lang][r["intent"]].append(r)
                elif r.get("partition") in ("dev", "test"):
                    per_lang_test[lang].append(r)
    intents = sorted({r["intent"] for d in per_lang.values()
                      for rows in d.values() for r in rows})
    for lang, by_intent in per_lang.items():
        for intent in intents:
            rows = by_intent.get(intent, [])
            rng.shuffle(rows)
            for r in rows[:args.per_lang_intent]:
                train.append({"text": r["utt"], "task": "intent", "label": intent,
                              "coarse": COARSE_INTENT.get(intent, "request"),
                              "coarse_train": True,
                              "lang": lang, "source": "MASSIVE_1.1"})
    for lang, rows in per_lang_test.items():
        rng.shuffle(rows)
        for r in rows[:args.eval_per_lang]:
            eval_rows.append({"text": r["utt"], "task": "intent", "label": r["intent"],
                              "coarse": COARSE_INTENT.get(r["intent"], "request"),
                              "coarse_train": True,
                              "lang": lang, "source": "MASSIVE_1.1"})
    # MRDA general dialogue acts
    for split, cap, target in (("train.csv", args.mrda_train, train),
                               ("test.csv", args.mrda_eval, eval_rows)):
        rows = []
        with open(os.path.join(args.mrda_dir, split)) as fh:
            for r in csv.DictReader(fh):
                text = str(r.get("Utterance") or "").strip()
                act = str(r.get("Dialogue_Act") or "").strip()
                if text and act:
                    rows.append((text, act))
        rng.shuffle(rows)
        for text, act in rows[:cap]:
            target.append({"text": text, "task": "act", "label": act,
                           "coarse": COARSE_ACT.get(act, "request"),
                           "coarse_train": False,
                           "lang": "en", "source": "MRDA_SILICONE"})
    # MultiWOZ 2.2 user acts: thank/bye/greet + request/inform
    mwoz_dir = os.path.join(os.path.dirname(args.mrda_dir), "multiwoz")
    acts_path = os.path.join(os.path.dirname(args.mrda_dir), "multiwoz_dialog_acts.json")
    if os.path.exists(acts_path) and os.path.isdir(mwoz_dir):
        with open(acts_path) as fh:
            mwoz_acts = json.load(fh)
        mwoz_train, mwoz_eval = [], []
        for split, cap, target in (("train_001.json", 10000, mwoz_train),
                                   ("dev_001.json", 2500, mwoz_eval)):
            path = os.path.join(mwoz_dir, split)
            if not os.path.exists(path):
                continue
            with open(path) as fh:
                dialogues = json.load(fh)
            for dial in dialogues:
                did = dial.get("dialogue_id")
                ast = mwoz_acts.get(did) or mwoz_acts.get(did + ".json")
                if not ast:
                    continue
                for ti, turn in enumerate(dial.get("turns", [])):
                    if str(turn.get("speaker", "")).upper() != "USER":
                        continue
                    text = str(turn.get("utterance") or "").strip()
                    acts = list((ast.get(str(ti), {}) or {}).get("dialog_act", {}))
                    if not text or not acts:
                        continue
                    label = sorted(acts)[0]
                    coarse = "social" if any(a in MWOZ_SOCIAL for a in acts) else "request"
                    target.append({"text": text, "task": "mwoz", "label": label,
                                   "coarse": coarse, "coarse_train": True,
                                   "lang": "en", "source": "MultiWOZ_2.2"})
            rng.shuffle(target)
            target[:] = target[:cap]
        train.extend(mwoz_train); eval_rows.extend(mwoz_eval)
    rng.shuffle(train); rng.shuffle(eval_rows)
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "conversation_head_train.jsonl")
    eval_path = os.path.join(args.out_dir, "conversation_head_eval.jsonl")
    for path, rows in ((train_path, train), (eval_path, eval_rows)):
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"train": len(train), "eval": len(eval_rows),
            "intents": intents,
            "intent_languages": len({r["lang"] for r in train if r["task"] == "intent"}),
            "mrda_acts": sorted({r["label"] for r in train if r["task"] == "act"}),
            "coarse_intent": COARSE_INTENT, "coarse_act": COARSE_ACT,
            "sources": {
                "MASSIVE_1.1": {"license": "CC-BY-4.0", "url": "https://huggingface.co/datasets/AmazonScience/massive", "paper": "arXiv:2204.08582"},
                "MRDA via SILICONE": {"license": "CC-BY-SA-4.0", "url": "https://huggingface.co/datasets/eusip/silicone"},
                "MultiWOZ_2.2": {"license": "Apache-2.0", "url": "https://github.com/budzianowski/multiwoz", "paper": "arXiv:1810.00278"}},
            "no_benchmark_data": True}
    with open(os.path.join(args.out_dir, "conversation_head_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("train", "eval", "intent_languages", "mrda_acts")}, indent=2))

if __name__ == "__main__":
    main()
