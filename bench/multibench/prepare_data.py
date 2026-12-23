#!/usr/bin/env python3
"""Materialize the fixed benchmark slices used by the 9-pillar suite.

The large upstream corpora stay under /data/agent-work/tmp/multibench-data.
This script writes the smaller, sampled slices to
/data/agent-work/tmp/multibench-prepared so the REBAR runners are deterministic
and do not depend on the HuggingFace datasets server at run time.
"""
from __future__ import annotations

import json
import os
import random
import re

DATA = "/data/agent-work/tmp/multibench-data"
OUT = "/data/agent-work/tmp/multibench-prepared"


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    print("wrote %s (%d)" % (path, len(obj) if hasattr(obj, "__len__") else 1))


def prep_squad():
    data = json.load(open("/data/squad2_dev.json"))
    paragraphs = []
    for article in data["data"]:
        for p in article["paragraphs"]:
            paragraphs.append({
                "title": article.get("title", ""),
                "context": p["context"],
                "qas": p.get("qas", []),
            })
    random.Random(42).shuffle(paragraphs)
    picked = []
    n_q = 0
    for p in paragraphs:
        if not p["qas"]:
            continue
        p2 = dict(p)
        p2["qas"] = p["qas"][: max(0, 1000 - n_q)]
        picked.append(p2)
        n_q += len(p2["qas"])
        if n_q >= 1000:
            break
    save("squad2_1k.json", {"dataset": "rajpurkar/squad_v2", "split": "validation",
                            "seed": 42, "paragraphs": picked})


def prep_faitheval():
    from datasets import load_dataset
    for cfg, name in [
        ("Salesforce/FaithEval-inconsistent-v1.0", "faitheval_inconsistent_500.json"),
        ("Salesforce/FaithEval-unanswerable-v1.0", "faitheval_unanswerable_500.json"),
    ]:
        ds = load_dataset(cfg, split="test")
        rows = []
        for i, x in enumerate(ds):
            if i >= 500:
                break
            rows.append({
                "id": str(x.get("qid")),
                "question": x["question"],
                "context": x["context"],
                "answers": x.get("answers"),
                "subset": x.get("subset"),
                "kind": cfg.rsplit("-", 2)[-2],
            })
        save(name, {"dataset": cfg, "split": "test", "rows": rows})


_FEVER_LABEL_MAP = {"SUPPORTS": "entailment",
                    "REFUTES": "contradiction",
                    "NOT ENOUGH INFO": "neutral"}


def canonical_fever_row(x):
    """Map one `pietrolesci/nli_fever` row to the benchmark NLI contract.

    That dataset stores the FEVER *claim* in `premise` and the Wikipedia
    *evidence* in `hypothesis`. Every other slice here follows
    premise=evidence, hypothesis=claim, so swap them: feeding the claim as
    evidence reverses the pair and destroys the verifier's signal.
    """
    gold = str(x.get("fever_gold_label"))
    if gold not in _FEVER_LABEL_MAP:
        gold = ["entailment", "neutral", "contradiction"][int(x["label"])]
    return {
        "id": str(x.get("cid")),
        "premise": x["hypothesis"],
        "hypothesis": x["premise"],
        "label": _FEVER_LABEL_MAP.get(gold, gold),
    }


def prep_fever():
    from datasets import load_dataset
    ds = load_dataset("pietrolesci/nli_fever", split="dev")
    rows = []
    for i, x in enumerate(ds):
        if i >= 1000:
            break
        rows.append(canonical_fever_row(x))
    save("fever_1k.json", {"dataset": "pietrolesci/nli_fever", "split": "dev",
                           "source": "fever/fever", "rows": rows})


def prep_halu():
    from datasets import load_dataset
    for cfg, name in [("qa", "halueval_qa_500.json"),
                      ("summarization", "halueval_sum_500.json")]:
        ds = load_dataset("pminervini/HaluEval", cfg, split="data")
        rows = []
        for i, x in enumerate(ds):
            if i >= 500:
                break
            if cfg == "qa":
                rows.append({
                    "id": str(i),
                    "evidence": x["knowledge"],
                    "question": x["question"],
                    "correct": x["right_answer"],
                    "hallucinated": x["hallucinated_answer"],
                })
            else:
                rows.append({
                    "id": str(i),
                    "evidence": x["document"],
                    "correct": x["right_summary"],
                    "hallucinated": x["hallucinated_summary"],
                })
        save(name, {"dataset": "pminervini/HaluEval", "config": cfg, "rows": rows})


def prep_anli():
    rows = []
    with open(os.path.join(DATA, "anli_v1.0/R3/test.jsonl"), encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 1000:
                break
            x = json.loads(line)
            label = {"e": "entailment", "n": "neutral", "c": "contradiction"}[x["label"]]
            rows.append({"id": x["uid"], "premise": x["context"],
                         "hypothesis": x["hypothesis"], "label": label})
    save("anli_r3_1k.json", {"dataset": "facebook/anli", "split": "R3 test",
                             "rows": rows})


def prep_anli_dev(n_per_round=500):
    """ANLI R1/R2 dev rows: calibration only, never a reported eval slice.

    R3 test is the reported ANLI slice, so R1/R2 dev is the separate split the
    NLI prior/abstain guard is fitted on.
    """
    rows = []
    for rnd in ("R1", "R2"):
        path = os.path.join(DATA, "anli_v1.0", rnd, "dev.jsonl")
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= n_per_round:
                    break
                x = json.loads(line)
                label = {"e": "entailment", "n": "neutral", "c": "contradiction"}[x["label"]]
                rows.append({"id": x["uid"], "round": rnd, "premise": x["context"],
                             "hypothesis": x["hypothesis"], "label": label})
    save("anli_dev_1k.json", {"dataset": "facebook/anli",
                              "split": "R1+R2 dev (calibration only)", "rows": rows})


def _drop_golds(answer):
    golds = []
    num = str(answer.get("number") or "").strip()
    if num:
        golds.append(num)
    for s in answer.get("spans") or []:
        if str(s).strip():
            golds.append(str(s).strip())
    date = answer.get("date") or {}
    d = "-".join(str(date.get(k) or "").strip() for k in ("day", "month", "year"))
    if any(part for part in d.split("-")):
        golds.append(d.strip("-"))
    return golds


def prep_drop():
    data = json.load(open(os.path.join(DATA, "drop_dataset/drop_dataset_dev.json")))
    rows = []
    for passage_id, item in data.items():
        for qa in item.get("qa_pairs") or []:
            golds = _drop_golds(qa.get("answer") or {})
            if not golds:
                continue
            q = qa.get("question") or ""
            numeric = bool(str((qa.get("answer") or {}).get("number") or "").strip())
            counting = bool(re.match(r"^(how many|how much|number of|count)\b", q.strip().lower()))
            if not (numeric or counting):
                continue
            rows.append({
                "id": qa.get("query_id") or "%s-%d" % (passage_id, len(rows)),
                "context": item["passage"],
                "question": q,
                "golds": golds,
                "kind": "number" if numeric else "count",
            })
            if len(rows) >= 200:
                break
        if len(rows) >= 200:
            break
    save("drop_200.json", {"dataset": "drop", "split": "dev numeric/counting",
                           "rows": rows})


def prep_tatqa():
    data = json.load(open(os.path.join(DATA, "tatqa_dataset_dev.json")))
    rows = []
    for item in data:
        table = item.get("table") or {}
        cells = table.get("table") or []
        table_text = "\n".join(" | ".join("" if c is None else str(c) for c in row)
                               for row in cells)
        paras = sorted(item.get("paragraphs") or [], key=lambda p: p.get("order", 0))
        para_text = "\n\n".join(p.get("text") or "" for p in paras)
        context = "TABLE:\n%s\n\nTEXT:\n%s" % (table_text, para_text)
        for q in item.get("questions") or []:
            if q.get("answer_type") != "span":
                continue
            golds = [str(a) for a in (q.get("answer") or []) if str(a).strip()]
            if not golds:
                continue
            rows.append({
                "id": q.get("uid"),
                "context": context,
                "question": q["question"],
                "golds": golds,
                "answer_from": q.get("answer_from"),
            })
            if len(rows) >= 200:
                break
        if len(rows) >= 200:
            break
    save("tatqa_200.json", {"dataset": "TAT-QA", "split": "dev span/numeric",
                            "rows": rows})


def prep_hotpot():
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rows = []
    for i, x in enumerate(ds):
        if i >= 200:
            break
        ctx = []
        titles = x["context"]["title"]
        sents = x["context"]["sentences"]
        for title, ss in zip(titles, sents):
            ctx.append("## %s\n%s" % (title, " ".join(ss)))
        rows.append({
            "id": x["id"],
            "context": "\n\n".join(ctx),
            "question": x["question"],
            "golds": list(x["answer"] if isinstance(x["answer"], list) else [x["answer"]]),
            "type": x.get("type"),
        })
    save("hotpot_200.json", {"dataset": "hotpotqa/hotpot_qa", "config": "distractor",
                             "split": "validation", "rows": rows})


def prep_swebench():
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    local = {
        "astropy/astropy": "/data/rbg-swebench/astropy__astropy",
        "django/django": "/data/rbg-swebench/django__django",
    }
    rows = []
    for x in ds:
        if x["repo"] not in local:
            continue
        rows.append({
            "instance_id": x["instance_id"],
            "repo": x["repo"],
            "local_repo": local[x["repo"]],
            "base_commit": x["base_commit"],
            "problem_statement": x["problem_statement"],
            "patch": x["patch"],
        })
    save("swebench_local_%d.json" % len(rows),
         {"dataset": "princeton-nlp/SWE-bench_Lite", "split": "test",
          "repos": sorted(local), "rows": rows})


if __name__ == "__main__":
    prep_squad()
    prep_faitheval()
    prep_fever()
    prep_halu()
    prep_anli()
    prep_drop()
    prep_tatqa()
    prep_hotpot()
    prep_swebench()
