#!/usr/bin/env python3
"""Build (question, short answer, cited evidence -> verbose grounded answer).

Open MuSiQue only.  For each hop sub-question and its gold answer:
- evidence [S1] = the supporting sentence that contains the answer (or the
  first sentence of the supporting paragraph)
- evidence [S2] = one distractor sentence from a non-supporting paragraph
- target = a verbose, grounded answer template that restates the short
  answer, quotes the evidence sentence and cites [S1]

Chains in the query-rewriter validation file are held out for validation.
No BFCL text is read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from build_query_rewriter_data import hop_query  # noqa: E402
from organ.web_answer_generator import STYLE_LABELS, select_style  # noqa: E402


def sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    out = [p.strip() for p in parts if len(p.strip()) >= 12]
    return out


def clean(sentence: str) -> str:
    s = re.sub(r"\s+", " ", str(sentence or "")).strip()
    s = s.rstrip(" .")
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def quote(sentence: str) -> str:
    return clean(sentence).replace('"', "'")


def support_sentence(paragraph: str, answer: str) -> str:
    sents = sentences(paragraph)
    if not sents:
        return ""
    if answer:
        pat = re.compile(r"(?i)(?<![A-Za-z0-9])"
                         + re.escape(answer.strip())
                         + r"(?![A-Za-z0-9])")
        for s in sents:
            if pat.search(s):
                return s
        for s in sents:
            if answer.strip().lower() in s.lower():
                return s
    return sents[0]


# Eight balanced structures with varied openers, ordering (answer-first vs
# quote-first), and length.  Every template keeps the short answer
# recoverable by project_short(): either before the first [S<n>] or after
# "the answer is".  The style label is in STYLE_LABELS order; the source
# carries it as a control prefix so T5 does not collapse to one template.
TEMPLATES = {
    "answer-first": 'The answer is {A} [S1]. The source states: "{S}" [S1].',
    "based-evidence": 'Based on the evidence, {A} [S1]. According to the source, "{S}" [S1].',
    "bare-answer": '{A} [S1]. The source confirms this: "{S}" [S1].',
    "evidence-quote": 'The evidence shows that "{S}" [S1]. Therefore, the answer is {A} [S1].',
    "according-quote": 'According to the source, "{S}" [S1]. This means the answer is {A} [S1].',
    "answer-long": 'The answer is {A} [S1]. The evidence reports: "{S}" [S1]. '
                   'This is supported by the source [S1].',
    "bare-short": '{A} [S1]. The evidence says: "{S}" [S1].',
    "source-quote": 'The source states: "{S}" [S1]. The answer is {A} [S1].',
}
assert tuple(TEMPLATES) == STYLE_LABELS


def target(answer: str, support: str, style: str) -> str:
    tmpl = TEMPLATES.get(style) or TEMPLATES[STYLE_LABELS[0]]
    return tmpl.format(A=str(answer).strip(), S=quote(support))


def evidence_text(support: str, distractor: str, rng: random.Random) -> str:
    parts = ["[S1] " + clean(support) + "."]
    if distractor and rng.random() < 0.75:
        parts.append("[S2] " + clean(distractor) + ".")
    return " ".join(parts)


def build(chains, out_path: str, max_rows: int, rng: random.Random,
          val_ids=(), only_ids=None):
    rows_written = 0
    with open(out_path, "w") as f:
        for c in chains:
            cid = str(c.get("id"))
            if only_ids is not None:
                if cid not in only_ids:
                    continue
            elif cid in val_ids:
                continue
            dec = c.get("question_decomposition") or []
            paras = c.get("paragraphs") or []
            para_texts = [str(p.get("paragraph_text") or "") for p in paras]
            if not dec or not para_texts:
                continue
            answers = [str(x.get("answer") or "").strip() for x in dec]
            for i, d in enumerate(dec):
                answer = answers[i]
                resolved = answers[:i] if all(answers) else []
                question = (hop_query(d, i, resolved)
                            or str(d.get("question") or "")).strip()
                if not answer or not question:
                    continue
                try:
                    pos = int(d.get("paragraph_support_idx"))
                except (TypeError, ValueError):
                    pos = next((k for k, p in enumerate(paras)
                                if p.get("is_supporting")), 0)
                if not (0 <= pos < len(paras)):
                    continue
                support = support_sentence(para_texts[pos], answer)
                if not support:
                    continue
                distractors = [s for k, t in enumerate(para_texts)
                               if k != pos for s in sentences(t)
                               if answer.lower() not in s.lower()]
                distractor = (rng.choice(distractors)
                              if distractors and rng.random() < 0.8 else "")
                ev = evidence_text(support, distractor, rng)
                style = select_style(question, answer)
                src = "style: %s || question: %s || answer: %s || evidence: %s" % (
                    style, question, answer, ev)
                f.write(json.dumps({
                    "chain_id": str(c.get("id")),
                    "hop": i,
                    "question": question,
                    "answer": answer,
                    "evidence": ev,
                    "source": src,
                    "target": target(answer, support, style),
                }, ensure_ascii=False) + "\n")
                rows_written += 1
                if max_rows and rows_written >= max_rows:
                    return rows_written
    return rows_written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--val-chains",
                    default="data/open_plan/rewriter_train_val.jsonl")
    ap.add_argument("--out-train",
                    default="data/open_plan/answer_gen_train.jsonl")
    ap.add_argument("--out-val",
                    default="data/open_plan/answer_gen_val.jsonl")
    ap.add_argument("--limit-train", type=int, default=30000)
    ap.add_argument("--limit-val", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    val_ids = {str(json.loads(l).get("row_id")
                   or json.loads(l).get("chain_id")).rsplit(":", 1)[0]
               for l in open(args.val_chains)}
    chains = [json.loads(l) for l in open(args.chains)]
    rng.shuffle(chains)
    tr = build(chains, args.out_train, args.limit_train, rng,
               val_ids=val_ids)
    va = build(chains, args.out_val, args.limit_val, rng,
               val_ids=val_ids, only_ids=val_ids)
    print("WROTE %s rows=%d" % (args.out_train, tr))
    print("WROTE %s rows=%d" % (args.out_val, va))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
