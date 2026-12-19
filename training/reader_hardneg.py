"""Hard-negative retrieval pool for the reader reranker (reader-data phase 1).

A reranker trained against random foreign documents learns that the answer is
about the question at all, which BM25 already knows. The negatives that move
MRR are the ones the retriever actually returns: same domain, overlapping
vocabulary, wrong section. This module builds that pool from the archive
itself, so no LongMemEval session is ever a negative.

Two rules keep the pool honest:

* A negative that contains the answer is not a negative. It is filtered by
  normalised substring, because a reranker punished for finding the right
  words in a second document learns the wrong thing.
* The gold rank is recorded before any reranking. That is the retrieval
  R@k baseline the reranker has to beat, and it is measured on the same
  candidate list the reranker sees.

Everything here contains owner text and is written only outside a git
worktree, through `reader_archive.assert_local`.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_archive as A  # noqa: E402
import reader_splits as S  # noqa: E402

POOL_K = 20
KEEP = 8
SAME_DOC = 2


def qid(pair):
    """A stable short id from the question hash; never the question itself."""
    return (pair.get("question_sha256") or "")[:16]


def answer_in(text, answer):
    """Whether a candidate passage already contains the answer."""
    return S.normalise(answer) in S.normalise(text)


def _negative(hit, source, rank=None):
    return {
        "doc_id": hit.get("doc_id"),
        "section": hit.get("section", ""),
        "start": hit.get("start"),
        "end": hit.get("end"),
        "text": hit.get("text", ""),
        "score": hit.get("score"),
        "source": source,
        "rank": rank,
    }


def hard_negatives_for(pair, organ, pool_k=POOL_K, keep=KEEP, same_doc=SAME_DOC,
                       section_cache=None):
    """One pool row for one pair: the retrieval list, the negatives and rank.

    `keep` bounds the retrieval negatives and `same_doc` the within-document
    ones. The positive is never a negative, and neither is any passage that
    contains the answer.
    """
    hits = organ.search_hits(pair["question"], k=pool_k)
    gold_rank = None
    negatives = []
    seen = set()
    for rank, hit in enumerate(hits, 1):
        if hit.get("doc_id") == pair["doc_id"]:
            gold_rank = gold_rank or rank
            continue
        if answer_in(hit.get("text", ""), pair["answer"]):
            continue
        key = (hit.get("doc_id"), hit.get("start"), hit.get("end"))
        if key in seen:
            continue
        seen.add(key)
        negatives.append(_negative(hit, "retrieval", rank))
        if len(negatives) >= keep:
            break
    if same_doc and section_cache is not None:
        refs = section_cache.get(pair["doc_id"])
        if refs is None:
            refs = [r for r in organ.sections() if r["doc_id"] == pair["doc_id"]]
            section_cache[pair["doc_id"]] = refs
        added = 0
        for ref in refs:
            if added >= same_doc:
                break
            text = organ.fetch_bytes(ref["doc_id"], ref["version"],
                                     ref["start"], ref["end"]).decode(
                                         "utf-8", "ignore")
            if not text or S.normalise(text) == S.normalise(pair.get("positive", "")):
                continue
            if answer_in(text, pair["answer"]):
                continue
            key = (ref["doc_id"], ref["start"], ref["end"])
            if key in seen:
                continue
            seen.add(key)
            negatives.append(_negative(
                {"doc_id": ref["doc_id"], "section": ref.get("section", ""),
                 "start": ref["start"], "end": ref["end"], "text": text},
                "same_doc"))
            added += 1
    return {"qid": qid(pair), "doc_id": pair["doc_id"],
            "question": pair["question"], "answer": pair["answer"],
            "positive": pair.get("positive", ""),
            "gold_rank": gold_rank, "negatives": negatives}


def build_pool(pairs, organ, pool_k=POOL_K, keep=KEEP, same_doc=SAME_DOC):
    """Pool rows plus counts; a pair with no negative is counted, not dropped."""
    rows = []
    stats = {"pairs": 0, "with_negative": 0, "negatives": 0,
             "gold_in_topk": 0, "gold_missing": 0,
             "by_source": {}}
    section_cache = {}
    for pair in pairs:
        row = hard_negatives_for(pair, organ, pool_k=pool_k, keep=keep,
                                 same_doc=same_doc, section_cache=section_cache)
        rows.append(row)
        stats["pairs"] += 1
        stats["negatives"] += len(row["negatives"])
        if row["negatives"]:
            stats["with_negative"] += 1
        if row["gold_rank"]:
            stats["gold_in_topk"] += 1
        else:
            stats["gold_missing"] += 1
        for negative in row["negatives"]:
            stats["by_source"][negative["source"]] = \
                stats["by_source"].get(negative["source"], 0) + 1
    stats["gold_recall_at_k"] = (stats["gold_in_topk"] / stats["pairs"]
                                 if stats["pairs"] else 0.0)
    stats["mean_negatives"] = (stats["negatives"] / stats["pairs"]
                               if stats["pairs"] else 0.0)
    return rows, stats


def write_pool(path, rows):
    A.assert_local(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_pool(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default=os.path.join(A.local_root(), "mined",
                                                    "pairs.jsonl"))
    ap.add_argument("--out", default=os.path.join(A.local_root(), "hardneg",
                                                 "pool.jsonl"))
    ap.add_argument("--pool-k", type=int, default=POOL_K)
    ap.add_argument("--keep", type=int, default=KEEP)
    ap.add_argument("--same-doc", type=int, default=SAME_DOC)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args(argv)

    root = os.path.dirname(HERE)
    if root not in sys.path:
        sys.path.insert(0, root)
    from organ.consumer.rust_organ import RustOrgan
    organ = RustOrgan.from_env()
    if organ is None:
        print("no rebar-organ binary; set REBAR_ORGAN_RS_BIN", file=sys.stderr)
        return 3
    pairs = A.load_pairs(args.pairs)
    if args.limit:
        pairs = pairs[:args.limit]
    try:
        rows, stats = build_pool(pairs, organ, pool_k=args.pool_k,
                                 keep=args.keep, same_doc=args.same_doc)
    finally:
        organ.close()
    write_pool(args.out, rows)
    stats["out"] = args.out
    if args.stats_out:
        with open(args.stats_out, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2, sort_keys=True)
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
