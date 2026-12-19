"""Train, distil and measure the reader reranker (reader-data phase 1).

The pipeline has three arms on one frozen, document-split eval:

    retrieval   the organ's own order (the hard-negative pool's gold rank)
    teacher     MiniLM-L6 cross-encoder, zero-shot and fine-tuned in-domain
    student     the <=3M hashed cross-encoder in reader_student.py

Every arm ranks the same candidate list per question, so the MRR difference
is attributable to the model and not to a different pool. The teacher is
warm-started from the public MS MARCO checkpoint; the student is distilled
from the teacher's fine-tuned per-candidate scores. That order matters: the
student never sees a label the teacher did not produce, and the teacher never
sees a question from a held-out document.

Nothing here reads LongMemEval for training. `prepare` audits the mined pairs
against it through reader_splits and refuses a contaminated row; the external
check stays a separate, read-only step.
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
import reader_student as ST  # noqa: E402

TEACHER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
K_VALUES = (1, 3, 5, 10)


# -- ranking arithmetic ----------------------------------------------------

def candidate_docs(row):
    """The positive first, then the hard negatives; the order the arms rank."""
    return [row.get("positive", "")] + [n.get("text", "") for n in row.get("negatives", [])]


def rank_of_positive(scores):
    """1-based rank of the first candidate; ties are not counted as wins."""
    if not scores:
        return 0
    positive = scores[0]
    return 1 + sum(1 for score in scores[1:] if score > positive)


def ranking_metrics(rows, score_key=None, score_fn=None):
    """MRR, R@k and per-type MRR over pool rows.

    `score_key` reads a stored score list (teacher arms); `score_fn` computes
    one (student). Exactly one of them is used, and a row whose scores are
    missing is skipped rather than defaulted to the positive.
    """
    ranks = []
    for row in rows:
        if score_fn is not None:
            scores = score_fn(row)
        else:
            scores = row.get(score_key) if score_key else None
        if not scores:
            continue
        ranks.append(rank_of_positive(scores))
    if not ranks:
        return {"n": 0}
    out = {"n": len(ranks),
           "mrr": sum(1 / rank for rank in ranks) / len(ranks),
           "recall": {k: sum(1 for rank in ranks if rank <= k) / len(ranks)
                      for k in K_VALUES}}
    return out


def retrieval_metrics(rows):
    """The organ's order as an arm: gold rank was recorded before reranking."""
    ranks = [r["gold_rank"] for r in rows if r.get("gold_rank")]
    if not ranks:
        return {"n": 0}
    return {"n": len(ranks),
            "mrr": sum(1 / rank for rank in ranks) / len(ranks),
            "recall": {k: sum(1 for rank in ranks if rank <= k) / len(ranks)
                       for k in K_VALUES}}


def per_split_metrics(examples, score_key=None, score_fn=None):
    groups = {}
    for row in examples:
        groups.setdefault(row.get("split", "train"), []).append(row)
    return {split: ranking_metrics(rows, score_key=score_key, score_fn=score_fn)
            for split, rows in sorted(groups.items())}


# -- data preparation ------------------------------------------------------

def prepare(pairs, pool, lme_path, seed=S.SEED):
    """Join pairs to their pool rows and attach document/template splits.

    Returns (manifest, examples). The manifest is the frozen split; examples
    carry the split of their pair, so a held-out template cannot slip into
    training through a train document.
    """
    by_qid = {}
    for row in pool:
        by_qid[row["qid"]] = row
    joined = []
    for pair in pairs:
        qid = (pair.get("question_sha256") or "")[:16]
        row = by_qid.get(qid)
        if row is None or not row.get("negatives"):
            continue
        merged = dict(row)
        merged["answer"] = pair.get("answer", row.get("answer", ""))
        joined.append(merged)
    manifest = S.build_manifest(
        [{"doc_id": row["doc_id"], "question": row["question"],
          "answer": row["answer"]} for row in joined], lme_path, seed=seed)
    attached = S.split_pairs(joined, manifest["documents"],
                             manifest["templates"])
    return manifest, attached


def write_jsonl(path, rows):
    A.assert_local(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# -- teacher arm -----------------------------------------------------------

def load_teacher(model_name=TEACHER_MODEL, device="cuda"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, local_files_only=True).to(device)
    return tokenizer, model


def teacher_scores(tokenizer, model, question, docs, device="cuda",
                   batch=32, max_length=256):
    """Cross-encoder logits for one question against each candidate."""
    import torch
    out = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(docs), batch):
            chunk = docs[start:start + batch]
            enc = tokenizer([question] * len(chunk), chunk, padding=True,
                            truncation=True, max_length=max_length,
                            return_tensors="pt").to(device)
            out.extend(model(**enc).logits.squeeze(-1).float().cpu().tolist())
    return out


def train_teacher(tokenizer, model, examples, epochs=2, lr=2e-5, device="cuda",
                  log=print, max_length=256):
    """Listwise fine-tune: the positive must win its own candidate list.

    One group at a time is enough at this scale (about ten short passages per
    question) and keeps the memory flat on an 8 GB card.
    """
    import torch
    import torch.nn.functional as F
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs):
        total, count = 0.0, 0
        for row in examples:
            docs = candidate_docs(row)
            enc = tokenizer([row["question"]] * len(docs), docs, padding=True,
                            truncation=True, max_length=max_length,
                            return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1)
            loss = F.cross_entropy(logits.unsqueeze(0),
                                  torch.zeros(1, dtype=torch.long,
                                              device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            count += 1
        losses.append(total / max(1, count))
        if log:
            log("teacher epoch %d loss %.4f" % (epoch, losses[-1]))
    return losses


def save_teacher(model, path):
    import torch
    A.assert_local(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


# -- student arm -----------------------------------------------------------

def student_score_fn(model, device="cuda"):
    """A row scorer for ranking_metrics, batching the candidate list."""
    import torch
    model.eval()

    def score(row):
        docs = candidate_docs(row)
        enc_q = ST.encode(row["question"], ST.Q_BUCKETS)
        flat = []
        for text in docs:
            enc_d = ST.encode(text, ST.D_BUCKETS)
            flat.append({"question_buckets": enc_q["buckets"],
                         "question_hashes": enc_q["hashes"],
                         "doc_buckets": enc_d["buckets"],
                         "doc_hashes": enc_d["hashes"]})
        tensors = ST.collate(flat, device=device)
        with torch.inference_mode():
            return model(**tensors).float().cpu().tolist()

    return score


def teacher_score_fn(tokenizer, model, device="cuda"):
    def score(row):
        return teacher_scores(tokenizer, model, row["question"],
                              candidate_docs(row), device=device)
    return score


# -- CLI -------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default=os.path.join(A.local_root(), "mined",
                                                    "pairs.jsonl"))
    ap.add_argument("--pool", default=os.path.join(A.local_root(), "hardneg",
                                                  "pool.jsonl"))
    ap.add_argument("--lme", default=os.environ.get(
        "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json"))
    ap.add_argument("--out-dir", default=os.path.join(A.local_root(), "rerank"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--student-epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", default="",
                    help="reuse a stored examples.jsonl (skips mining and the teacher)")
    ap.add_argument("--student-lr", type=float, default=1e-3)
    ap.add_argument("--student-dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--no-interaction", action="store_true")
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--early-stop", action="store_true",
                    help="select the student epoch by validation MRR")
    ap.add_argument("--skip-teacher", action="store_true")
    ap.add_argument("--skip-student", action="store_true")
    args = ap.parse_args(argv)

    if args.examples:
        examples = load_jsonl(args.examples)
        manifest = {}
        pairs, pool = [], []
    else:
        pairs = A.load_pairs(args.pairs)
        pool = A.load_pairs(args.pool)
        if args.limit:
            pool = pool[:args.limit]
            keep = {(p.get("question_sha256") or "")[:16] for p in pool}
            pairs = [p for p in pairs
                     if (p.get("question_sha256") or "")[:16] in keep]
        manifest, examples = prepare(pairs, pool, args.lme)
    os.makedirs(args.out_dir, exist_ok=True)
    A.assert_local(args.out_dir)
    if manifest:
        S.write_manifest(os.path.join(args.out_dir, "splits.json"), manifest)
    report = {"manifest_digest": manifest.get("digest", ""),
              "counts": manifest.get("counts", {}),
              "retrieval": {
                  split: retrieval_metrics([r for r in examples
                                            if r["split"] == split])
                  for split in S.SPLITS}}
    train = [r for r in examples if r["split"] == "train"]
    held = [r for r in examples if r["split"] != "train"]

    tokenizer = model = None
    if not args.skip_teacher:
        tokenizer, model = load_teacher(device=args.device)
        for row in examples:
            row["scores_zs"] = teacher_scores(
                tokenizer, model, row["question"], candidate_docs(row),
                device=args.device)
        report["teacher_zeroshot"] = {
            split: ranking_metrics([r for r in examples if r["split"] == split],
                                   score_key="scores_zs")
            for split in S.SPLITS}
        losses = train_teacher(tokenizer, model, train, epochs=args.epochs,
                               lr=args.lr, device=args.device)
        report["teacher_losses"] = losses
        for row in examples:
            row["scores_ft"] = teacher_scores(
                tokenizer, model, row["question"], candidate_docs(row),
                device=args.device)
        report["teacher_finetuned"] = {
            split: ranking_metrics([r for r in examples if r["split"] == split],
                                   score_key="scores_ft")
            for split in S.SPLITS}
        save_teacher(model, os.path.join(args.out_dir, "teacher.pt"))
    write_jsonl(os.path.join(args.out_dir, "examples.jsonl"), examples)

    if (not args.skip_student and ST.torch_available()
            and model is None and not args.no_warm_start):
        # The examples are already scored, but the warm start still needs the
        # teacher's vocabulary embeddings. Read them on CPU: no forward pass
        # runs, and the GPU is left for the student.
        tokenizer, model = load_teacher(device="cpu")
    if not args.skip_student and ST.torch_available():
        groups = []
        for row in train:
            scores = row.get("scores_ft") or row.get("scores_zs")
            if not scores:
                continue
            groups.append({"question": row["question"],
                           "docs": candidate_docs(row), "scores": scores})
        val = [r for r in examples if r["split"] == "val"]
        eval_fn = None
        if args.early_stop and val:
            def eval_fn(candidate):
                return ranking_metrics(
                    val, score_fn=student_score_fn(candidate, args.device)).get("mrr", 0.0)
        student = ST.build_model()
        if not args.no_warm_start:
            embedding = model.get_input_embeddings().weight.detach().cpu().numpy()
            tokens, vectors = [], []
            specials = set(tokenizer.all_special_tokens)
            for word, index in tokenizer.get_vocab().items():
                if word in specials:
                    continue
                plain = word[2:] if word.startswith("##") else word
                for token in ST.tokenize(plain):
                    tokens.append(token)
                    vectors.append(embedding[index])
            ST.warm_start(student, tokens, vectors)
        model_student = student
        model_student, losses = ST.train_student(
            groups, epochs=args.student_epochs, lr=args.student_lr,
            device=args.device, dropout=args.student_dropout,
            weight_decay=args.weight_decay,
            use_interaction=not args.no_interaction, eval_fn=eval_fn,
            model=model_student)
        report["student_losses"] = losses
        scorer = student_score_fn(model_student, args.device)
        report["student"] = {
            split: ranking_metrics([r for r in examples if r["split"] == split],
                                   score_fn=scorer)
            for split in S.SPLITS}
        path = ST.export_model(os.path.join(args.out_dir, "reader-hash-ce.bin"),
                               ST.weights_to_numpy(model_student))
        report["student_export"] = {"path": path,
                                    "params": ST.params(),
                                    "bytes": os.path.getsize(path)}

    report["examples"] = {"train": len(train), "held_out": len(held)}
    with open(os.path.join(args.out_dir, "report.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
