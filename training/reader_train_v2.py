"""Train, ablate and export the version-2 reader reranker.

The data is synthetic memory QA (`reader_synth`) plus general text rows; the
splits are hashed by document and by question template (`reader_splits`) and
every row is audited against LongMemEval before it can be used. Nothing here
trains on LongMemEval.

The model is the hashed cross-encoder of `reader_student` with the six
structured features of `reader_features` appended. The objective is ListNet
plus a pairwise logistic term on (positive, hard negative) pairs.

Run: ~/.venvs/rebar-gpu/bin/python training/reader_train_v2.py --out-dir DIR
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_features as RF  # noqa: E402
import reader_splits as S  # noqa: E402
import reader_student as ST  # noqa: E402
import reader_synth as SY  # noqa: E402

LME_DEFAULT = os.environ.get(
    "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json")


# -- data ------------------------------------------------------------------

def prepare(count=SY.DEFAULT_CASES, seed=SY.SEED, lme_path=LME_DEFAULT):
    """(manifest, groups by split, dropped).

    A generated case that collides with LongMemEval (a short generic answer
    such as "2" can hash-match one) is dropped before the manifest is built,
    and the count is reported. The audit is never waived: the manifest still
    refuses anything contaminated that reaches it.
    """
    leak = S.LeakIndex.from_lme(lme_path)
    cases, dropped = [], 0
    for case in SY.generate(count, seed):
        if leak.check(case["question"], case["answer"]):
            dropped += 1
            continue
        cases.append(case)
    manifest = S.build_manifest(
        [{"doc_id": case["doc_id"], "question": case["question"],
          "answer": case["answer"]} for case in cases], lme_path)
    rows = SY.groups(cases)
    by_split = {name: [] for name in S.SPLITS}
    for row in rows:
        doc = row["doc_id"]
        template = S.template_key(row["question"])
        split = S.pair_split(manifest["documents"][doc],
                             manifest["templates"][template])
        kept = dict(row)
        kept["split"] = split
        kept["doc_split"] = manifest["documents"][doc]
        kept["template_split"] = manifest["templates"][template]
        by_split[split].append(kept)
    return manifest, by_split, dropped


def feature_rows(group, features):
    """The feature bucket lists for a group's docs, in `features` order."""
    slots = [RF.FEATURE_NAMES.index(name) for name in features]
    out = []
    for doc, doc_date, speaker in zip(group["docs"], group["doc_dates"],
                                     group["speakers"]):
        buckets = RF.feature_buckets(group["question"], doc,
                                     group.get("question_date"), doc_date,
                                     speaker)
        out.append([buckets[slot] for slot in slots])
    return out


def with_features(groups, features):
    out = []
    for group in groups:
        kept = dict(group)
        kept["feature_buckets"] = feature_rows(group, features)
        out.append(kept)
    return out


# -- scoring ---------------------------------------------------------------

def score_groups(model, groups, device="cpu"):
    """Per-group score lists, batching each group's candidates."""
    import torch
    model.eval()
    out = []
    with torch.inference_mode():
        for group in groups:
            enc_q = ST.encode(group["question"], ST.Q_BUCKETS)
            flat = []
            for text, feature in zip(group["docs"], group.get("feature_buckets")
                                     or [None] * len(group["docs"])):
                enc_d = ST.encode(text, ST.D_BUCKETS)
                item = {"question_buckets": enc_q["buckets"],
                        "question_hashes": enc_q["hashes"],
                        "doc_buckets": enc_d["buckets"],
                        "doc_hashes": enc_d["hashes"]}
                if feature is not None:
                    item["feature_buckets"] = feature
                flat.append(item)
            tensors = ST.collate(flat, device=device)
            out.append(model(**tensors).float().cpu().tolist())
    return out


def rank_of_positive(scores):
    if not scores:
        return 0
    positive = scores[0]
    return 1 + sum(1 for score in scores[1:] if score > positive)


def ranking_metrics(groups, scores, ks=(1, 3, 5)):
    ranks = [rank_of_positive(row) for row in scores if row]
    if not ranks:
        return {"n": 0}
    out = {"n": len(ranks),
           "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
           "recall": {"@%d" % k: sum(1 for rank in ranks if rank <= k) / len(ranks)
                      for k in ks},
           "mean_rank": sum(ranks) / len(ranks)}
    # Which hard-negative kind beat the positive: the ablation that follows
    # reads this to know what a feature was supposed to separate.
    beaten = {}
    for group, row in zip(groups, scores):
        if not row:
            continue
        positive = row[0]
        for kind, score in zip(group["kinds"][1:], row[1:]):
            if score > positive:
                beaten[kind] = beaten.get(kind, 0) + 1
    out["positive_beaten_by"] = dict(sorted(beaten.items()))
    return out


def heuristic_scores(groups):
    out = []
    for group in groups:
        row = []
        for doc, doc_date, speaker in zip(group["docs"], group["doc_dates"],
                                         group["speakers"]):
            row.append(RF.heuristic_score(group["question"], doc,
                                          group.get("question_date"), doc_date,
                                          speaker))
        out.append(row)
    return out


def without_features(model, names):
    """A copy of the model whose weights for `names` are zero.

    The feature list stays intact: removing a name from the list would shift
    every later feature's weights by one slice, which ablates the layout
    instead of the feature. Zeroing the slice is exactly "this feature
    contributes nothing".
    """
    import copy
    import torch
    clone = copy.deepcopy(model)
    with torch.no_grad():
        for name in names:
            if name not in clone.features:
                continue
            index = clone.features.index(name)
            offset = sum(clone.feature_buckets[:index])
            width = clone.feature_buckets[index]
            clone.f_w.weight[offset:offset + width] = 0.0
    return clone


# -- main ------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="/data/agent-work/tmp/reader-v2")
    ap.add_argument("--count", type=int, default=SY.DEFAULT_CASES)
    ap.add_argument("--seed", default=SY.SEED)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--loss", default="both",
                    choices=("distill", "listnet", "pairwise", "both"))
    ap.add_argument("--features", default=",".join(RF.FEATURE_NAMES),
                    help="comma-separated feature subset, or 'none'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--lme", default=LME_DEFAULT)
    args = ap.parse_args(argv)

    if not ST.torch_available():
        print(json.dumps({"error": "torch is not available in this python"}))
        return 2
    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    features = [] if args.features == "none" else [
        name for name in args.features.split(",") if name]
    unknown = [name for name in features if name not in RF.FEATURE_NAMES]
    if unknown:
        print(json.dumps({"error": "unknown features: %s" % unknown}))
        return 2

    manifest, by_split, dropped = prepare(args.count, args.seed, args.lme)
    train = with_features(by_split["train"], features)
    val = with_features(by_split["val"], features)
    test = with_features(by_split["test"], features)
    if not train or not test:
        print(json.dumps({"error": "empty split", "counts": {
            name: len(rows) for name, rows in by_split.items()}}))
        return 2

    model = ST.build_model(features=features)
    eval_fn = None
    if val and not args.no_early_stop:
        def eval_fn(candidate):
            scores = score_groups(candidate, val, device=device)
            return ranking_metrics(val, scores).get("mrr", 0.0)
    model, losses = ST.train_student(
        train, epochs=args.epochs, lr=args.lr, device=device, loss=args.loss,
        eval_fn=eval_fn, model=model, log=lambda line: print(line, flush=True))

    test_scores = score_groups(model, test, device=device)
    report = {
        "manifest_digest": manifest["digest"],
        "manifest_counts": manifest["counts"],
        "lme_audit": manifest["lme"],
        "lme_dropped_cases": dropped,
        "features": features,
        "loss": args.loss,
        "epochs": args.epochs,
        "losses": losses,
        "splits": {name: len(rows) for name, rows in by_split.items()},
        "test": ranking_metrics(test, test_scores),
        "val": ranking_metrics(val, score_groups(model, val, device=device)),
        "train": ranking_metrics(train, score_groups(model, train, device=device)),
        "ablation_heuristic": ranking_metrics(test, heuristic_scores(test)),
    }

    # Serving ablations: the trained weights with one feature's slice zeroed.
    # This isolates a feature's contribution without retraining six models.
    ablations = {}
    for name in features:
        ablations["without_%s" % name] = ranking_metrics(
            test, score_groups(without_features(model, [name]), test,
                               device=device))
    ablations["hashed_only"] = ranking_metrics(
        test, score_groups(without_features(model, features), test,
                           device=device))
    report["ablations"] = ablations

    os.makedirs(args.out_dir, exist_ok=True)
    artifact = os.path.join(args.out_dir, "reader-v2.bin")
    weights = ST.weights_to_numpy(model)
    spec = ST.v2_spec(features) if features else None
    ST.export_model(artifact, weights, spec)
    header, _ = ST.read_export(artifact)
    report["artifact"] = {"path": artifact, "params": header["params"],
                          "feature_spec": header["feature_spec"],
                          "bytes": os.path.getsize(artifact)}
    # The reference score the Rust side must reproduce, kept with the model.
    sample = test[0]
    report["parity_sample"] = {
        "question": sample["question"], "doc": sample["docs"][0],
        "question_date": sample.get("question_date"),
        "doc_date": sample["doc_dates"][0], "speaker": sample["speakers"][0],
        "score": ST.score_numpy(
            header, ST.read_export(artifact)[1], sample["question"],
            sample["docs"][0], sample.get("question_date"),
            sample["doc_dates"][0], sample["speakers"][0]),
    }
    with open(os.path.join(args.out_dir, "report.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"test": report["test"],
                      "ablations": {k: v.get("mrr") for k, v in ablations.items()},
                      "artifact": report["artifact"]}, indent=2,
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
