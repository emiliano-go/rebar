"""Leakage-safe splits for the learned memory reader (reader-data phase 0).

The eval has to be frozen in a way that cannot move under it. Three rules are
enforced here rather than trusted to a caller:

1. Splits are assigned to whole documents and whole question templates, never
   to individual segments. Neighbouring chunks of one document share entities
   and wording, so a segment-level cut puts the same source on both sides and
   flatters the held-out number without teaching anything.
2. Every training pair is hashed against the LongMemEval oracle before it can
   be used. LongMemEval is the external check; generating training data from
   it, or tuning on questions it contains, makes the check meaningless.
3. The assignment is written as a manifest with a digest. The eval harness
   refuses a manifest whose digest no longer matches, so a number cannot
   silently change because a file was edited.

Nothing here stores document text: the manifest carries doc ids, template
keys and split labels, and the leak index carries hashes only.
"""

import argparse
import hashlib
import json
import os
import re
import sys

SPLITS = ("train", "val", "test")
#: Higher wins when a pair's document and template disagree: a held-out
#: template must stay held out even when its document was assigned to train.
_RANK = {name: i for i, name in enumerate(SPLITS)}
DEFAULT_POLICY = {"doc": [70, 15, 15], "template": [70, 15, 15]}
SEED = "reader-20261218"
#: Token n-gram width for the near-duplicate checks. Five is long enough that
#: an accidental collision is rare and short enough to catch a reworded copy.
SHINGLE = 5
MANIFEST_VERSION = 1

_TOKEN = re.compile(r"[a-z0-9]+")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|`[^`]*`")


def normalise(text):
    """Case/whitespace-insensitive comparison form, punctuation kept out."""
    return " ".join(str(text or "").lower().split())


def tokens(text):
    return _TOKEN.findall(normalise(text))


def shingles(words, n=SHINGLE):
    """The n-gram hashes of a token list; empty when it is shorter than n."""
    if len(words) < n:
        return set()
    return {hashlib.sha256(" ".join(words[i:i + n]).encode()).hexdigest()
            for i in range(len(words) - n + 1)}


def stable_bucket(key, seed=SEED):
    """0..99 from sha256(seed NUL key). Stable across processes and machines."""
    digest = hashlib.sha256(("%s\0%s" % (seed, key)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def bucket_split(bucket, policy):
    """The split a 0..99 bucket falls in for a [train, val, test] policy."""
    total = sum(policy)
    if total != 100 or min(policy) < 0:
        raise ValueError("a split policy must be three non-negative shares of 100")
    if bucket < policy[0]:
        return "train"
    if bucket < policy[0] + policy[1]:
        return "val"
    return "test"


def template_key(question):
    """A question skeleton, used to hold whole templates out.

    Every content word becomes ``<w>``, a number becomes ``<n>`` and a quoted
    value becomes ``<v>``, while function words are kept in order. "What is
    7zip?" and "What is adminer?" therefore share ``what is <w>`` while "what
    is the install command?" is a different shape. The point is to keep a
    *shape* out of training, not to cluster questions semantically; the
    over-grouping is deliberate, because a held-out shape costs a few rows and
    a leaked one costs the eval.
    """
    text = _QUOTED.sub(" <v> ", normalise(question))
    words = _TOKEN.findall(text)
    shaped = []
    for word in words:
        if word in _STOP:
            shaped.append(word)
        elif word.isdigit():
            shaped.append("<n>")
        else:
            shaped.append("<w>")
    return " ".join(shaped[:10])


_STOP = frozenset("""a an the is are was were what which who whom how why when
where of in on at to for from by with and or not do does did i my me you your
it its this that these those there""".split())


def assign(items, policy, seed=SEED):
    """One split per item, keyed by its stable bucket.

    `items` is an iterable of string ids. The result maps every id to exactly
    one split; the function never leaves an item unassigned.
    """
    return {item: bucket_split(stable_bucket(item, seed), policy)
            for item in items}


def pair_split(doc_split, template_split):
    """The effective split of a pair: the more held-out of its two groups."""
    return doc_split if _RANK[doc_split] >= _RANK[template_split] else template_split


def split_pairs(rows, doc_splits, template_splits):
    """Attach an effective split to each mined row.

    A row is a dict with `doc_id` and `question`. Rows whose document or
    template was never assigned are refused rather than defaulted: a silent
    default is how an eval row ends up in training.
    """
    out = []
    for row in rows:
        doc = row.get("doc_id")
        if doc not in doc_splits:
            raise KeyError("unassigned document: %r" % (doc,))
        key = template_key(row.get("question", ""))
        if key not in template_splits:
            raise KeyError("unassigned template: %r" % (key,))
        kept = dict(row)
        kept["template"] = key
        kept["doc_split"] = doc_splits[doc]
        kept["template_split"] = template_splits[key]
        kept["split"] = pair_split(doc_splits[doc], template_splits[key])
        out.append(kept)
    return out


class LeakIndex:
    """Hashes of the LongMemEval oracle, for refusing contaminated pairs.

    The index holds no LME text: exact hashes plus n-gram hashes. `check`
    answers with the reasons a pair is contaminated, so a rejection can say
    *why* instead of being an unexplained drop.
    """

    def __init__(self, question_exact, answer_exact, question_near, answer_near,
                 source_sha256="", cases=0):
        self.question_exact = frozenset(question_exact)
        self.answer_exact = frozenset(answer_exact)
        self.question_near = frozenset(question_near)
        self.answer_near = frozenset(answer_near)
        self.source_sha256 = source_sha256
        self.cases = cases

    @classmethod
    def from_lme(cls, path):
        with open(path, "rb") as handle:
            raw = handle.read()
        cases = json.loads(raw)
        q_exact, a_exact, q_near, a_near = set(), set(), set(), set()
        for case in cases:
            question = normalise(case.get("question", ""))
            answer = normalise(case.get("answer", ""))
            q_exact.add(hashlib.sha256(question.encode()).hexdigest())
            a_exact.add(hashlib.sha256(answer.encode()).hexdigest())
            q_near |= shingles(tokens(question))
            a_near |= shingles(tokens(answer))
        return cls(q_exact, a_exact, q_near, a_near,
                   hashlib.sha256(raw).hexdigest(), len(cases))

    def check(self, question, answer):
        """Reasons this pair must not be trained on; empty means clean."""
        q = normalise(question)
        a = normalise(answer)
        reasons = []
        if hashlib.sha256(q.encode()).hexdigest() in self.question_exact:
            reasons.append("question_exact")
        if hashlib.sha256(a.encode()).hexdigest() in self.answer_exact:
            reasons.append("answer_exact")
        if shingles(tokens(q)) & self.question_near:
            reasons.append("question_near")
        if shingles(tokens(a)) & self.answer_near:
            reasons.append("answer_near")
        return reasons

    def to_json(self):
        """Counts and the source digest only; the sets stay in memory."""
        return {
            "source_sha256": self.source_sha256,
            "cases": self.cases,
            "question_exact": len(self.question_exact),
            "answer_exact": len(self.answer_exact),
            "question_near": len(self.question_near),
            "answer_near": len(self.answer_near),
        }


def refuse_lme_rows(rows):
    """Refuse rows that name LongMemEval as their source.

    The leak hash catches copied content; this catches a miner that was
    pointed at the eval file and labelled its rows honestly.
    """
    bad = [row for row in rows
           if "longmemeval" in str(row.get("source", "")).lower()
           or "lme" == str(row.get("source", "")).lower()]
    if bad:
        raise ValueError("%d rows come from LongMemEval; it is eval-only"
                         % len(bad))


def build_manifest(rows, lme_path, policy=None, seed=SEED):
    """Assign document and template splits and audit every row for leakage."""
    policy = policy or DEFAULT_POLICY
    refuse_lme_rows(rows)
    leak = LeakIndex.from_lme(lme_path)
    doc_ids = sorted({row["doc_id"] for row in rows})
    templates = sorted({template_key(row.get("question", "")) for row in rows})
    doc_splits = assign(doc_ids, policy["doc"], seed)
    template_splits = assign(templates, policy["template"], seed)
    leaked = []
    for row in rows:
        reasons = leak.check(row.get("question", ""), row.get("answer", ""))
        if reasons:
            leaked.append({"doc_id": row.get("doc_id"),
                           "template": template_key(row.get("question", "")),
                           "reasons": reasons})
    if leaked:
        raise ValueError("%d rows leak LongMemEval content: %s"
                         % (len(leaked), leaked[:3]))
    body = {
        "version": MANIFEST_VERSION,
        "seed": seed,
        "policy": policy,
        "lme": leak.to_json(),
        "documents": doc_splits,
        "templates": template_splits,
        "counts": {
            "documents": {s: sum(1 for v in doc_splits.values() if v == s)
                          for s in SPLITS},
            "templates": {s: sum(1 for v in template_splits.values() if v == s)
                          for s in SPLITS},
            "rows": len(rows),
        },
    }
    body["digest"] = manifest_digest(body)
    return body


def manifest_digest(manifest):
    """sha256 of the canonical body, digest field excluded."""
    body = {k: v for k, v in manifest.items() if k != "digest"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def verify_manifest(manifest):
    """Raise when the manifest was edited after it was written."""
    got = manifest.get("digest")
    want = manifest_digest(manifest)
    if got != want:
        raise ValueError("manifest digest mismatch: %r != %r (edited?)"
                         % (got, want))
    return manifest


def write_manifest(path, manifest):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_manifest(path):
    with open(path, encoding="utf-8") as handle:
        return verify_manifest(json.load(handle))


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", required=True,
                    help="JSONL rows with doc_id, question, answer")
    ap.add_argument("--lme", default=os.environ.get(
        "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json"),
        help="LongMemEval oracle JSON (hashed, never trained on)")
    ap.add_argument("--out", default="", help="write the manifest here")
    ap.add_argument("--check-leak", action="store_true",
                    help="only audit the rows against LongMemEval; exit 2 on a hit")
    args = ap.parse_args(argv)

    rows = load_rows(args.pairs)
    if args.check_leak:
        leak = LeakIndex.from_lme(args.lme)
        hits = [(row.get("doc_id"), leak.check(row.get("question", ""),
                                              row.get("answer", "")))
                for row in rows]
        hits = [(doc, reasons) for doc, reasons in hits if reasons]
        print(json.dumps({"rows": len(rows), "leaks": len(hits),
                          "examples": hits[:5]}, indent=2))
        return 2 if hits else 0

    manifest = build_manifest(rows, args.lme)
    if args.out:
        write_manifest(args.out, manifest)
    print(json.dumps({"digest": manifest["digest"],
                      "counts": manifest["counts"],
                      "lme": manifest["lme"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
