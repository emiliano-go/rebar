"""Deterministic generators for Rebar's compositional evaluation.

Four families exercise different composition operations: proof (rule chaining),
plan (constrained ordering with a lexicographic tie-break), longspan (multi-fact
chains inside long filler) and niah (a single-needle long-context control).
Rows separate context (``text``) from ``question``, keep targets and steps on
one ASCII line, and record the structural facts needed to audit them in
``meta``.

Train and val share one token alphabet. Each family has one fixed two-letter
prefix for both splits (proof ``PT``, plan ``LT``, longspan ``ST``, niah
``NT``) followed by three zero-padded digits, so every token is five uppercase
characters and held-out rows use no unlearnable labels. The split holds out
specific source->target edges: every rule, constraint and fact is hashed as an
index pair by ``edge_split`` and a row may use only edges owned by its split.
Every token may be a source in both splits, so roles stay shared and only the
edges are unseen.
"""

import argparse
import functools
import hashlib
import itertools
import json
import os
import random

FAMILIES = ("proof", "plan", "longspan", "niah")
SPLITS = ("train", "val")
LEVELS = (1, 2, 3)

ROW_KEYS = ("id", "split", "family", "level", "text", "question", "target",
            "steps", "answer_at", "meta")

# Two uppercase letters plus three zero-padded digits: fixed width, so no token
# can be a substring of another. The prefix names the family and is shared by
# both splits, so the model sees one symbol alphabet; only edges are held out.
TOKEN_PREFIXES = {
    "proof": "PT",
    "plan": "LT",
    "longspan": "ST",
    "niah": "NT",
}

LONGSPAN_LEVELS = {1: (4096, 2), 2: (8192, 3), 3: (16384, 4)}
NIAH_BYTES = {1: 4096, 2: 8192, 3: 16384}

_DECOY_HOURS = ["8am", "9am", "10am", "11am", "1pm", "2pm", "3pm", "4pm", "5pm"]
_DECOY_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
               "saturday", "sunday"]
_DECOY_WORDS = ["amber", "birch", "cedar", "delta", "ember", "frost", "grove",
                "harbor", "ivory", "juniper", "kestrel", "larch", "marble",
                "nectar", "opal", "pebble", "quartz", "river", "saffron",
                "thorn", "umber", "violet", "willow", "xenon", "yarrow",
                "zephyr"]
_FILLER_FRAGMENTS = [
    "the office opens at {hour} on {day}.",
    "a routine note about {word} was filed on {day}.",
    "the value of {word} is {number}, according to the old ledger.",
    "the record for {word} lists {number} units on {day}.",
    "reference {ref} covers the {word} account.",
    "the {word} schedule was reviewed on {day}.",
    "estimates near {number} for {word} were not binding.",
    "staff at the {word} desk asked for {ref}.",
    "the value of {word} is {word2} in the margin note.",
    "a copy went to the {word} office on {day}.",
]


def _token(prefix, index):
    return "%s%03d" % (prefix, index)


def _prefix(family):
    return TOKEN_PREFIXES[family]


def edge_split(source_index, target_index):
    """Return the split owning a source->target index edge.

    The pair, not just one endpoint, is hashed, so every token can serve as a
    source or target in both splits and only specific edges are held out.
    """
    key = ("edge|%03d|%03d" % (source_index, target_index)).encode("ascii")
    return "train" if hashlib.sha256(key).digest()[0] & 1 == 0 else "val"


@functools.lru_cache(maxsize=None)
def _allowed_targets(source_index, split):
    return tuple(index for index in range(1000)
                 if edge_split(source_index, index) == split)


def _walk_chain(rng, split, hops):
    """Walk only allowed edges from a random start to distinct tokens."""
    start = rng.randrange(1000)
    chain = [start]
    used = {start}
    for _ in range(hops):
        source = chain[-1]
        candidates = [index for index in _allowed_targets(source, split)
                      if index not in used]
        if not candidates:
            raise ValueError("no allowed edge from %03d in %s"
                             % (source, split))
        target = rng.choice(candidates)
        chain.append(target)
        used.add(target)
    return chain


def _allowed_edge(rng, split, used):
    """Pick an allowed edge whose two endpoints are unused."""
    sources = [index for index in range(1000) if index not in used]
    rng.shuffle(sources)
    for source in sources:
        candidates = [index for index in _allowed_targets(source, split)
                      if index not in used and index != source]
        if candidates:
            target = rng.choice(candidates)
            used.add(source)
            used.add(target)
            return source, target
    raise ValueError("no allowed distractor edge in %s" % split)


def _make_rng(seed, family, split, level):
    key = ("%s|%s|%s|%s" % (seed, family, split, level)).encode("ascii")
    digest = hashlib.sha256(key).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _filler_paragraph(rng):
    parts = rng.sample(_FILLER_FRAGMENTS, rng.randint(2, 4))
    out = []
    for part in parts:
        out.append(part.format(
            hour=rng.choice(_DECOY_HOURS),
            day=rng.choice(_DECOY_DAYS),
            word=rng.choice(_DECOY_WORDS),
            word2=rng.choice(_DECOY_WORDS),
            number=rng.randrange(10, 990),
            ref="%04d-%s" % (rng.randrange(100, 9999), rng.choice("abcd"))))
    return " ".join(out)


def _pad_paragraphs(rng, target_bytes):
    """Grow filler until its joined length is at least target_bytes."""
    paras = []
    total = 0
    while total < target_bytes:
        para = _filler_paragraph(rng)
        if paras:
            total += 2
        total += len(para)
        paras.append(para)
    return paras


def _place_needles(rng, paras, needles):
    """Insert needles so at least one filler paragraph separates every pair."""
    count = len(needles)
    while len(paras) < count + 1:
        paras.append(_filler_paragraph(rng))
    boundaries = sorted(rng.sample(range(1, len(paras)), count))
    groups = []
    last = 0
    for boundary in boundaries:
        groups.append(paras[last:boundary])
        last = boundary
    groups.append(paras[last:])
    order = list(needles)
    rng.shuffle(order)
    out = []
    for index, group in enumerate(groups):
        out.extend(group)
        if index < count:
            out.append(order[index])
    return out


def _validate_row(row):
    if tuple(row.keys()) != ROW_KEYS:
        raise ValueError("row keys changed: %r" % (tuple(row.keys()),))
    for field in ("text", "question", "target"):
        value = row[field]
        if not isinstance(value, str) or not value:
            raise ValueError("%s must be a non-empty string" % field)
        value.encode("ascii")
    if not isinstance(row["steps"], list):
        raise ValueError("steps must be a list")
    for step in row["steps"]:
        if not isinstance(step, str) or not step:
            raise ValueError("every step must be a non-empty string")
        if "\n" in step or "\r" in step:
            raise ValueError("step is not single-line: %r" % (step,))
        step.encode("ascii")
    if "\n" in row["target"] or "\r" in row["target"]:
        raise ValueError("target is not single-line: %r" % (row["target"],))
    if row["target"] in row["question"]:
        raise ValueError("target appears in question: %r" % (row["question"],))
    if row["family"] in ("longspan", "niah"):
        occurrences = row["text"].count(row["target"])
        if occurrences != 1:
            raise ValueError("target occurs %d times in text" % occurrences)
        at = row["text"].find(row["target"])
        if row["answer_at"] != at:
            raise ValueError("answer_at %r does not point at %d"
                             % (row["answer_at"], at))
    elif row["answer_at"] is not None:
        raise ValueError("answer_at must be None for %s" % row["family"])
    if not row["steps"]:
        raise ValueError("steps must not be empty")


def _make_row(row_id, split, family, level, text, question, target, steps,
              answer_at, meta):
    row = {
        "id": row_id,
        "split": split,
        "family": family,
        "level": level,
        "text": text,
        "question": question,
        "target": target,
        "steps": list(steps),
        "answer_at": answer_at,
        "meta": meta,
    }
    _validate_row(row)
    return row


def _proof_row(rng, row_id, split, level):
    hops = level + 1
    prefix = _prefix("proof")
    chain_indices = _walk_chain(rng, split, hops)
    chain = [_token(prefix, index) for index in chain_indices]
    start, steps = chain[0], chain[1:]
    target = steps[-1]
    chain_pairs = [(chain[i], chain[i + 1]) for i in range(hops)]
    distractors = rng.randint(2, 4)
    used = set(chain_indices)
    distractor_pairs = []
    for _ in range(distractors):
        source_index, target_index = _allowed_edge(rng, split, used)
        distractor_pairs.append((_token(prefix, source_index),
                                 _token(prefix, target_index)))
    rules = list(chain_pairs) + distractor_pairs
    rng.shuffle(rules)
    text = "rules:\n" + "\n".join("%s -> %s" % (a, b) for a, b in rules)
    question = ("starting from %s, apply the rules and give the final entity"
                % start)
    meta = {
        "hops": hops,
        "rule_pairs": [[a, b] for a, b in chain_pairs],
        "all_rule_pairs": [[a, b] for a, b in rules],
        "distractors": distractors,
        "start": start,
        "doc_bytes": len(text),
    }
    return _make_row(row_id, split, "proof", level, text, question, target,
                     steps, None, meta)


def _lex_smallest_order(objects, constraints):
    best = None
    for perm in itertools.permutations(objects):
        position = {name: index for index, name in enumerate(perm)}
        if all(position[a] < position[b] for a, b in constraints):
            if best is None or perm < best:
                best = perm
    if best is None:
        raise ValueError("plan constraints have no valid order")
    return list(best)


def _plan_row(rng, row_id, split, level):
    n_constraints = level + 1
    min_objects = 3
    while min_objects * (min_objects - 1) // 2 < n_constraints:
        min_objects += 1
    prefix = _prefix("plan")
    while True:
        n_objects = rng.randint(min_objects, 6)
        chosen = rng.sample(range(1000), n_objects)
        objects = [_token(prefix, index) for index in chosen]
        hidden = list(chosen)
        rng.shuffle(hidden)
        allowed = [(hidden[i], hidden[j]) for i in range(n_objects)
                   for j in range(i + 1, n_objects)
                   if edge_split(hidden[i], hidden[j]) == split]
        if len(allowed) >= n_constraints:
            break
    sampled = rng.sample(allowed, n_constraints)
    constraints = [(_token(prefix, a), _token(prefix, b))
                   for a, b in sampled]
    order = _lex_smallest_order(objects, constraints)
    target = ", ".join(order)
    text = "objects: " + ", ".join(objects) + "\n"
    text += "\n".join("%s must be delivered before %s." % (a, b)
                      for a, b in constraints)
    question = ("deliver all objects listed in the document. give the order "
                "as object names separated by commas. if several orders "
                "satisfy every constraint, choose the lexicographically "
                "smallest order")
    meta = {
        "objects": len(objects),
        "constraints": len(constraints),
        "object_list": list(objects),
        "constraint_pairs": [[a, b] for a, b in constraints],
        "doc_bytes": len(text),
    }
    return _make_row(row_id, split, "plan", level, text, question, target,
                     order, None, meta)


def _chain_row(rng, row_id, split, family, level, needles, required_bytes):
    prefix = _prefix(family)
    chain_indices = _walk_chain(rng, split, needles)
    chain = [_token(prefix, index) for index in chain_indices]
    start, steps, target = chain[0], chain[1:], chain[-1]
    facts = ["the value of %s is %s" % (chain[i], chain[i + 1])
             for i in range(needles)]
    paras = _pad_paragraphs(rng, required_bytes)
    paras = _place_needles(rng, paras, facts)
    text = "\n\n".join(paras)
    question = "what is the value of %s?" % start
    positions = sorted(text.find(fact) for fact in facts)
    meta = {
        "needles": needles,
        "doc_bytes": len(text),
        "needle_positions": positions,
        "start": start,
    }
    return _make_row(row_id, split, family, level, text, question, target,
                     steps, text.find(target), meta)


def make_rows(family, split, level, count, seed):
    """Generate count deterministic rows for one family/split/level cell."""
    if family not in FAMILIES:
        raise ValueError("unknown family: %r" % (family,))
    if split not in SPLITS:
        raise ValueError("unknown split: %r" % (split,))
    if level not in LEVELS:
        raise ValueError("unknown level: %r" % (level,))
    if count < 0:
        raise ValueError("count must be non-negative")
    rng = _make_rng(seed, family, split, level)
    rows = []
    for index in range(count):
        row_id = "%s/%s/L%s/%04d" % (split, family, level, index)
        if family == "proof":
            row = _proof_row(rng, row_id, split, level)
        elif family == "plan":
            row = _plan_row(rng, row_id, split, level)
        elif family == "longspan":
            required_bytes, needles = LONGSPAN_LEVELS[level]
            row = _chain_row(rng, row_id, split, family, level, needles,
                             required_bytes)
        else:
            row = _chain_row(rng, row_id, split, family, level, 1,
                             NIAH_BYTES[level])
        rows.append(row)
    return rows


def _normalise_families(families):
    if families is None:
        return list(FAMILIES)
    if isinstance(families, str):
        families = [part.strip() for part in families.split(",") if part.strip()]
    out = []
    for family in families:
        if family not in FAMILIES:
            raise ValueError("unknown family: %r" % (family,))
        if family not in out:
            out.append(family)
    if not out:
        raise ValueError("at least one family is required")
    return out


def write_corpus(out_dir, count=400, seed=7, families=None):
    """Write train.jsonl, val.jsonl and manifest.json under out_dir.

    count is applied to every (split, family, level) cell. Returns the manifest.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    selected = _normalise_families(families)
    os.makedirs(out_dir, exist_ok=True)
    row_counts = {}
    sha256 = {}
    for split in SPLITS:
        rows = []
        for family in selected:
            for level in LEVELS:
                rows.extend(make_rows(family, split, level, count, seed))
        name = split + ".jsonl"
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="ascii", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        row_counts[split] = len(rows)
        with open(path, "rb") as handle:
            sha256[name] = hashlib.sha256(handle.read()).hexdigest()
    manifest = {
        "seed": seed,
        "count": count,
        "families": selected,
        "levels": list(LEVELS),
        "splits": list(SPLITS),
        "row_counts": row_counts,
        "sha256": sha256,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="ascii", newline="\n") as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--count", type=int, default=400,
                        help="rows per (split, family, level) cell")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--families", default=None,
                        help="comma-separated subset of %s"
                             % ", ".join(FAMILIES))
    args = parser.parse_args(argv)
    manifest = write_corpus(args.out, count=args.count, seed=args.seed,
                            families=args.families)
    print("composition data: %d train, %d val rows -> %s"
          % (manifest["row_counts"]["train"], manifest["row_counts"]["val"],
             args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
