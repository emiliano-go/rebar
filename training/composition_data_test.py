"""Hermetic gates for training/composition_data.py.

The suite checks the four compositional families without a model or a live
doorman: proof chains follow the shuffled rules from the start to the target;
plan targets are the lexicographically smallest valid order and satisfy every
constraint; longspan/niah documents reach their byte floor, contain every chain
fact, place the target exactly once and keep needles apart. It also checks the
shared token alphabet (one family prefix in both splits) and the held-out edge
split: every parsed rule/constraint/fact edge satisfies the same deterministic
``edge_split`` predicate in both generator and tests, train and val edge-pair
sets are disjoint, and each split's targets still cover both index halves.
Every token can be a source in both splits, so source-half disjointness and
disjoint target sets are intentionally not required. It also checks the exact
row schema and ids, determinism, and that write_corpus writes a manifest whose
hashes match its files.
"""

import collections
import hashlib
import itertools
import json
import os
import re
import tempfile

import composition_data as C

FAILS = []
PER_CELL = 8
TARGET_SAMPLE = 30
TARGET_MAX_SHARE = 0.15
TOKEN_RE = re.compile(r"[A-Z]{2}\d{3}")
RULE_RE = re.compile(r"^([A-Z]{2}\d{3}) -> ([A-Z]{2}\d{3})$", re.M)
PLAN_RE = re.compile(
    r"^([A-Z]{2}\d{3}) must be delivered before ([A-Z]{2}\d{3})\.$", re.M)
FACT_RE = re.compile(r"the value of ([A-Z]{2}\d{3}) is ([A-Z]{2}\d{3})")


def gate(name, ok, detail=None):
    print("  %-68s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def collect_rows(count=PER_CELL, seed=7):
    out = {}
    for split in C.SPLITS:
        for family in C.FAMILIES:
            for level in C.LEVELS:
                out[(split, family, level)] = C.make_rows(
                    family, split, level, count, seed)
    return out


def satisfies(order, constraints):
    position = {name: index for index, name in enumerate(order)}
    return all(name in position and other in position
               and position[name] < position[other]
               for name, other in constraints)


def source_pairs(row):
    if row["family"] == "proof":
        return RULE_RE.findall(row["text"])
    if row["family"] == "plan":
        return PLAN_RE.findall(row["text"])
    return FACT_RE.findall(row["text"])


def token_index(token):
    return int(token[2:])


def check_schema_and_counts(data):
    bad_counts = {key: len(rows) for key, rows in data.items()
                  if len(rows) != PER_CELL}
    gate("every family/level/split cell generates the requested rows",
         not bad_counts, bad_counts)
    gate("generated rows for each family/level are nonempty",
         all(data.values()), [key for key, rows in data.items() if not rows])
    schema_bad = []
    ids = []
    for (split, family, level), rows in data.items():
        for index, row in enumerate(rows):
            ids.append(row["id"])
            if tuple(row.keys()) != C.ROW_KEYS:
                schema_bad.append(("keys", row.get("id")))
            expected_id = "%s/%s/L%s/%04d" % (split, family, level, index)
            if row["id"] != expected_id:
                schema_bad.append(("id", row.get("id"), expected_id))
            if (row["split"] != split or row["family"] != family
                    or row["level"] != level):
                schema_bad.append(("cell", row["id"]))
            if not isinstance(row["text"], str):
                schema_bad.append(("text", row["id"]))
            if not isinstance(row["question"], str):
                schema_bad.append(("question", row["id"]))
            if not isinstance(row["target"], str) or not row["target"]:
                schema_bad.append(("target", row["id"]))
            if not isinstance(row["steps"], list) or not all(
                    isinstance(step, str) and step for step in row["steps"]):
                schema_bad.append(("steps", row["id"]))
            if not isinstance(row["meta"], dict):
                schema_bad.append(("meta", row["id"]))
            if not isinstance(row["answer_at"], (int, type(None))):
                schema_bad.append(("answer_at", row["id"]))
            for value in ([row["text"], row["question"], row["target"]]
                          + list(row["steps"])):
                try:
                    value.encode("ascii")
                except (UnicodeEncodeError, AttributeError):
                    schema_bad.append(("ascii", row["id"]))
            for value in [row["target"]] + list(row["steps"]):
                if "\n" in value or "\r" in value:
                    schema_bad.append(("multiline", row["id"]))
    gate("rows have the exact schema, ASCII text and single-line targets/steps",
         not schema_bad, schema_bad[:5])
    gate("ids are unique and stable", len(ids) == len(set(ids)),
         len(ids) - len(set(ids)))


def check_determinism(data):
    again = collect_rows()
    gate("same seed and arguments regenerate identical rows", data == again,
         [key for key in data if data[key] != again.get(key)][:3])


def check_question_leaks(data):
    leaks = []
    for key, rows in data.items():
        for row in rows:
            if row["target"] in row["question"]:
                leaks.append((key, row["target"], row["question"]))
    gate("no generated target appears in its question", not leaks, leaks[:3])


def check_shared_alphabet_and_edges(data):
    prefix_bad = []
    parse_bad = []
    edge_bad = {"train": [], "val": []}
    edges = {"train": set(), "val": set()}
    target_tokens = {family: {"train": set(), "val": set()}
                     for family in C.FAMILIES}
    for (split, family, _level), rows in data.items():
        family_prefix = C.TOKEN_PREFIXES[family]
        for row in rows:
            tokens = TOKEN_RE.findall(row["target"])
            if not tokens or any(token[:2] != family_prefix
                                 for token in tokens):
                prefix_bad.append((row["id"], row["target"]))
            target_tokens[family][split].update(tokens)
            pairs = source_pairs(row)
            if not pairs:
                parse_bad.append((row["id"], "no edge pairs"))
            for source, target in pairs:
                if (source[:2] != family_prefix
                        or target[:2] != family_prefix):
                    prefix_bad.append((row["id"], source, target))
                expected = C.edge_split(token_index(source),
                                        token_index(target))
                if expected != split:
                    edge_bad[split].append(
                        (row["id"], source, target, expected))
                edges[split].add((source, target))
    gate("every target and edge token uses the family's shared prefix",
         not prefix_bad, prefix_bad[:5])
    gate("every rule, constraint and fact parses to a token edge pair",
         not parse_bad, parse_bad[:5])
    gate("every train rule/constraint/fact edge satisfies the train predicate",
         not edge_bad["train"], edge_bad["train"][:5])
    gate("every val rule/constraint/fact edge satisfies the val predicate",
         not edge_bad["val"], edge_bad["val"][:5])
    gate("train and val edge-pair sets are disjoint",
         not (edges["train"] & edges["val"]),
         sorted(edges["train"] & edges["val"])[:5])
    alphabet_bad = []
    for family in C.FAMILIES:
        prefixes = {token[:2] for split in C.SPLITS
                    for token in target_tokens[family][split]}
        if prefixes != {C.TOKEN_PREFIXES[family]}:
            alphabet_bad.append((family, sorted(prefixes)))
        if not target_tokens[family]["train"] or not target_tokens[family]["val"]:
            alphabet_bad.append((family, "empty split targets"))
    gate("train and val targets use the same family prefix/alphabet",
         not alphabet_bad, alphabet_bad)
    halves_bad = []
    for family in C.FAMILIES:
        for split in C.SPLITS:
            tokens = target_tokens[family][split]
            halves = {token_index(token) < 500 for token in tokens}
            if halves != {True, False}:
                halves_bad.append((split, family, sorted(tokens)[:5]))
    gate("each split's sampled targets cover both index halves per family",
         not halves_bad, halves_bad)


def check_proof(data):
    bad = []
    pairs_by_split = {"train": set(), "val": set()}
    for split in C.SPLITS:
        for level in C.LEVELS:
            for row in data[(split, "proof", level)]:
                hops = level + 1
                meta = row["meta"]
                pairs = re.findall(
                    r"^([A-Z]{2}\d{3}) -> ([A-Z]{2}\d{3})$",
                    row["text"], re.M)
                pairs_by_split[split].update(pairs)
                mapping = collections.defaultdict(list)
                for left, right in pairs:
                    mapping[left].append(right)
                if len(pairs) != len(row["text"].splitlines()) - 1:
                    bad.append(("parse", row["id"]))
                if any(len(targets) != 1 for targets in mapping.values()):
                    bad.append(("function", row["id"]))
                if meta.get("hops") != hops or len(row["steps"]) != hops:
                    bad.append(("hops", row["id"]))
                if meta.get("distractors") is None or meta["distractors"] < 2:
                    bad.append(("distractors", row["id"]))
                if len(pairs) != hops + meta.get("distractors", -1):
                    bad.append(("pair count", row["id"]))
                start = meta.get("start")
                if not isinstance(start, str) or not start:
                    bad.append(("start", row["id"]))
                    continue
                node = start
                path = []
                seen = {start}
                ok = True
                for _ in range(hops):
                    nexts = mapping.get(node)
                    if not nexts or len(nexts) != 1 or nexts[0] in seen:
                        ok = False
                        break
                    node = nexts[0]
                    seen.add(node)
                    path.append(node)
                if ok and node in mapping:
                    ok = False
                if not ok or path != row["steps"] or node != row["target"]:
                    bad.append(("chain", row["id"]))
                chain = [start] + list(row["steps"])
                expected = [[chain[i], chain[i + 1]]
                            for i in range(len(chain) - 1)]
                if meta.get("rule_pairs") != expected:
                    bad.append(("rule_pairs", row["id"]))
                if [[a, b] for a, b in pairs] != meta.get("all_rule_pairs"):
                    bad.append(("all_rule_pairs", row["id"]))
                chain_tokens = set(chain)
                for left, right in pairs:
                    if [left, right] not in expected and (
                            left in chain_tokens or right in chain_tokens):
                        bad.append(("related distractor", row["id"]))
    gate("proof rules are unambiguous and recover the exact chain to target",
         not bad, bad[:5])
    overlap = pairs_by_split["train"] & pairs_by_split["val"]
    gate("proof train and val rule pairs are disjoint", not overlap,
         sorted(overlap)[:5])


def check_plan(data):
    bad = []
    for split in C.SPLITS:
        for level in C.LEVELS:
            for row in data[(split, "plan", level)]:
                meta = row["meta"]
                objects = meta.get("object_list")
                constraints = meta.get("constraint_pairs")
                if not isinstance(objects, list) or not isinstance(
                        constraints, list):
                    bad.append(("meta", row["id"]))
                    continue
                if meta.get("objects") != len(objects) or meta.get(
                        "constraints") != len(constraints):
                    bad.append(("counts", row["id"]))
                if not 3 <= len(objects) <= 6:
                    bad.append(("object count", row["id"]))
                if len(set(objects)) != len(objects):
                    bad.append(("object unique", row["id"]))
                if len(constraints) != level + 1:
                    bad.append(("constraint count", row["id"]))
                order = row["steps"]
                if sorted(order) != sorted(objects):
                    bad.append(("order objects", row["id"]))
                if row["target"] != ", ".join(order):
                    bad.append(("target join", row["id"]))
                if not satisfies(order, constraints):
                    bad.append(("constraint violated", row["id"]))
                valid = [perm for perm in itertools.permutations(objects)
                         if satisfies(perm, constraints)]
                if not valid or tuple(order) != min(valid):
                    bad.append(("not lexicographically smallest", row["id"]))
                if "lexicographically" not in row["question"]:
                    bad.append(("tie-break missing", row["id"]))
                if [list(pair) for pair in PLAN_RE.findall(row["text"])] != constraints:
                    bad.append(("text constraints", row["id"]))
    gate("plan orders satisfy every constraint and are lexicographically "
         "smallest", not bad, bad[:5])


def check_target_distribution():
    worst = 0.0
    total = 0
    info = {}
    for split in C.SPLITS:
        for family in C.FAMILIES:
            for level in C.LEVELS:
                rows = C.make_rows(family, split, level, TARGET_SAMPLE, seed=131)
                counts = collections.Counter(row["target"] for row in rows)
                share = (counts.most_common(1)[0][1] / float(len(rows))
                         if rows else 1.0)
                info["%s/%s/L%s" % (split, family, level)] = round(share, 3)
                worst = max(worst, share)
                total += len(rows)
    gate("no family/level target dominates its cell",
         total > 0 and worst < TARGET_MAX_SHARE, info)


def check_long_rows(data):
    bad_lengths = []
    bad_needles = []
    bad_targets = []
    bad_chain = []
    bad_adjacent = []
    for split in C.SPLITS:
        for level in C.LEVELS:
            for family in ("longspan", "niah"):
                rows = data[(split, family, level)]
                if family == "longspan":
                    required, needles = C.LONGSPAN_LEVELS[level]
                else:
                    required, needles = C.NIAH_BYTES[level], 1
                for row in rows:
                    text = row["text"]
                    meta = row["meta"]
                    if len(text) < required or meta.get("doc_bytes") != len(
                            text):
                        bad_lengths.append((row["id"], len(text), required))
                    if meta.get("needles") != needles:
                        bad_needles.append((row["id"], meta.get("needles"),
                                            needles))
                    if (text.count(row["target"]) != 1
                            or row["answer_at"] != text.find(row["target"])
                            or row["target"] in row["question"]):
                        bad_targets.append(row["id"])
                    if len(row["steps"]) != needles or any(
                            step not in text for step in row["steps"]):
                        bad_chain.append((row["id"], "steps"))
                        continue
                    start = meta.get("start")
                    if not isinstance(start, str) or not start:
                        bad_chain.append((row["id"], "start"))
                        continue
                    chain = [start] + list(row["steps"])
                    if len(set(chain)) != len(chain):
                        bad_chain.append((row["id"], "chain unique"))
                        continue
                    facts = [
                        "the value of %s is %s" % (chain[i], chain[i + 1])
                        for i in range(len(chain) - 1)]
                    if len(facts) != needles or any(
                            fact not in text for fact in facts):
                        bad_chain.append((row["id"], "facts"))
                        continue
                    positions = [text.find(fact) for fact in facts]
                    if meta.get("needle_positions") != sorted(positions):
                        bad_chain.append((row["id"], "positions"))
                    intervals = sorted(
                        (position, position + len(fact))
                        for position, fact in zip(positions, facts))
                    for index in range(len(intervals) - 1):
                        gap = intervals[index + 1][0] - intervals[index][1]
                        if gap < 2:
                            bad_adjacent.append((row["id"], gap))
    gate("longspan/niah documents reach the requested byte length",
         not bad_lengths, bad_lengths[:3])
    gate("longspan/niah record the requested needle counts",
         not bad_needles, bad_needles[:3])
    gate("longspan/niah targets occur once at answer_at and not in the question",
         not bad_targets, bad_targets[:3])
    gate("longspan/niah documents contain every chain fact and step",
         not bad_chain, bad_chain[:3])
    gate("longspan needles are separated by filler, not adjacent",
         not bad_adjacent, bad_adjacent[:3])


def check_write_corpus():
    with tempfile.TemporaryDirectory(prefix="composition-data-") as tmp:
        out = os.path.join(tmp, "one")
        manifest = C.write_corpus(out, count=1, seed=5)
        paths = {name: os.path.join(out, name)
                 for name in ("train.jsonl", "val.jsonl", "manifest.json")}
        gate("write_corpus writes train.jsonl, val.jsonl and manifest.json",
             all(os.path.isfile(path) for path in paths.values()),
             sorted(paths))
        with open(paths["manifest.json"], encoding="ascii") as handle:
            on_disk = json.load(handle)
        gate("manifest records seed, count, families and levels",
             on_disk.get("seed") == 5 and on_disk.get("count") == 1
             and on_disk.get("families") == list(C.FAMILIES)
             and on_disk.get("levels") == list(C.LEVELS), on_disk)
        gate("manifest keeps one row-count map",
             "rows" not in on_disk, sorted(on_disk))
        parsed = {}
        sha_bad = []
        count_bad = []
        cell_rows = set()
        split_bad = []
        for name in ("train.jsonl", "val.jsonl"):
            with open(paths[name], "rb") as handle:
                raw = handle.read()
            digest = hashlib.sha256(raw).hexdigest()
            if on_disk.get("sha256", {}).get(name) != digest:
                sha_bad.append(name)
            rows = [json.loads(line) for line in
                    raw.decode("ascii").splitlines() if line.strip()]
            parsed[name] = rows
            if on_disk.get("row_counts", {}).get(name[:-6]) != len(rows):
                count_bad.append((name, len(rows)))
            for row in rows:
                cell_rows.add((row["split"], row["family"], row["level"]))
                if row["split"] != name[:-6]:
                    split_bad.append(row["id"])
        gate("manifest sha256 values match the written files", not sha_bad,
             sha_bad)
        gate("manifest row counts match the written files", not count_bad,
             count_bad)
        gate("every row is filed under its own split", not split_bad,
             split_bad[:3])
        expected_cells = {(split, family, level)
                          for split in C.SPLITS
                          for family in C.FAMILIES
                          for level in C.LEVELS}
        gate("written corpus has a row for every family/level in both splits",
             cell_rows == expected_cells,
             sorted(expected_cells - cell_rows)[:5])
        out2 = os.path.join(tmp, "two")
        manifest2 = C.write_corpus(out2, count=1, seed=5)
        gate("write_corpus is deterministic",
             manifest["sha256"] == manifest2["sha256"],
             (manifest["sha256"], manifest2["sha256"]))
        out3 = os.path.join(tmp, "cli")
        code = C.main(["--out", out3, "--count", "1", "--seed", "7",
                       "--families", "proof,plan"])
        with open(os.path.join(out3, "manifest.json"), encoding="ascii") as h:
            cli_manifest = json.load(h)
        gate("CLI exits 0 and writes a manifest for the selected families",
             code == 0 and cli_manifest.get("families") == ["proof", "plan"]
             and cli_manifest.get("row_counts", {}).get("train") == 6,
             (code, cli_manifest))


def main():
    print("composition data: the properties that make the four families "
          "meaningful")
    gate("FAMILIES is the four declared families",
         C.FAMILIES == ("proof", "plan", "longspan", "niah"), C.FAMILIES)
    gate("SPLITS is train then val", C.SPLITS == ("train", "val"), C.SPLITS)
    gate("LEVELS is 1, 2, 3", C.LEVELS == (1, 2, 3), C.LEVELS)
    gate("families share fixed prefixes PT/LT/ST/NT across splits",
         C.TOKEN_PREFIXES == {"proof": "PT", "plan": "LT",
                              "longspan": "ST", "niah": "NT"},
         C.TOKEN_PREFIXES)
    mixed_bad = []
    for source in range(20):
        seen = {C.edge_split(source, target) for target in range(60)}
        if seen != set(C.SPLITS):
            mixed_bad.append((source, sorted(seen)))
    gate("the edge predicate gives one source edges in both splits",
         not mixed_bad, mixed_bad[:5])
    data = collect_rows()
    check_schema_and_counts(data)
    check_determinism(data)
    check_question_leaks(data)
    check_shared_alphabet_and_edges(data)
    check_proof(data)
    check_plan(data)
    check_target_distribution()
    check_long_rows(data)
    check_write_corpus()
    print()
    if FAILS:
        print("COMPOSITION-DATA-FAILED: %d gate(s)" % len(FAILS))
        return 1
    print("COMPOSITION-DATA-OK: 0 gate(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
