"""Build the shared JEPA representation dataset for Rebar intent data.

Reads training/intent_data.py (no source changes) and emits:

  train.jsonl, val.jsonl    one row per surface text (positive or negative)
  pairs_train.jsonl, pairs_val.jsonl
                            text pairs labelled same_operation /
                            same_tool_same_action_diff_item /
                            same_tool_diff_action

Split discipline: paraphrase template families (canonical, paraphrase-base
index) are partitioned train/val, and every argument value pool is partitioned
train/val, so neither a paraphrase family nor an argument value crosses splits.
Canonical targets themselves are verified through the live doorman with
D.verify_combo; paraphrase texts are NOT verified (the generator never
validates input->target equivalence for them).

Run (CPU only, pinned):
  taskset -c 1 python3 research/jepa/data/build_dataset.py
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "training"))
sys.path.insert(0, os.path.join(REPO, "tool_system"))

import intent_data as D  # noqa: E402

SEED = 20261215
OUT = HERE
VERIFY_ROOT = "/tmp/jepa_verify_agent3"

# verify_combo hardcodes /tmp/rebar_intent_verify; redirect it to a private
# directory so concurrent agents cannot corrupt each other's verified archive.
_orig_fresh_ctl = D._fresh_ctl
D._fresh_ctl = lambda _root: _orig_fresh_ctl(VERIFY_ROOT)


def split_values(values, rng, val_frac=0.2, min_val=1):
    vals = list(values)
    rng.shuffle(vals)
    n_val = max(min_val, int(round(len(vals) * val_frac)))
    if n_val >= len(vals):
        n_val = max(0, len(vals) - 1)
    return vals[n_val:], vals[:n_val]


def base_families(n):
    """Indices of paraphrase bases held out for validation."""
    val = [i for i in range(n) if (i + 1) % 4 == 0]
    if not val:
        val = [n - 1]
    return val, [i for i in range(n) if i not in val]


def parse_tool_action(canon, kw):
    trace = D.trace_prefix(canon, kw)
    parts = trace.split(" >> ")[0].split(" | ")
    tool = parts[0].replace("tool ", "").strip()
    action = parts[1].replace("action ", "").strip()
    return tool, action


def main():
    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(VERIFY_ROOT, exist_ok=True)

    # --- argument value pools, each partitioned train / val -----------------
    pools = {}
    for name, values in (
        ("a", D.SHOPPING_ITEMS),
        ("b", D.EXPENSE_ITEMS),
        ("p", D.PEOPLE),
        ("d", D.DAYS),
        ("t", D.TIMES),
        ("m", D.MEDS),
        ("bk", D.BOOKS),
        ("fact", D.FACTS),
    ):
        pools[name] = split_values(values, rng)
    AMOUNTS = [3, 7, 12, 25, 40, 58, 99, 120, 180, 249]
    amounts_train, amounts_val = split_values(AMOUNTS, rng, val_frac=0.2, min_val=2)

    # --- template family split ---------------------------------------------
    fam_train = {}
    fam_val = {}
    for ci, (_canon, bases) in enumerate(D.CANONICALS):
        val, train = base_families(len(bases))
        fam_val[ci] = val
        fam_train[ci] = train

    def make_ops(canon_id, split):
        """Argument combinations for one canonical in one split."""
        canon, _bases = D.CANONICALS[canon_id]
        pname = "train" if split == "train" else "val"
        argsets = []
        fields = [f for f in ("a", "b", "p", "d", "t", "m", "bk", "n") if "{%s}" % f in canon]
        if "fact" in canon or "{c}" in canon:
            pool = pools["fact"][0 if pname == "train" else 1]
            argsets = [{"c": c, "v": v} for c, v in pool]
        elif canon_id == 0 or canon_id == 2 or canon_id == 3:
            pool = pools["a"][0 if pname == "train" else 1]
            argsets = [{"a": v} for v in pool]
        elif canon == "i spent {n} dollars on {b}":
            items = pools["b"][0 if pname == "train" else 1]
            amts = amounts_train if pname == "train" else amounts_val
            argsets = [{"n": n, "b": b} for b in items for n in amts]
        elif canon == "how much did i spend on {b}":
            items = pools["b"][0 if pname == "train" else 1]
            argsets = [{"b": v} for v in items]
        elif canon == "schedule a meeting with {p} on {d} at {t}":
            people = pools["p"][0 if pname == "train" else 1]
            days = pools["d"][0 if pname == "train" else 1]
            times = pools["t"][0 if pname == "train" else 1]
            argsets = [
                {"p": p, "d": d, "t": t}
                for p in people
                for d in days
                for t in times
            ]
        elif canon == "log my {m} dose at {t}":
            meds = pools["m"][0 if pname == "train" else 1]
            times = pools["t"][0 if pname == "train" else 1]
            argsets = [{"m": m, "t": t} for m in meds for t in times]
        elif canon == "add {bk} to my reading list":
            books = pools["bk"][0 if pname == "train" else 1]
            argsets = [{"bk": b} for b in books]
        else:
            argsets = [{}]  # argless canonicals: query canonicals
        rng.shuffle(argsets)
        # keep the operation sets bounded, dense enough for views and pairs
        has_args = bool(argsets) and bool(argsets[0])
        caps = {
            "train": 32 if has_args else 1,
            "val": 9 if has_args else 1,
        }
        return argsets[: caps[split]]

    rows = []
    seen_text = {}
    verified = {}
    drop_verify = 0
    dropped_detail = []
    conflicts = 0

    nonlocal_conflicts = [0]

    def add_row(text, op, split, template_family):
        key = text.strip().lower()
        if key in seen_text:
            if seen_text[key] != op["target"]:
                nonlocal_conflicts[0] += 1
            return False
        seen_text[key] = op["target"]
        rows.append(
            {
                "text": text,
                "tool": op["tool"],
                "action": op["action"],
                "target": op["target"],
                "template_family": template_family,
                "split": split,
                "op_id": op["op_id"],
                "canon_id": op["canon_id"],
                "args": op["kw"],
                "intent": "positive",
            }
        )
        return True

    # --- positives ----------------------------------------------------------
    for split in ("train", "val"):
        views = 12 if split == "train" else 10
        for ci, (canon, bases) in enumerate(D.CANONICALS):
            fams = fam_train[ci] if split == "train" else fam_val[ci]
            for kw in make_ops(ci, split):
                target = canon.format(**kw)
                vk = D.verify_key(canon, kw)
                if vk not in verified:
                    verified[vk] = bool(D.verify_combo(canon, kw))
                if not verified[vk]:
                    drop_verify += 1
                    if len(dropped_detail) < 20:
                        dropped_detail.append({"canon_id": ci, "args": kw})
                    continue
                tool, action = parse_tool_action(canon, kw)
                op_id = "%d:%s" % (ci, "|".join("%s=%s" % (k, kw[k]) for k in sorted(kw)))
                op = {
                    "op_id": op_id,
                    "canon_id": ci,
                    "target": target,
                    "kw": kw,
                    "tool": tool,
                    "action": action,
                }
                got = 0
                tries = 0
                while got < views and tries < views * 30:
                    tries += 1
                    bi = rng.choice(fams)
                    base = bases[bi]
                    text = D.messy(base.format(**kw), rng)
                    if text.strip().lower() == target.strip().lower():
                        text = D.transform(target, rng)
                    if text.strip().lower() == target.strip().lower():
                        continue
                    if add_row(text, op, split, "%d:%d" % (ci, bi)):
                        got += 1

    # --- negatives ("none"), doorman-abstain filtered -----------------------
    neg_rng = random.Random(SEED + 1)
    intent_bases = D.NO_INTENT
    neg_val_bases = [i for i in range(len(intent_bases)) if (i + 1) % 4 == 0]
    neg_train_bases = [i for i in range(len(intent_bases)) if i not in neg_val_bases]
    neg_rows_counts = {"train": 0, "val": 0}
    neg_dropped = 0
    for split in ("train", "val"):
        target_neg = 400 if split == "train" else 100
        fams = neg_train_bases if split == "train" else neg_val_bases
        got = 0
        tries = 0
        while got < target_neg and tries < target_neg * 20:
            tries += 1
            bi = neg_rng.choice(fams)
            base = intent_bases[bi]
            kw = {}
            pname = "train" if split == "train" else "val"
            if "{a}" in base:
                kw["a"] = neg_rng.choice(pools["a"][0 if pname == "train" else 1])
            if "{bk}" in base:
                kw["bk"] = neg_rng.choice(pools["bk"][0 if pname == "train" else 1])
            if "{p}" in base:
                kw["p"] = neg_rng.choice(pools["p"][0 if pname == "train" else 1])
            text = D.messy(base.format(**kw), neg_rng)
            if text.strip().lower() in seen_text:
                continue
            # fresh doorman per check; only abstains are kept, matching intent_data
            ctl = D._fresh_ctl(VERIFY_ROOT)
            os.environ["REBAR_TOTEM"] = "0"
            r = ctl.handle(text)
            if r.get("status") != "abstain":
                neg_dropped += 1
                continue
            seen_text[text.strip().lower()] = "none"
            rows.append(
                {
                    "text": text,
                    "tool": "none",
                    "action": "none",
                    "target": "none",
                    "template_family": "no_intent:%d" % bi,
                    "split": split,
                    "op_id": "none:%d:%d" % (bi, got),
                    "canon_id": -1,
                    "args": kw,
                    "intent": "none",
                }
            )
            got += 1
            neg_rows_counts[split] += 1

    # --- write row files ----------------------------------------------------
    for split in ("train", "val"):
        part = [r for r in rows if r["split"] == split]
        rng.shuffle(part)
        with open(os.path.join(OUT, "%s.jsonl" % split), "w") as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- pairs --------------------------------------------------------------
    def write_pairs(split, per_relation):
        part = [r for r in rows if r["split"] == split and r["intent"] == "positive"]
        by_op = {}
        for r in part:
            by_op.setdefault(r["op_id"], []).append(r)
        ops = sorted(by_op.keys())
        pairs = []

        def add_pair(a, b, relation, diff_arg=None):
            pairs.append(
                {
                    "text_a": a["text"],
                    "text_b": b["text"],
                    "relation": relation,
                    "diff_arg": diff_arg,
                    "split": split,
                    "op_a": a["op_id"],
                    "op_b": b["op_id"],
                    "tool": a["tool"] if relation != "same_tool_same_action_diff_item" else a["tool"],
                    "action": a["action"] if relation != "same_tool_diff_action" else None,
                    "tool_a": a["tool"],
                    "action_a": a["action"],
                    "tool_b": b["tool"],
                    "action_b": b["action"],
                }
            )

        # same_operation: two distinct surface texts for the same operation
        cand = [o for o in ops if len(by_op[o]) >= 2]
        rng.shuffle(cand)
        seen_pairs = set()
        same = sum(1 for p in pairs if p["relation"] == "same_operation")
        tries = 0
        while same < per_relation and cand and tries < per_relation * 60:
            tries += 1
            o = rng.choice(cand)
            rs = by_op[o]
            if len(rs) < 2:
                continue
            a, b = rng.sample(rs, 2)
            key = tuple(sorted((a["text"], b["text"])))
            if key in seen_pairs or a["text"].strip().lower() == b["text"].strip().lower():
                continue
            seen_pairs.add(key)
            add_pair(a, b, "same_operation")
            same += 1

        # same_tool_same_action_diff_item: same canonical template, different
        # args. Stratified by canonical and by the changed argument so the
        # label does not collapse onto one template.
        groups = {}
        for o in ops:
            r0 = by_op[o][0]
            if r0["canon_id"] >= 0:
                groups.setdefault(r0["canon_id"], []).append(o)
        buckets = []
        for ci, ol in sorted(groups.items()):
            cand = []
            for i in range(len(ol)):
                for j in range(i + 1, len(ol)):
                    oa, ob = ol[i], ol[j]
                    aa, ab = by_op[oa][0]["args"], by_op[ob][0]["args"]
                    diff = sorted(k for k in aa if aa[k] != ab.get(k))
                    xa, xb = by_op[oa][0], by_op[ob][0]
                    if xa["action"] == xb["action"] and diff:
                        cand.append((oa, ob, diff[0]))
            if cand:
                buckets.append((ci, cand))
        rng.shuffle(buckets)
        for _ci, cand in buckets:
            rng.shuffle(cand)
        idxs = {ci: 0 for ci, _ in buckets}
        seen_pair_keys = set()
        count = sum(1 for p in pairs if p["relation"] == "same_tool_same_action_diff_item")
        guard = 0
        while count < per_relation and buckets and guard < per_relation * 40:
            guard += 1
            progressed = False
            for ci, cand in buckets:
                if count >= per_relation:
                    break
                i = idxs[ci]
                if i >= len(cand):
                    i = 0
                oa, ob, diff_arg = cand[i]
                idxs[ci] = i + 1
                a = rng.choice(by_op[oa])
                b = rng.choice(by_op[ob])
                pk = tuple(sorted((a["text"], b["text"])))
                if pk in seen_pair_keys or a["text"].strip().lower() == b["text"].strip().lower():
                    continue
                seen_pair_keys.add(pk)
                add_pair(a, b, "same_tool_same_action_diff_item", diff_arg)
                count += 1
                progressed = True
            if not progressed:
                break

        # same_tool_diff_action: same tool, different action. Stratified by
        # (tool, action_a, action_b) so every action surface is represented.
        tgroups = {}
        for o in ops:
            r0 = by_op[o][0]
            tgroups.setdefault(r0["tool"], []).append(o)
        abuckets = []
        for tool, ol in sorted(tgroups.items()):
            by_action = {}
            for o in ol:
                r0 = by_op[o][0]
                by_action.setdefault(r0["action"], []).append(o)
            acts = sorted(by_action)
            for ia in range(len(acts)):
                for ib in range(ia + 1, len(acts)):
                    cand = []
                    for oa in by_action[acts[ia]]:
                        for ob in by_action[acts[ib]]:
                            cand.append((oa, ob))
                    if cand:
                        rng.shuffle(cand)
                        abuckets.append(((tool, acts[ia], acts[ib]), cand))
        aidxs = {key: 0 for key, _ in abuckets}
        seen_action_keys = set()
        count = sum(1 for p in pairs if p["relation"] == "same_tool_diff_action")
        guard = 0
        while count < per_relation and abuckets and guard < per_relation * 40:
            guard += 1
            progressed = False
            for key, cand in abuckets:
                if count >= per_relation:
                    break
                i = aidxs[key]
                if i >= len(cand):
                    i = 0
                oa, ob = cand[i]
                aidxs[key] = i + 1
                a = rng.choice(by_op[oa])
                b = rng.choice(by_op[ob])
                pk = tuple(sorted((a["text"], b["text"])))
                if pk in seen_action_keys or a["text"].strip().lower() == b["text"].strip().lower():
                    continue
                seen_action_keys.add(pk)
                add_pair(a, b, "same_tool_diff_action")
                count += 1
                progressed = True
            if not progressed:
                break

        rng.shuffle(pairs)
        with open(os.path.join(OUT, "pairs_%s.jsonl" % split), "w") as fh:
            for p in pairs:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        return pairs

    pairs_train = write_pairs("train", 1500)
    pairs_val = write_pairs("val", 400)

    # --- report -------------------------------------------------------------
    def counts(part):
        c = {"rows": len(part)}
        c["positive"] = sum(1 for r in part if r["intent"] == "positive")
        c["negative"] = sum(1 for r in part if r["intent"] == "none")
        c["ops"] = len({r["op_id"] for r in part if r["intent"] == "positive"})
        c["families"] = len({r["template_family"] for r in part})
        c["tools"] = {}
        for r in part:
            c["tools"][r["tool"]] = c["tools"].get(r["tool"], 0) + 1
        return c

    summary = {
        "seed": SEED,
        "rows": {s: counts([r for r in rows if r["split"] == s]) for s in ("train", "val")},
        "pairs": {
            "train": len(pairs_train),
            "val": len(pairs_val),
            "train_by_relation": {
                rel: sum(1 for p in pairs_train if p["relation"] == rel)
                for rel in ("same_operation", "same_tool_same_action_diff_item", "same_tool_diff_action")
            },
            "val_by_relation": {
                rel: sum(1 for p in pairs_val if p["relation"] == rel)
                for rel in ("same_operation", "same_tool_same_action_diff_item", "same_tool_diff_action")
            },
        },
        "dropped_verify": drop_verify,
        "neg_dropped_doorman_handled": neg_dropped,
        "neg_counts": neg_rows_counts,
        "verified_combos": len(verified),
        "dropped_detail": dropped_detail,
        "text_conflicts": nonlocal_conflicts[0],
        "split_checks": {
            "family_overlap": sorted(
                {r["template_family"] for r in rows if r["split"] == "train"}
                & {r["template_family"] for r in rows if r["split"] == "val"}
            ),
            "arg_overlap": {
                k: sorted(
                    {r["args"][k] for r in rows if r["split"] == "train" and k in r["args"]}
                    & {r["args"][k] for r in rows if r["split"] == "val" and k in r["args"]}
                )
                for k in ("a", "b", "p", "d", "t", "m", "bk", "n", "c", "v")
            },
        },
    }
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
