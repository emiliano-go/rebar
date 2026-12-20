#!/usr/bin/env python3
"""Resolve every hand-written spec exhaustively and print leaf/closure diagnostics."""
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ocmc  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
ROW_FILE = os.path.join(ROOT, "research", "lme_llm_judge", "qa_bench_main_full_local.json")


def load_specs():
    specs = []
    for path in sorted(glob.glob(os.path.join(HERE, "specs_batch*.py"))):
        name = os.path.basename(path)[:-3]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        specs.extend(mod.SPECS)
    return specs


def corpus_for(row):
    docs = []
    d = row["ingests"][0]["source"] if row.get("ingests") else None
    if not d or not os.path.isdir(d):
        return ocmc.Corpus([])
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            docs.append((name, open(p, encoding="utf-8", errors="replace").read()))
    return ocmc.Corpus(docs)


def main():
    wanted = {int(x) for x in sys.argv[1].split(",")} if len(sys.argv) > 1 else None
    rows = {r["index"]: r for r in json.load(open(ROW_FILE))["rows"]}
    for spec in load_specs():
        if wanted and spec["index"] not in wanted:
            continue
        row = rows[spec["index"]]
        corpus = corpus_for(row)
        leaves = {}
        for ld in spec["leaves"]:
            leaf = ocmc.Leaf(ld["id"], ld["otype"], ld["demand"], ld["cost"], ld["check"], value=ld.get("value"))
            leaf.resolve(corpus, row["question"])
            leaves[leaf.id] = leaf
        cl = ocmc.close(spec["tree"], leaves)
        ans = ocmc.answer_from(spec, leaves, corpus)
        print(f"\n## {spec['index']} {row['qid']} [{row['type']}] closed={cl.closed} act={cl.act}")
        print(f"Q: {row['question']}")
        for lid, leaf in leaves.items():
            n = len(leaf.cert.records) if leaf.cert else 0
            print(f"  {lid} {leaf.otype:12s} cost={leaf.cost} {leaf.status:7s} n={n} {leaf.cert.reason if leaf.cert else ''}")
        print(f"  answer: {ans!r}")
        print(f"  gold  : {row['gold']!r}")
        print(f"  em={ocmc.em(ans or '', row['gold'])} saved_pred_em={row['em']}")


if __name__ == "__main__":
    main()
