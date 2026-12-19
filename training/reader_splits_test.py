"""Hermetic gates for training/reader_splits.py.

No real LongMemEval content and no archive text is needed: the suite writes a
small synthetic oracle with the same schema and checks that exact and near
duplicates are refused, that splits are assigned per document and per
template, that a held-out template wins over a train document, and that an
edited manifest stops verifying. It also checks that the manifest stores no
question or answer text.
"""

import json
import os
import tempfile

import reader_splits as S

FAILS = []


def gate(name, ok, detail=None):
    print("  %-68s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    return path


SYNTH = [
    {"question_id": "q1", "question_type": "temporal-reasoning",
     "question": "What was the first issue I had with my new car after its first service?",
     "answer": "GPS system not functioning correctly"},
    {"question_id": "q2", "question_type": "single-session-user",
     "question": "Which grocery store did I switch to in March?",
     "answer": "the farmers market on Fourth Street"},
]


def main():
    tmp = tempfile.mkdtemp(prefix="reader_splits_test_")
    lme = write_json(os.path.join(tmp, "oracle.json"), SYNTH)

    print("normalisation")
    gate("case and whitespace collapse",
         S.normalise("  Hello   World ") == "hello world")
    gate("tokens drop punctuation",
         S.tokens("a, b-c_d!") == ["a", "b", "c", "d"])
    gate("shingles need the full width", S.shingles(["a", "b"]) == set())
    gate("shingles are deterministic",
         S.shingles("one two three four five".split())
         == S.shingles("one two three four five".split()))

    print("bucketing")
    gate("stable across calls", S.stable_bucket("doc-a") == S.stable_bucket("doc-a"))
    gate("different keys differ", S.stable_bucket("doc-a") != S.stable_bucket("doc-b"))
    gate("bucket in range", 0 <= S.stable_bucket("x") < 100)
    gate("train share", S.bucket_split(0, [70, 15, 15]) == "train")
    gate("val edge", S.bucket_split(70, [70, 15, 15]) == "val")
    gate("test edge", S.bucket_split(85, [70, 15, 15]) == "test")
    gate("bad policy refused",
         raises(lambda: S.bucket_split(1, [50, 40, 20]), ValueError))

    print("splits")
    docs = ["d%d" % i for i in range(50)]
    assigned = S.assign(docs, [70, 15, 15])
    gate("every doc assigned once", set(assigned) == set(docs)
         and len(assigned) == len(docs))
    gate("values are known splits", set(assigned.values()) <= set(S.SPLITS))
    gate("deterministic", assigned == S.assign(docs, [70, 15, 15]))
    gate("all three splits populated", set(assigned.values()) == set(S.SPLITS),
         assigned)

    print("templates")
    gate("skeleton shared across values",
         S.template_key("What is adminer?") == S.template_key("What is 7zip?"))
    gate("digits normalised",
         S.template_key("how many files in 2024") == S.template_key("how many files in 1999"))
    gate("different shape differs",
         S.template_key("What is the install command?")
         != S.template_key("Who maintains this package?"))
    gate("empty question is a key", S.template_key("") == "")

    print("pair split rule")
    gate("test template wins over train doc",
         S.pair_split("train", "test") == "test")
    gate("val template wins over train doc",
         S.pair_split("train", "val") == "val")
    gate("test doc wins over val template",
         S.pair_split("test", "val") == "test")
    gate("train stays train", S.pair_split("train", "train") == "train")

    rows = [
        {"doc_id": "d0", "question": "What is the clock command?",
         "answer": "clock runs the timer"},
        {"doc_id": "d1", "question": "What is the tide command?",
         "answer": "tide prints the water level"},
    ]
    doc_splits = {"d0": "train", "d1": "test"}
    tmpl_splits = {S.template_key(r["question"]): "train" for r in rows}
    attached = S.split_pairs(rows, doc_splits, tmpl_splits)
    gate("doc split carried", [r["split"] for r in attached] == ["train", "test"],
         [r["split"] for r in attached])
    gate("unassigned document refused",
         raises(lambda: S.split_pairs(
             rows, {"d0": "train"}, tmpl_splits), KeyError))
    gate("unassigned template refused",
         raises(lambda: S.split_pairs(
             rows, doc_splits, {}), KeyError))

    print("leak index")
    leak = S.LeakIndex.from_lme(lme)
    gate("cases counted", leak.cases == len(SYNTH))
    gate("source digest recorded", len(leak.source_sha256) == 64)
    gate("exact question refused",
         "question_exact" in leak.check(SYNTH[0]["question"], "unrelated"))
    gate("exact answer refused",
         "answer_exact" in leak.check("unrelated", SYNTH[0]["answer"]))
    gate("case/space variant still exact",
         "question_exact" in leak.check("  " + SYNTH[0]["question"].upper(), "x"))
    gate("near question refused", "question_near" in leak.check(
        SYNTH[0]["question"] + " please", "unrelated"))
    gate("clean pair accepted",
         leak.check("Which shell setting disables the pager?",
                    "PAGER=cat in the profile") == [])
    gate("json form holds no text",
         "GPS" not in json.dumps(leak.to_json()))

    print("manifest")
    manifest = S.build_manifest(rows, lme)
    gate("rows counted", manifest["counts"]["rows"] == 2)
    gate("documents assigned", set(manifest["documents"]) == {"d0", "d1"})
    gate("templates assigned",
         set(manifest["templates"]) == {S.template_key(r["question"]) for r in rows})
    gate("digest present", len(manifest["digest"]) == 64)
    gate("verifies", S.verify_manifest(manifest) is manifest)
    gate("lme counts in manifest", manifest["lme"]["cases"] == len(SYNTH))
    gate("no question text in manifest",
         "clock command" not in json.dumps(manifest))
    gate("no answer text in manifest",
         "timer" not in json.dumps(manifest))

    tampered = json.loads(json.dumps(manifest))
    tampered["documents"]["d0"] = ("val" if manifest["documents"]["d0"] != "val" else "train")
    gate("edited manifest refused",
         raises(lambda: S.verify_manifest(tampered), ValueError))

    path = os.path.join(tmp, "manifest.json")
    S.write_manifest(path, manifest)
    gate("write/load round-trip", S.load_manifest(path)["digest"] == manifest["digest"])

    gate("LongMemEval-sourced rows refused",
         raises(lambda: S.build_manifest(
             [{"doc_id": "x", "question": "q", "answer": "a",
               "source": "longmemeval_oracle"}], lme), ValueError))
    gate("leaking row refuses the whole manifest",
         raises(lambda: S.build_manifest(
             [{"doc_id": "x", "question": SYNTH[0]["question"],
               "answer": "clean"}], lme), ValueError))

    print("cli")
    pairs = os.path.join(tmp, "pairs.jsonl")
    with open(pairs, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    out = os.path.join(tmp, "cli_manifest.json")
    gate("manifest command exits 0",
         S.main(["--pairs", pairs, "--lme", lme, "--out", out]) == 0)
    gate("manifest written", os.path.exists(out))
    dirty = os.path.join(tmp, "dirty.jsonl")
    with open(dirty, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"doc_id": "x", "question": SYNTH[1]["question"],
                                 "answer": "y"}) + "\n")
    gate("leak command exits 2",
         S.main(["--pairs", dirty, "--lme", lme, "--check-leak"]) == 2)
    gate("clean command exits 0",
         S.main(["--pairs", pairs, "--lme", lme, "--check-leak"]) == 0)

    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_splits gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
