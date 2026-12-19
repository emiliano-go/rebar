"""Hermetic gates for training/reader_student.py.

The parity fixtures here are duplicated in organ-rs/src/reader.rs: the same
strings must tokenise to the same tokens and the same FNV-1a values. That is
the contract that makes the exported weights score identically in Rust, so it
is checked on both sides rather than assumed.

Torch is optional: without it the training gates are skipped with a SKIP line,
the rest still run.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

BIN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    os.path.dirname(HERE), "organ-rs", "target", "release", "rebar-organ")

import reader_student as ST  # noqa: E402

FAILS = []

#: Shared with the Rust unit test. Do not edit one side alone.
TOKEN_FIXTURES = [
    ("Hello, World!", ["hello", "world"]),
    ("a bb _cc 123", ["bb", "_cc", "123"]),
    ("Tide_clock v2", ["tide_clock", "v2"]),
]
HASH_FIXTURES = [
    ("", 0xCBF29CE484222325),
    ("a", 0xAF63DC4C8601EC8C),
    ("foobar", 0x85944171F73967E8),
]


def gate(name, ok, detail=None):
    print("  %-68s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def main():
    print("tokenizer parity")
    for text, expected in TOKEN_FIXTURES:
        gate("tokenize %r" % text, ST.tokenize(text) == expected,
             ST.tokenize(text))
    gate("single characters are dropped", ST.tokenize("a b c") == [])
    gate("cap is enforced", len(ST.tokenize(" ".join(str(i) for i in range(100))))
         == ST.TOKEN_CAP)

    print("hash parity")
    for text, expected in HASH_FIXTURES:
        gate("fnv1a %r" % text, ST.fnv1a(text) == expected, hex(ST.fnv1a(text)))
    gate("str and bytes agree", ST.fnv1a("abc") == ST.fnv1a(b"abc"))
    hq, hd = ST.fnv1a("tide"), ST.fnv1a("clock")
    want = (((hq * ST.FNV_PRIME) & 0xFFFFFFFFFFFFFFFF) ^ hd) % ST.I_BUCKETS
    gate("interaction index matches the formula",
         ST.interaction_index(hq, hd) == want)
    gate("interaction index is bounded",
         0 <= ST.interaction_index(hq, hd) < ST.I_BUCKETS)
    gate("token bucket is bounded",
         0 <= ST.token_bucket("tide", ST.Q_BUCKETS) < ST.Q_BUCKETS)
    enc = ST.encode("tide clock", ST.Q_BUCKETS)
    gate("encode carries tokens, hashes and buckets",
         enc["tokens"] == ["tide", "clock"]
         and len(enc["hashes"]) == 2 and len(enc["buckets"]) == 2)

    print("size")
    gate("student is under the 3M cap", ST.params() <= ST.PARAM_CAP,
         ST.params())
    gate("student is at least a million parameters", ST.params() >= 1_000_000,
         ST.params())
    gate("spec is serialisable", ST.spec_dict()["feature_spec"] == ST.FEATURE_SPEC)

    print("export")
    try:
        import numpy as np
    except ImportError:
        print("SKIP: numpy not available")
        return finish()
    rng = np.random.default_rng(3)
    weights = {
        "q_emb": rng.normal(size=(ST.Q_BUCKETS, ST.DIM)).astype(np.float32),
        "d_emb": rng.normal(size=(ST.D_BUCKETS, ST.DIM)).astype(np.float32),
        "i_w": rng.normal(size=(ST.I_BUCKETS,)).astype(np.float32),
        "bias": np.zeros(1, dtype=np.float32),
    }
    tmp = tempfile.mkdtemp(prefix="reader_student_test_")
    path = os.path.join(tmp, "model.bin")
    ST.export_model(path, weights)
    header, back = ST.read_export(path)
    gate("magic and header round-trip", header["feature_spec"] == ST.FEATURE_SPEC)
    gate("header records the parameter count", header["params"] == ST.params())
    gate("weights round-trip",
         len(back["q_emb"]) == ST.Q_BUCKETS * ST.DIM
         and len(back["i_w"]) == ST.I_BUCKETS and len(back["bias"]) == 1)
    gate("export is deterministic bytes",
         open(path, "rb").read() == open(ST.export_model(
             os.path.join(tmp, "again.bin"), weights), "rb").read())
    score = ST.score_numpy(header, back, "what is a tide clock",
                           "a tide clock shows the water level")
    gate("reference score is finite", score == score and abs(score) < 1e6, score)
    gate("reference score is deterministic", score == ST.score_numpy(
        header, back, "what is a tide clock", "a tide clock shows the water level"))
    if os.path.exists(BIN):
        proc = subprocess.run(
            [BIN, "reader-score", "--model", path,
             "--query", "what is a tide clock",
             "--doc-text", "a tide clock shows the water level"],
            capture_output=True, text=True)
        if proc.returncode == 0:
            rust_score = json.loads(proc.stdout)["score"]
            gate("Rust score matches the Python reference",
                 abs(rust_score - score) < 1e-4, (rust_score, score))
        else:
            gate("Rust reader-score runs", False, proc.stderr[-300:])
    else:
        print("SKIP: rebar-organ binary not built")
    gate("oversized spec refused", raises(lambda: ST.export_model(
        os.path.join(tmp, "big.bin"), weights, {"i_buckets": 4_000_000})))
    gate("wrong-shaped weights refused", raises(lambda: ST.export_model(
        os.path.join(tmp, "bad.bin"), dict(weights, bias=np.zeros(2, np.float32)))))

    print("training")
    if not ST.torch_available():
        print("SKIP: torch not available")
        return finish()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    import numpy as np
    warm = ST.build_model()
    rng = np.random.default_rng(5)
    tokens = ["tide", "clock", "water", "compost"]
    vectors = rng.normal(size=(len(tokens), 40)).astype(np.float32)
    ST.warm_start(warm, tokens, vectors)
    bucket = ST.fnv1a("tide") % ST.Q_BUCKETS
    other = ST.fnv1a("compost") % ST.Q_BUCKETS
    qw = warm.q_emb.weight.detach().cpu().numpy()
    gate("warm start fills a touched bucket", abs(qw[bucket]).sum() > 0)
    gate("warm start leaves an untouched bucket at zero",
         abs(qw[(other + 1) % ST.Q_BUCKETS]).sum() == 0
         or (other + 1) % ST.Q_BUCKETS in {ST.fnv1a("clock") % ST.Q_BUCKETS,
                                          other})
    gate("warm start is deterministic", np.allclose(
        qw, ST.warm_start(ST.build_model(), tokens, vectors).q_emb.weight
        .detach().cpu().numpy()))
    gate("warm start refuses unpaired inputs", raises(
        lambda: ST.warm_start(ST.build_model(), tokens, vectors[:2])))

    groups = [{"question": "what is a tide clock",
               "docs": ["a tide clock shows the water level twice a day",
                        "turn the compost heap every week",
                        "the moon drives the tide"],
               "scores": [4.0, -2.0, 0.5]} for _ in range(8)]
    model, losses = ST.train_student(groups, epochs=3, device=device, log=None)
    gate("loss is finite", all(x == x for x in losses), losses)
    gate("loss decreases", losses[-1] < losses[0], losses)
    scorer = lambda row: [
        float(model(**ST.collate([{
            "question_buckets": ST.encode(row["question"], ST.Q_BUCKETS)["buckets"],
            "question_hashes": ST.encode(row["question"], ST.Q_BUCKETS)["hashes"],
            "doc_buckets": ST.encode(text, ST.D_BUCKETS)["buckets"],
            "doc_hashes": ST.encode(text, ST.D_BUCKETS)["hashes"],
        }], device=device))[0])
        for text in groups[0]["docs"]]
    scores = scorer(groups[0])
    gate("distilled student puts the positive first", scores[0] == max(scores),
         scores)
    return finish()


def raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def finish():
    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_student gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
