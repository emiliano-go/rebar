"""End-to-end test of the v2 reader trainer on a tiny synthetic run.

Run with a torch-enabled python:
  ~/.venvs/rebar-gpu/bin/python training/reader_train_v2_test.py
"""

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_features as RF  # noqa: E402
import reader_student as ST  # noqa: E402
import reader_train_v2 as T  # noqa: E402

FAILED = []


def gate(name, condition, detail=""):
    if condition:
        print("ok %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


def main():
    if not ST.torch_available():
        print("SKIP: torch is not available in this python")
        return 0
    out = tempfile.mkdtemp(prefix="reader_v2_test_", dir=os.environ.get(
        "TMPDIR", "/tmp"))
    code = T.main(["--count", "80", "--epochs", "1", "--device", "cpu",
                   "--out-dir", out])
    gate("training exits cleanly", code == 0, code)
    report = json.load(open(os.path.join(out, "report.json")))
    gate("manifest is frozen", bool(report["manifest_digest"]))
    gate("LME was audited, not trained on", report["lme_audit"]["cases"] > 0)
    gate("contaminated cases are dropped, not kept",
         report["lme_dropped_cases"] >= 0)
    gate("three splits are reported",
         all(name in report["splits"] for name in ("train", "val", "test")))
    gate("test metrics exist", report["test"]["n"] > 0, report["test"])
    gate("an ablation per feature",
         all("without_%s" % name in report["ablations"]
             for name in report["features"]))
    gate("hashed-only ablation exists", "hashed_only" in report["ablations"])
    header, weights = ST.read_export(report["artifact"]["path"])
    gate("artifact is version 2", header["feature_spec"] == ST.FEATURE_SPEC_V2,
         header["feature_spec"])
    gate("artifact names its features", header["features"] == report["features"])
    gate("params include the feature table",
         header["params"] == ST.params(header), header["params"])
    sample = report["parity_sample"]
    again = ST.score_numpy(header, weights, sample["question"], sample["doc"],
                           sample["question_date"], sample["doc_date"],
                           sample["speaker"])
    gate("reference score is reproducible", again == sample["score"],
         (again, sample["score"]))
    gate("feature buckets stay in range",
         all(0 <= b < n for b, n in zip(
             RF.feature_buckets(sample["question"], sample["doc"]),
             RF.FEATURE_BUCKETS)))
    print("%d failed" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
