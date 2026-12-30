import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import eval_guard


@pytest.fixture(autouse=True)
def _clear_bfcl_cache():
    eval_guard.clear_bfcl_cache()
    yield
    eval_guard.clear_bfcl_cache()


def test_committed_manifest_is_used_without_reading_bfcl(monkeypatch):
    manifest = ROOT / "training" / "bfcl_eval_firewall.json"
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(raw["names"]) > 1000
    assert len(raw["schema_hashes"]) > 1000

    real_open = open

    def guarded_open(file, *args, **kwargs):
        text = str(file)
        if text != str(manifest) and (
                "/data/bfcl" in text or "bfcl_eval/data" in text
                or "savant" in text):
            raise AssertionError("training firewall opened a benchmark path: %s" % text)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)
    names = eval_guard.bfcl_eval_function_names()
    hashes = eval_guard.bfcl_schema_hashes()
    assert len(names) == len(raw["names"])
    assert len(hashes) == len(raw["schema_hashes"])


def test_refuse_benchmark_and_savant_paths(tmp_path):
    for bad in (
            "/data/bfcl_v3/BFCL_v3_simple.json",
            "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
            "/data/agent-work/tmp/savant_fc_10k/live_multiple.jsonl"):
        with pytest.raises(SystemExit):
            eval_guard.refuse_benchmark(bad)
    ok = tmp_path / "open_rows.jsonl"
    assert eval_guard.refuse_benchmark(ok) == ok


def test_schema_overlap_is_rejected_against_explicit_bfcl_root(tmp_path):
    bfcl = tmp_path / "bfcl_eval" / "data"
    bfcl.mkdir(parents=True)
    fn = {
        "name": "get_weather",
        "description": "Look up weather.",
        "parameters": {"type": "dict", "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    }
    (bfcl / "BFCL_v3_simple.json").write_text(
        json.dumps([{"id": "exact_overlap_probe", "function": [fn]}]) + "\n",
        encoding="utf-8")
    row = {"query": "weather in Paris", "functions": [fn],
           "calls": [{"name": "get_weather", "args": {"city": "Paris"}}]}
    assert eval_guard.row_benchmark_schemas([row], data=str(bfcl))
    with pytest.raises(ValueError):
        eval_guard.assert_no_benchmark_overlap([row], data=str(bfcl))
    other = {**row, "functions": [{**fn, "description": "Different tool."}]}
    assert not eval_guard.row_benchmark_schemas([other], data=str(bfcl))


def test_xlam_row_matching_bfcl_v3_is_dropped(tmp_path):
    from training.understand import call_data

    bfcl = tmp_path / "bfcl"
    bfcl.mkdir()
    fn = {
        "name": "calculate_triangle_area",
        "description": "Calculate the area of a triangle.",
        "parameters": {"type": "dict", "properties": {
            "base": {"type": "integer"}, "height": {"type": "integer"}},
            "required": ["base", "height"]},
    }
    instance = {
        "id": "simple_0",
        "question": [[{"role": "user",
                       "content": "Find the area of a triangle with a base of 10 units and height of 5 units."}]],
        "function": [fn],
    }
    (bfcl / "BFCL_v3_simple.json").write_text(
        json.dumps(instance) + "\n", encoding="utf-8")
    questions, names = call_data.benchmark_marks(str(bfcl))
    row = {
        "query": "Find the area of a triangle with a base of 10 units and height of 5 units.",
        "answers": json.dumps([{"name": "calculate_triangle_area"}]),
    }
    assert call_data.row_is_benchmark(row, questions, names)
    other = {
        "query": "Book a table for two.",
        "answers": json.dumps([{"name": "book_table"}]),
    }
    assert not call_data.row_is_benchmark(other, questions, names)


def test_reasoner_generator_emits_disjoint_calibration_split(tmp_path):
    out = tmp_path / "reasoner"
    manifest = tmp_path / "manifest.json"
    subprocess.run(
        [sys.executable, str(ROOT / "training/reasoner/gen_data.py"),
         "--out", str(out), "--manifest", str(manifest),
         "--n-extract", "200", "--n-plan", "120"],
        cwd=ROOT, check=True, capture_output=True, text=True)

    def keys(path):
        return {json.dumps(json.loads(line), sort_keys=True)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()}

    for kind in ("extract", "plan"):
        cal = out / ("%s_cal_word.jsonl" % kind)
        assert cal.is_file() and keys(cal)
        cal_keys = keys(cal)
        for subset in ("fam", "word", "both"):
            test_path = out / ("%s_test_%s.jsonl" % (kind, subset))
            assert not (cal_keys & keys(test_path))
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    assert "extract_cal_word" in meta["outputs"]
    assert "plan_cal_word" in meta["outputs"]


def test_reasoner_scripts_never_slice_test_sets_for_calibration():
    for rel in ("training/reasoner/train.py",):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "[0::2]" not in text and "[1::2]" not in text
        assert "cal_word" in text


def test_training_scripts_have_no_silent_bfcl_eval_default():
    offenders = []
    for path in sorted((ROOT / "training").glob("*.py")):
        if path.name.startswith("eval_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
                continue
            args = [a.value if isinstance(a, ast.Constant) else None for a in node.args]
            if "--eval-data" not in args:
                continue
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    if isinstance(kw.value.value, str) and (
                            "bfcl" in kw.value.value.lower()
                            or kw.value.value.startswith("/data/")):
                        offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_training_provenance_marks_savant_and_checkpoints_quarantined():
    provenance = json.loads(
        (ROOT / "docs/training/provenance.json").read_text(encoding="utf-8"))
    assert provenance["firewall_manifest"] == "training/bfcl_eval_firewall.json"
    assert (ROOT / provenance["firewall_manifest"]).is_file()
    assert provenance["datasets"]["savant_fc_10k"]["status"] == "quarantined"
    for name in ("method_select", "function_planner", "value_completion", "mt_planner"):
        assert provenance["checkpoints"][name]["status"] == "contaminated_pending_retrain"
    assert provenance["checkpoints"]["reasoner_heads"]["status"] == "calibrated_on_separate_split"
