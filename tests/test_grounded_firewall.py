import pytest

from training.firewall import (
    DiagnosticLeakError,
    assert_open_path,
    assert_open_row,
    assert_open_source,
    is_diagnostic_path,
)


def test_diagnostic_paths_are_blocked():
    assert is_diagnostic_path('/data/agent-work/bigloop-eval/bible/v13/stages.jsonl')
    assert is_diagnostic_path('/data/agent-work/grounded_training/squad_v2_eval_rows.jsonl')
    with pytest.raises(DiagnosticLeakError):
        assert_open_path('/data/agent-work/bigloop-eval/bible/v13/stages.jsonl')
    with pytest.raises(DiagnosticLeakError):
        assert_open_source('squad_v2')
    assert_open_path('/data/agent-work/grounded_training/open_data_v2.jsonl')
    assert_open_source('synthetic')


def test_symlink_to_diagnostic_path_is_blocked(tmp_path):
    target = tmp_path / "squad_v2_eval_features.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    link = tmp_path / "open_grounded_features.jsonl"
    link.symlink_to(target)
    assert is_diagnostic_path(link)
    with pytest.raises(DiagnosticLeakError):
        assert_open_path(link, "training")


def test_benchmark_source_and_domain_rows_are_blocked():
    for row in (
            {"source": "squad_v2", "domain": "open"},
            {"source": "synthetic", "domain": "bible_qa"},
            {"source": "synthetic", "domain": "bfcl_eval"}):
        with pytest.raises(DiagnosticLeakError):
            assert_open_row(row, "training")
    assert_open_row({"source": "synthetic", "domain": "manual"}, "training")
