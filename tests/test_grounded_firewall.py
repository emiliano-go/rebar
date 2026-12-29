import pytest

from organ.grounded.firewall import DiagnosticLeakError, assert_open_path, assert_open_source, is_diagnostic_path


def test_diagnostic_paths_are_blocked():
    assert is_diagnostic_path('/data/agent-work/bigloop-eval/bible/v13/stages.jsonl')
    assert is_diagnostic_path('/data/agent-work/grounded_training/squad_v2_eval_rows.jsonl')
    with pytest.raises(DiagnosticLeakError):
        assert_open_path('/data/agent-work/bigloop-eval/bible/v13/stages.jsonl')
    with pytest.raises(DiagnosticLeakError):
        assert_open_source('squad_v2')
    assert_open_path('/data/agent-work/grounded_training/open_data_v2.jsonl')
    assert_open_source('synthetic')
