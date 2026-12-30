import pytest

from training import guard, rust_fit


def test_no_training_without_the_rules(monkeypatch):
    monkeypatch.setattr(guard, "_HEAD", [])
    with pytest.raises(guard.RuleBroken):
        rust_fit.fit({}, [], encoder_lr=1.0, head_lr=1.0, steps=1)


def test_a_missing_gate_stops_the_training(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "GATE", tmp_path / "gone.py")
    with pytest.raises(FileNotFoundError):
        guard.start("h", [], [])
