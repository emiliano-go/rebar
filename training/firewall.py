"""Firewall for grounded-QA training, calibration, and model selection.

Open training/calibration paths and rows must not point at or contain
benchmark/diagnostic data.  Paths are checked both as given and after
resolving symlinks, so an alias cannot hide a diagnostic source.
"""
from __future__ import annotations

from pathlib import Path


class DiagnosticLeakError(ValueError):
    pass


_DIAGNOSTIC_MARKERS = (
    "bigloop-eval/bible",
    "/bible/",
    "squad_v2_eval",
    "squad_eval",
    "/squad/",
)
_BENCHMARK_MARKERS = (
    "bfcl", "longmemeval", "long_memeval", "locomo", "gaia",
    "hotpot", "hotpotqa", "snips", "savant",
)
_LEAK_MARKERS = _DIAGNOSTIC_MARKERS + _BENCHMARK_MARKERS
_ROW_MARKERS = ("bible", "squad", "squad_v2") + _BENCHMARK_MARKERS


def _normalized(value) -> str:
    return str(value).replace("\\", "/").lower()


def is_diagnostic_path(path: str | Path) -> bool:
    text = _normalized(path)
    try:
        resolved = _normalized(Path(path).resolve())
    except (OSError, RuntimeError):
        resolved = text
    return any(marker in text or marker in resolved for marker in _LEAK_MARKERS)


def assert_open_path(path: str | Path, purpose: str = "training") -> Path:
    p = Path(path)
    if is_diagnostic_path(p):
        raise DiagnosticLeakError(
            f"{purpose} may not use diagnostic or benchmark path {p}; "
            "Bible/SQuAD/BFCL and other benchmarks are read-only diagnostics")
    return p


def assert_open_source(source: str | None, purpose: str = "training") -> None:
    if not source:
        return
    text = str(source).lower()
    if text in {"bible", "squad", "squad_v2"} or "bible" in text or "squad" in text:
        raise DiagnosticLeakError(
            f"{purpose} row source {source!r} is diagnostic, not open data")


def assert_open_row(row: dict, purpose: str = "training") -> None:
    """Reject a training/eval row carrying diagnostic or benchmark provenance."""
    if not isinstance(row, dict):
        raise DiagnosticLeakError(f"{purpose} row is not a mapping")
    assert_open_source(row.get("source"), purpose)
    for field in ("domain", "dataset", "benchmark", "suite"):
        value = str(row.get(field) or "").lower()
        for marker in _ROW_MARKERS:
            if marker in value:
                raise DiagnosticLeakError(
                    f"{purpose} row {field} {row.get(field)!r} is diagnostic "
                    f"or benchmark data, not open data")
