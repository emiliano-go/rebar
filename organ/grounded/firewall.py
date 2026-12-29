"""Diagnostic firewall for grounded-QA training and model selection.

Open training/calibration paths must not point at Bible or SQuAD diagnostics.
Diagnostic runs may read these paths only after a candidate is frozen.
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


def is_diagnostic_path(path: str | Path) -> bool:
    text = str(path).replace("\\", "/").lower()
    return any(marker in text for marker in _DIAGNOSTIC_MARKERS)


def assert_open_path(path: str | Path, purpose: str = "training") -> Path:
    p = Path(path)
    if is_diagnostic_path(p):
        raise DiagnosticLeakError(
            f"{purpose} may not use diagnostic path {p}; "
            "Bible/SQuAD are read-only post-freeze diagnostics")
    return p


def assert_open_source(source: str | None, purpose: str = "training") -> None:
    if not source:
        return
    text = str(source).lower()
    if text in {"bible", "squad", "squad_v2"} or "bible" in text or "squad" in text:
        raise DiagnosticLeakError(
            f"{purpose} row source {source!r} is diagnostic, not open data")
