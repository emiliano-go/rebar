"""Rebar environment, binary, and model health check (`make doctor`)."""
from __future__ import annotations

import pathlib
import shutil
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _check(label: str, ok: bool, detail: str, fix: str = "") -> bool:
    tag = "OK  " if ok else "MISS"
    print(f"[{tag}] {label}: {detail}")
    if not ok and fix:
        print(f"       -> fix: {fix}")
    return ok


def main() -> int:
    print("=== Rebar Doctor ===")
    checks: list[bool] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(
        _check(
            "Python >= 3.11",
            py_ok,
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "Install Python 3.11+ and run `uv sync`",
        )
    )

    uv_path = shutil.which("uv")
    checks.append(
        _check(
            "uv",
            bool(uv_path),
            uv_path or "not found",
            "curl -LsSf https://astral.sh/uv/install.sh | sh",
        )
    )

    cargo_path = shutil.which("cargo")
    checks.append(
        _check(
            "Rust cargo",
            bool(cargo_path),
            cargo_path or "not found",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh",
        )
    )

    def _find_native_lib(crate: str) -> pathlib.Path | None:
        rel = REPO_ROOT / crate / "target/release"
        if not rel.is_dir():
            return None
        for ext in ("*.so", "*.dylib", "*.dll"):
            matches = sorted(rel.glob(ext))
            if matches:
                return matches[0]
        return None

    decoder_lib = _find_native_lib("decoder-rs")
    checks.append(
        _check(
            "decoder-rs release",
            decoder_lib is not None,
            str(decoder_lib) if decoder_lib else "not built",
            "make build-rust",
        )
    )

    organ_lib = _find_native_lib("organ-rs")
    checks.append(
        _check(
            "organ-rs release",
            organ_lib is not None,
            str(organ_lib) if organ_lib else "not built",
            "make build-rust",
        )
    )

    cq3 = REPO_ROOT / "models/writer_350m/writer_350m_cq3.rbcq"
    checks.append(
        _check(
            "350M CQ3 writer",
            cq3.exists(),
            f"{cq3.stat().st_size / (1024 * 1024):.1f} MiB" if cq3.exists() else "missing",
            "Place writer_350m_cq3.rbcq under models/writer_350m/",
        )
    )

    support = REPO_ROOT / "models/support_heads/support_heads.pt"
    checks.append(
        _check(
            "Support heads",
            support.exists(),
            f"{support.stat().st_size / 1024:.1f} KiB" if support.exists() else "missing",
            "Train or copy models/support_heads/support_heads.pt",
        )
    )

    passed = sum(1 for c in checks if c)
    print(f"\nSummary: {passed}/{len(checks)} checks passed.")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
