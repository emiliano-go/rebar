# Proven in proofs/RebarWriter.lean
"""Workspace Toolchain Probe + Tiny Toolchain Engram.

Detects the active workspace language, package manager, and test runner from
manifests and available binaries, respects ``UserProfileStore`` overrides, and
resolves install/test commands from a compact data-driven ``ToolchainEngram``
for execution via a connected shell MCP.
"""

from __future__ import annotations

import json
import pathlib
import shutil
from dataclasses import dataclass
from typing import Any, Sequence

from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


@dataclass(frozen=True)
class ToolchainSpec:
    """One data-driven entry in the Toolchain Engram."""

    pkg_mgr: str
    language: str
    install_cmd: str
    init_cmd: str
    test_cmd: str
    dep_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolchainProfile:
    """Detected (or user-overridden) toolchain for a workspace."""

    language: str
    pkg_mgr: str
    test_runner: str
    manifest: str
    available_bins: tuple[str, ...]
    source: str = "workspace_probe"


_DEFAULT_TOOLCHAINS: tuple[ToolchainSpec, ...] = (
    ToolchainSpec("uv", "python", "uv add {pkg}", "uv init", "uv run pytest", (".venv",)),
    ToolchainSpec("pip", "python", "pip install {pkg}", "python -m venv .venv", "pytest", (".venv",)),
    ToolchainSpec("cargo", "rust", "cargo add {pkg}", "cargo init", "cargo test", ("target",)),
    ToolchainSpec("pnpm", "javascript", "pnpm add {pkg}", "pnpm init", "pnpm test", ("node_modules",)),
    ToolchainSpec("yarn", "javascript", "yarn add {pkg}", "yarn init -y", "yarn test", ("node_modules",)),
    ToolchainSpec("npm", "javascript", "npm install {pkg}", "npm init -y", "npm test", ("node_modules",)),
    ToolchainSpec("go", "go", "go get {pkg}", "go mod init app", "go test ./...", ()),
)


class ToolchainEngram:
    """Compact JSONL-backed registry mapping package managers to command templates."""

    def __init__(self, specs: Sequence[ToolchainSpec] = _DEFAULT_TOOLCHAINS) -> None:
        self.specs: dict[str, ToolchainSpec] = {s.pkg_mgr: s for s in specs}

    def register(self, spec: ToolchainSpec) -> None:
        self.specs[spec.pkg_mgr.lower()] = spec

    def get(self, pkg_mgr: str) -> ToolchainSpec | None:
        return self.specs.get(pkg_mgr.strip().lower())

    def resolve_install_command(self, pkg_mgr: str, package: str) -> str:
        spec = self.get(pkg_mgr)
        if spec is None:
            raise KeyError(f"Unknown package manager in ToolchainEngram: {pkg_mgr}")
        return spec.install_cmd.format(pkg=package.strip())

    def resolve_test_command(self, pkg_mgr: str) -> str:
        spec = self.get(pkg_mgr)
        if spec is None:
            raise KeyError(f"Unknown package manager in ToolchainEngram: {pkg_mgr}")
        return spec.test_cmd

    def save(self, path: pathlib.Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for s in self.specs.values():
                f.write(
                    json.dumps(
                        {
                            "pkg_mgr": s.pkg_mgr,
                            "language": s.language,
                            "install_cmd": s.install_cmd,
                            "init_cmd": s.init_cmd,
                            "test_cmd": s.test_cmd,
                            "dep_dirs": list(s.dep_dirs),
                        }
                    )
                    + "\n"
                )
        return path.stat().st_size

    @classmethod
    def load(cls, path: pathlib.Path) -> "ToolchainEngram":
        specs: list[ToolchainSpec] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            specs.append(
                ToolchainSpec(
                    pkg_mgr=row["pkg_mgr"],
                    language=row["language"],
                    install_cmd=row["install_cmd"],
                    init_cmd=row["init_cmd"],
                    test_cmd=row["test_cmd"],
                    dep_dirs=tuple(row.get("dep_dirs", ())),
                )
            )
        return cls(specs)


def _detect_bins(engram: ToolchainEngram, override_bins: Sequence[str] | None) -> tuple[str, ...]:
    if override_bins is not None:
        return tuple(sorted({b.strip().lower() for b in override_bins if b.strip()}))
    found = [name for name in engram.specs if shutil.which(name) is not None]
    return tuple(sorted(found))


def _user_override_pkg_mgr(profile: UserProfileStore | None, engram: ToolchainEngram) -> str | None:
    if profile is None:
        return None
    for key in ("constraint:pkg_mgr", "constraint:python_pkg_mgr", "pkg_mgr"):
        pref = profile.prefs.get(key)
        if pref and pref.active:
            val = pref.value.strip().lower()
            if val in engram.specs:
                return val
            for mgr in engram.specs:
                if mgr in val.split():
                    return mgr
    return None


def probe_workspace_toolchain(
    root: str | pathlib.Path,
    graph: TurnGraph,
    *,
    engram: ToolchainEngram | None = None,
    profile: UserProfileStore | None = None,
    available_bins: Sequence[str] | None = None,
    for_: str = "",
    move: str = "toolchain_probe",
) -> tuple[ToolchainProfile, str]:
    """Deterministically detect the workspace toolchain and commit it to ``TurnGraph``."""
    eng = engram or ToolchainEngram()
    root_path = pathlib.Path(root)
    bins = _detect_bins(eng, available_bins)
    bin_set = set(bins)

    manifest = ""
    language = "generic"
    pkg_mgr = ""

    if (root_path / "Cargo.toml").exists():
        manifest, language, pkg_mgr = "Cargo.toml", "rust", "cargo"
    elif (root_path / "pyproject.toml").exists() or (root_path / "requirements.txt").exists():
        manifest = "pyproject.toml" if (root_path / "pyproject.toml").exists() else "requirements.txt"
        language = "python"
        pkg_mgr = "uv" if "uv" in bin_set else "pip"
    elif (root_path / "package.json").exists():
        manifest, language = "package.json", "javascript"
        if (root_path / "pnpm-lock.yaml").exists() or "pnpm" in bin_set:
            pkg_mgr = "pnpm"
        elif (root_path / "yarn.lock").exists() or "yarn" in bin_set:
            pkg_mgr = "yarn"
        else:
            pkg_mgr = "npm"
    elif (root_path / "go.mod").exists():
        manifest, language, pkg_mgr = "go.mod", "go", "go"
    elif bins:
        pkg_mgr = bins[0]
        spec = eng.get(pkg_mgr)
        language = spec.language if spec else "generic"

    source = "workspace_probe"
    override = _user_override_pkg_mgr(profile, eng)
    if override is not None:
        pkg_mgr = override
        spec = eng.get(pkg_mgr)
        if spec:
            language = spec.language
        source = "user_override"

    spec = eng.get(pkg_mgr) if pkg_mgr else None
    test_runner = spec.test_cmd if spec else ""

    tc = ToolchainProfile(
        language=language,
        pkg_mgr=pkg_mgr,
        test_runner=test_runner,
        manifest=manifest,
        available_bins=bins,
        source=source,
    )
    nid = graph.add(
        "evidence",
        {
            "subtype": "toolchain",
            "language": tc.language,
            "pkg_mgr": tc.pkg_mgr,
            "test_runner": tc.test_runner,
            "manifest": tc.manifest,
            "available_bins": list(tc.available_bins),
            "source": tc.source,
        },
        move=move,
        for_=for_,
    )
    return tc, nid


def plan_missing_dependency(
    package: str,
    toolchain: ToolchainProfile,
    graph: TurnGraph,
    *,
    engram: ToolchainEngram | None = None,
    for_: str = "",
    move: str = "toolchain_probe",
) -> tuple[str, str]:
    """Resolve the exact install command for a missing dependency and commit to ``TurnGraph``."""
    eng = engram or ToolchainEngram()
    cmd = eng.resolve_install_command(toolchain.pkg_mgr, package)
    nid = graph.add(
        "evidence",
        {
            "subtype": "dependency_plan",
            "package": package.strip(),
            "pkg_mgr": toolchain.pkg_mgr,
            "language": toolchain.language,
            "command": cmd,
        },
        move=move,
        for_=for_,
    )
    return cmd, nid
