#!/usr/bin/env python3
"""Build and verify `.rebarpack` (.tar.gz) artifact bundles with SHA-256 manifests."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROOFS_DIR = REPO_ROOT / "proofs"
PACK_FORMAT = "rebarpack"
PACK_VERSION = "0.1.0"
MANIFEST_NAME = "manifest.json"
CHUNK_SIZE = 65536


def _sha256_file(path: Path) -> tuple[str, int]:
    """Return (hex_sha256, size_bytes) for a file on disk."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _sha256_stream(stream: io.BufferedReader | Any) -> tuple[str, int]:
    """Return (hex_sha256, size_bytes) for a binary stream."""
    h = hashlib.sha256()
    size = 0
    while chunk := stream.read(CHUNK_SIZE):
        h.update(chunk)
        size += len(chunk)
    return h.hexdigest(), size


def _collect_proof_hashes(proofs_dir: Path) -> dict[str, dict[str, Any]]:
    """Hash all Lean proof files (`*.lean`) in `proofs_dir`."""
    proofs: dict[str, dict[str, Any]] = {}
    if not proofs_dir.is_dir():
        return proofs
    for lean_file in sorted(proofs_dir.glob("*.lean")):
        if lean_file.is_file():
            digest, size = _sha256_file(lean_file)
            proofs[lean_file.name] = {
                "sha256": digest,
                "size": size,
            }
    return proofs


def build_pack(
    out_path: Path,
    writer_path: Path,
    vocab_path: Path,
    extra_paths: list[Path] | None = None,
    proofs_dir: Path = DEFAULT_PROOFS_DIR,
    version: str = PACK_VERSION,
) -> dict[str, Any]:
    """Package writer, vocab, and optional extra files into a `.rebarpack` archive."""
    extra_paths = extra_paths or []

    inputs: list[tuple[str, Path, str]] = [
        ("writer", writer_path, f"artifacts/writer/{writer_path.name}"),
        ("vocab", vocab_path, f"artifacts/vocab/{vocab_path.name}"),
    ]

    used_arcnames = {arcname for _, _, arcname in inputs}
    for idx, extra in enumerate(extra_paths):
        arcname = f"artifacts/extra/{extra.name}"
        if arcname in used_arcnames:
            arcname = f"artifacts/extra/{idx}_{extra.name}"
        used_arcnames.add(arcname)
        inputs.append(("extra", extra, arcname))

    for role, path, _ in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {role} artifact: {path}")

    files_manifest: dict[str, dict[str, Any]] = {}
    for role, path, arcname in inputs:
        digest, size = _sha256_file(path)
        files_manifest[arcname] = {
            "role": role,
            "sha256": digest,
            "size": size,
        }

    manifest: dict[str, Any] = {
        "format": PACK_FORMAT,
        "version": version,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_manifest,
        "proofs": _collect_proof_hashes(proofs_dir),
    }

    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tar:
        info = tarfile.TarInfo(name=MANIFEST_NAME)
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))

        for _, path, arcname in inputs:
            tar.add(path, arcname=arcname, recursive=False)

    return manifest


def verify_pack(pack_path: Path) -> tuple[bool, list[str]]:
    """Verify every file in a `.rebarpack` archive against its embedded `manifest.json`."""
    errors: list[str] = []
    if not pack_path.is_file():
        return False, [f"Pack file not found: {pack_path}"]

    try:
        with tarfile.open(pack_path, "r:gz") as tar:
            members = {m.name: m for m in tar.getmembers() if m.isfile()}
            if MANIFEST_NAME not in members:
                return False, [f"Missing {MANIFEST_NAME} in archive"]

            manifest_fh = tar.extractfile(members[MANIFEST_NAME])
            if manifest_fh is None:
                return False, [f"Unable to read {MANIFEST_NAME} from archive"]
            try:
                manifest = json.loads(manifest_fh.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return False, [f"Invalid {MANIFEST_NAME}: {exc}"]

            files_manifest = manifest.get("files")
            if not isinstance(files_manifest, dict):
                return False, [f"Malformed {MANIFEST_NAME}: 'files' must be an object"]

            expected_names = set(files_manifest.keys())
            actual_names = set(members.keys()) - {MANIFEST_NAME}

            for missing in sorted(expected_names - actual_names):
                errors.append(f"Missing file in archive: {missing}")

            for unexpected in sorted(actual_names - expected_names):
                errors.append(f"Unexpected file in archive: {unexpected}")

            for name in sorted(expected_names & actual_names):
                entry = files_manifest[name]
                expected_sha = entry.get("sha256")
                expected_size = entry.get("size")

                fh = tar.extractfile(members[name])
                if fh is None:
                    errors.append(f"Unable to extract file: {name}")
                    continue

                actual_sha, actual_size = _sha256_stream(fh)
                if expected_size is not None and actual_size != expected_size:
                    errors.append(
                        f"Size mismatch for {name}: expected {expected_size}, got {actual_size}"
                    )
                if actual_sha != expected_sha:
                    errors.append(
                        f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual_sha}"
                    )
    except (tarfile.TarError, OSError) as exc:
        return False, [f"Failed to read archive {pack_path}: {exc}"]

    return len(errors) == 0, errors


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_rebarpack.py",
        description="Build and verify .rebarpack (.tar.gz) model artifact bundles.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build a .rebarpack archive with manifest.json")
    p_build.add_argument("--out", required=True, type=Path, help="Output .rebarpack path")
    p_build.add_argument("--writer", required=True, type=Path, help="Writer model artifact path")
    p_build.add_argument("--vocab", required=True, type=Path, help="Vocab artifact path")
    p_build.add_argument(
        "--extra",
        action="append",
        default=[],
        type=Path,
        help="Optional extra artifact path (repeatable)",
    )
    p_build.add_argument(
        "--proofs-dir",
        default=DEFAULT_PROOFS_DIR,
        type=Path,
        help="Directory containing Lean proofs (*.lean)",
    )
    p_build.add_argument(
        "--version",
        default=PACK_VERSION,
        help="Manifest version string",
    )

    p_verify = sub.add_parser("verify", help="Verify a .rebarpack archive against manifest.json")
    p_verify.add_argument("--pack", required=True, type=Path, help="Path to .rebarpack archive")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        try:
            manifest = build_pack(
                out_path=args.out,
                writer_path=args.writer,
                vocab_path=args.vocab,
                extra_paths=args.extra,
                proofs_dir=args.proofs_dir,
                version=args.version,
            )
        except (FileNotFoundError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Built {args.out} "
            f"({len(manifest['files'])} files, {len(manifest['proofs'])} proofs)"
        )
        return 0

    if args.command == "verify":
        ok, errors = verify_pack(args.pack)
        if ok:
            print(f"OK: {args.pack} verified")
            return 0
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
