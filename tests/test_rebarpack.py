"""Tests for scripts/build_rebarpack.py."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

from scripts.build_rebarpack import main, verify_pack


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_build_and_verify_roundtrip(tmp_path: Path) -> None:
    writer = tmp_path / "writer.bin"
    vocab = tmp_path / "vocab.json"
    extra = tmp_path / "config.json"
    pack = tmp_path / "model.rebarpack"

    writer_bytes = b"\x00\x01rebar-synthetic-writer-weights\xff" * 16
    vocab_bytes = b'{"<pad>": 0, "<eos>": 1, "hello": 2}\n'
    extra_bytes = b'{"layers": 4, "hidden": 128}\n'

    writer.write_bytes(writer_bytes)
    vocab.write_bytes(vocab_bytes)
    extra.write_bytes(extra_bytes)

    rc_build = main(
        [
            "build",
            "--out",
            str(pack),
            "--writer",
            str(writer),
            "--vocab",
            str(vocab),
            "--extra",
            str(extra),
        ]
    )
    assert rc_build == 0
    assert pack.is_file()

    # Inspect manifest.json inside the archive.
    with tarfile.open(pack, "r:gz") as tar:
        manifest_fh = tar.extractfile("manifest.json")
        assert manifest_fh is not None
        manifest = json.loads(manifest_fh.read().decode("utf-8"))

    assert manifest["format"] == "rebarpack"
    assert isinstance(manifest["version"], str) and manifest["version"]

    files = manifest["files"]
    assert files["artifacts/writer/writer.bin"]["sha256"] == _sha256_bytes(writer_bytes)
    assert files["artifacts/writer/writer.bin"]["size"] == len(writer_bytes)
    assert files["artifacts/vocab/vocab.json"]["sha256"] == _sha256_bytes(vocab_bytes)
    assert files["artifacts/vocab/vocab.json"]["size"] == len(vocab_bytes)
    assert files["artifacts/extra/config.json"]["sha256"] == _sha256_bytes(extra_bytes)
    assert files["artifacts/extra/config.json"]["size"] == len(extra_bytes)

    # Repo proofs/*.lean should be hashed into manifest["proofs"].
    assert "proofs" in manifest
    assert len(manifest["proofs"]) > 0
    assert "RebarAttest.lean" in manifest["proofs"]
    assert len(manifest["proofs"]["RebarAttest.lean"]["sha256"]) == 64

    # Verify CLI returns 0 on untampered archive.
    rc_verify = main(["verify", "--pack", str(pack)])
    assert rc_verify == 0


def test_tampered_archive_fails_verify(tmp_path: Path) -> None:
    writer = tmp_path / "writer.bin"
    vocab = tmp_path / "vocab.json"
    pack = tmp_path / "clean.rebarpack"
    tampered = tmp_path / "tampered.rebarpack"

    writer.write_bytes(b"original-writer-payload-12345")
    vocab.write_bytes(b'{"a": 1}\n')

    assert (
        main(
            [
                "build",
                "--out",
                str(pack),
                "--writer",
                str(writer),
                "--vocab",
                str(vocab),
            ]
        )
        == 0
    )

    # Repackage with a modified writer payload while keeping manifest.json intact.
    with tarfile.open(pack, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for member in src.getmembers():
            fh = src.extractfile(member)
            assert fh is not None
            data = fh.read()
            if member.name == "artifacts/writer/writer.bin":
                data = b"TAMPERED-writer-payload-12345"
            info = tarfile.TarInfo(name=member.name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))

    ok, errors = verify_pack(tampered)
    assert not ok
    assert any("SHA-256 mismatch" in err for err in errors)
    assert main(["verify", "--pack", str(tampered)]) == 1


def test_unexpected_file_in_archive_fails_verify(tmp_path: Path) -> None:
    writer = tmp_path / "writer.bin"
    vocab = tmp_path / "vocab.json"
    pack = tmp_path / "clean.rebarpack"
    injected = tmp_path / "injected.rebarpack"

    writer.write_bytes(b"writer-bytes")
    vocab.write_bytes(b"vocab-bytes")

    assert (
        main(
            [
                "build",
                "--out",
                str(pack),
                "--writer",
                str(writer),
                "--vocab",
                str(vocab),
            ]
        )
        == 0
    )

    with tarfile.open(pack, "r:gz") as src, tarfile.open(injected, "w:gz") as dst:
        for member in src.getmembers():
            fh = src.extractfile(member)
            assert fh is not None
            data = fh.read()
            info = tarfile.TarInfo(name=member.name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
        extra_data = b"sneaky"
        extra_info = tarfile.TarInfo(name="artifacts/extra/injected.bin")
        extra_info.size = len(extra_data)
        dst.addfile(extra_info, io.BytesIO(extra_data))

    ok, errors = verify_pack(injected)
    assert not ok
    assert any("Unexpected file" in err for err in errors)
    assert main(["verify", "--pack", str(injected)]) == 1
