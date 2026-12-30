"""Golden parity for the compact mmap-backed tokenizers.

The Hugging Face Python `tokenizers` package is used only as a test oracle here.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

try:
    from tokenizers import Tokenizer
except ImportError:
    pytest.skip("Hugging Face tokenizers oracle is not installed", allow_module_level=True)

from model.rust_tokenizer import CompactTokenizer, _artifact_ok, _lib

try:
    _lib()
except RuntimeError as exc:
    pytest.skip(str(exc), allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]

TOKENIZERS = [
    "models/rust/embedder/tokenizer.json",
    "models/rust/minilm/tokenizer.json",
    "models/rust/reader/tokenizer.json",
    "models/rust/ranker/tokenizer.json",
    "models/rust/web_passage_reranker/tokenizer.json",
    "models/web_ablate_12x1/tokenizer.json",
    "models/web_reader_hop_v1/tokenizer.json",
    "models_rust_new/claim_nli/tokenizer.json",
    "models_rust_new/me5/tokenizer.json",
    "models_rust_new/pair_encoder/tokenizer.json",
    "models_rust_new/verifier/tokenizer.json",
    ".cache/modernbert-base/tokenizer.json",
]

CORPUS = [
    "",
    " ",
    "hello world",
    "Hello, world!",
    "  leading and  trailing  ",
    "café",
    "CAFÉ",
    "naïve résumé",
    "x\u0301y",
    "a😀b",
    "👨‍👩‍👧‍👦 emoji",
    "中文测试",
    "日本語のテスト",
    "한국어 테스트",
    "Привет мир",
    "مرحبا بالعالم",
    "hello\tworld\nnewline",
    "foo-bar_baz.qux@example.com",
    "1234567890",
    "<s> [CLS] [SEP] [MASK] [UNK] <pad> </s>",
    "The quick brown fox jumps over the lazy dog. " * 80,
    "e\u0301\u0302\u0303 combining",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
    "\u200b\u200d\ufeff",
]

PAIRS = [
    ("hello", "world"),
    ("question about café", "context with 中文 and 😀"),
    ("<s>", "[SEP]"),
    (" ".join(["word"] * 200), " ".join(["context"] * 200)),
    ("short", "a much longer context " * 100),
]

SPECIALS = ["<s>", "</s>", "<pad>", "<unk>", "<mask>", "[CLS]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"]


def _encode_both(hf: Tokenizer, cp: CompactTokenizer, fn, *args, **kwargs):
    try:
        hf_enc = fn(hf, *args, **kwargs)
        hf_err = None
    except Exception as exc:  # oracle and compact must fail on the same boundary cases
        hf_enc = None
        hf_err = type(exc).__name__
    try:
        cp_enc = fn(cp, *args, **kwargs)
        cp_err = None
    except Exception as exc:
        cp_enc = None
        cp_err = type(exc).__name__
    assert (hf_err is None) == (cp_err is None), (
        f"error mismatch for args={args!r} kwargs={kwargs!r}: HF={hf_err} CP={cp_err}"
    )
    return hf_enc, cp_enc


def _assert_equal(hf_enc, cp_enc, fields=("ids", "type_ids", "offsets", "sequence_ids", "word_ids")):
    for field in fields:
        assert getattr(cp_enc, field) == getattr(hf_enc, field), (
            f"{field} mismatch\nHF={getattr(hf_enc, field)!r}\nCP={getattr(cp_enc, field)!r}"
        )


@pytest.mark.parametrize("relpath", TOKENIZERS)
def test_compact_tokenizer_matches_hf(relpath: str) -> None:
    path = ROOT / relpath
    hf = Tokenizer.from_file(str(path))
    cp = CompactTokenizer.from_file(path)

    for text in CORPUS:
        hf_enc, cp_enc = _encode_both(hf, cp, lambda t, s: t.encode(s), text)
        if hf_enc is not None:
            _assert_equal(hf_enc, cp_enc)

    for first, second in PAIRS:
        hf_enc, cp_enc = _encode_both(hf, cp, lambda t, a, b: t.encode(a, b), first, second)
        if hf_enc is not None:
            _assert_equal(hf_enc, cp_enc)

    for token in SPECIALS + ["hello", "world", "▁hello", "##ing"]:
        assert cp.token_to_id(token) == hf.token_to_id(token), token
    for with_added in (True, False):
        assert cp.get_vocab_size(with_added) == hf.get_vocab_size(with_added)
    for text in ("", "hello world", "中文测试", "a😀b", "<s> [CLS] [SEP]"):
        ids = hf.encode(text).ids
        for skip in (True, False):
            assert cp.decode(ids, skip_special_tokens=skip) == hf.decode(
                ids, skip_special_tokens=skip
            )

    # Runtime config: no padding (clears any padding compiled into tokenizer.json),
    # then each truncation policy used by the encoders.
    hf.no_padding()
    cp.no_padding()
    for strategy, max_len in [
        ("only_second", 384),
        ("longest_first", 320),
        ("only_first", 256),
        ("longest_first", 16),
    ]:
        hf.enable_truncation(max_len, strategy=strategy)
        cp.enable_truncation(max_len, strategy=strategy)
        for first, second in PAIRS:
            hf_enc, cp_enc = _encode_both(
                hf, cp, lambda t, a, b: t.encode(a, b), first, second
            )
            if hf_enc is not None:
                _assert_equal(hf_enc, cp_enc)
        for text in ("", "hello world", "a😀b", "中文测试"):
            hf_enc, cp_enc = _encode_both(hf, cp, lambda t, s: t.encode(s), text)
            if hf_enc is not None:
                _assert_equal(hf_enc, cp_enc)

    hf.no_truncation()
    cp.no_truncation()
    for words in (["hello", "world"], ["Ana", "'s", "birthday"], ["中文", "测试"]):
        hf_enc = hf.encode(words, is_pretokenized=True)
        cp_enc = cp.encode(words, is_pretokenized=True)
        _assert_equal(hf_enc, cp_enc)


def test_cq_adapter_offsets_match_hf_on_unicode() -> None:
    from organ.cq_core_backend import HfTokenizerAdapter

    path = ROOT / ".cache/modernbert-base/tokenizer.json"
    adapter = HfTokenizerAdapter(path)
    hf = Tokenizer.from_file(str(path))
    for text in [
        "",
        "plain ascii",
        "中文测试",
        "a😀b",
        "café",
        "x\u0301y",
        "👨‍👩‍👧‍👦",
        "The quick brown fox " * 80,
    ]:
        expected = hf.encode(text, add_special_tokens=False)
        got_ids, got_offsets = adapter.encode_with_offsets(text)
        assert got_ids == expected.ids
        assert got_offsets == expected.offsets
        got_ids, got_offsets = adapter.encode_with_offsets(text, max_tokens=5)
        assert got_ids == expected.ids[:5]
        assert got_offsets == expected.offsets[:5]


def test_artifact_source_hash_is_checked_and_rebuilt(tmp_path: Path) -> None:
    src = tmp_path / "tokenizer.json"
    shutil.copyfile(ROOT / "models/rust/ranker/tokenizer.json", src)
    old_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    cp = CompactTokenizer.from_file(src)
    artifact = tmp_path / "tokenizer.rtok"
    assert artifact.is_file()
    assert _artifact_ok(artifact, bytes.fromhex(old_sha))

    # A stale expected hash must be rejected by the native loader.
    with pytest.raises(RuntimeError):
        CompactTokenizer(artifact, "0" * 64)

    # A changed source file invalidates the header hash and recompiles.
    with open(src, "ab") as fh:
        fh.write(b"\n")
    new_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    assert new_sha != old_sha
    cp2 = CompactTokenizer.from_file(src)
    assert _artifact_ok(artifact, bytes.fromhex(new_sha))
    assert not _artifact_ok(artifact, bytes.fromhex(old_sha))
    assert cp2.encode("hello world").ids == cp.encode("hello world").ids


def test_default_runtime_does_not_import_hf_tokenizers() -> None:
    code = (
        "import sys\n"
        "from model.rust_tokenizer import CompactTokenizer\n"
        "t = CompactTokenizer.from_file('models/rust/ranker/tokenizer.json')\n"
        "assert t.encode('hello').ids\n"
        "assert 'tokenizers' not in sys.modules, 'runtime imported tokenizers'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
