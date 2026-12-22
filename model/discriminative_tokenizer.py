"""Clean-room MIT subword tokenizer with byte fallback and exact char offsets.

Zero external dependencies (no SentencePiece/HF binary required).
Layout of token IDs:
    0..7     : Special tokens ([PAD], [CLS], [SEP], [UNK], [Q], [CTX], [TOOL], [CLAIM])
    8..263   : Exact 256 raw UTF-8 byte fallback tokens (never loses a byte)
    264..V-1 : Learned BPE merges (subword pieces)

Every `encode_with_offsets` call returns `(token_ids, char_offsets)` where
`char_offsets[i] = (char_start, char_end)` in the original Python `str`
(or `(-1, -1)` for special tokens). This lets the Span Pointer Head map
`(start_tok, end_tok)` directly to verbatim substrings of evidence spans.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPECIAL_TOKENS: Tuple[str, ...] = (
    "[PAD]",
    "[CLS]",
    "[SEP]",
    "[UNK]",
    "[Q]",
    "[CTX]",
    "[TOOL]",
    "[CLAIM]",
)

PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
UNK_ID = 3
Q_ID = 4
CTX_ID = 5
TOOL_ID = 6
CLAIM_ID = 7

BYTE_OFFSET = len(SPECIAL_TOKENS)  # 8
MERGE_OFFSET = BYTE_OFFSET + 256   # 264

_WORD_CHUNK_RE = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)


class ByteBpeTokenizer:
    """Deterministic byte-fallback BPE tokenizer with exact character offsets."""

    def __init__(self, merges: Sequence[Tuple[int, int]] = ()):
        self.merges: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.merge_rank: Dict[Tuple[int, int], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        # Precompute byte sequence for every token id >= BYTE_OFFSET.
        self._id_to_bytes: Dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        for i, (a, b) in enumerate(self.merges):
            self._id_to_bytes[MERGE_OFFSET + i] = self._id_to_bytes[a] + self._id_to_bytes[b]

    @property
    def vocab_size(self) -> int:
        return MERGE_OFFSET + len(self.merges)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        min_pair_freq: int = 2,
    ) -> "ByteBpeTokenizer":
        """Train BPE merges deterministically over an iterable of texts."""
        num_merges = max(0, vocab_size - MERGE_OFFSET)
        word_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            for m in _WORD_CHUNK_RE.finditer(text):
                b = m.group(0).encode("utf-8")
                if b:
                    word_counts[tuple(BYTE_OFFSET + x for x in b)] += 1
        if len(word_counts) > 6000:
            word_counts = Counter(dict(word_counts.most_common(6000)))

        merges: List[Tuple[int, int]] = []
        for merge_idx in range(num_merges):
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for seq, freq in word_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_freq < min_pair_freq:
                break
            new_id = MERGE_OFFSET + merge_idx
            merges.append(best_pair)

            a, b = best_pair
            next_counts: Counter[Tuple[int, ...]] = Counter()
            for seq, freq in word_counts.items():
                if len(seq) < 2:
                    next_counts[seq] += freq
                    continue
                out: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                next_counts[tuple(out)] += freq
            word_counts = next_counts

        return cls(merges=merges)

    def _encode_chunk_bytes(self, raw: bytes) -> List[int]:
        if not raw:
            return []
        ids = [BYTE_OFFSET + b for b in raw]
        if not self.merge_rank or len(ids) < 2:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                r = self.merge_rank.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_rank is None:
                break
            a, b = ids[best_pos], ids[best_pos + 1]
            new_id = MERGE_OFFSET + best_rank
            merged: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode_with_offsets(
        self,
        text: str,
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Encode `text` and return `(token_ids, [(char_start, char_end), ...])`."""
        # Map each UTF-8 byte index of `text` to its Python str char index.
        byte_to_char: List[int] = []
        for ci, ch in enumerate(text):
            blen = len(ch.encode("utf-8"))
            byte_to_char.extend([ci] * blen)

        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        byte_cursor = 0

        for m in _WORD_CHUNK_RE.finditer(text):
            chunk = m.group(0)
            raw = chunk.encode("utf-8")
            chunk_ids = self._encode_chunk_bytes(raw)
            local_b = 0
            for tid in chunk_ids:
                tbytes = self._id_to_bytes[tid]
                b_start = byte_cursor + local_b
                b_end = b_start + len(tbytes)
                local_b += len(tbytes)
                c_start = byte_to_char[b_start]
                c_end = byte_to_char[b_end - 1] + 1
                ids.append(tid)
                offsets.append((c_start, c_end))
                if max_tokens is not None and len(ids) >= max_tokens:
                    return ids, offsets
            byte_cursor += len(raw)

        return ids, offsets

    def encode_pair(
        self,
        text_a: str,
        text_b: str,
        prefix_a: int = Q_ID,
        prefix_b: int = CTX_ID,
        max_len: int = 512,
    ) -> Tuple[List[int], List[Tuple[int, int]], int]:
        """Encode `[CLS] prefix_a A [SEP] prefix_b B [SEP]`.

        Returns `(ids, offsets_in_b, b_token_start)` where `offsets_in_b` holds
        exact `(char_start, char_end)` into `text_b` for B tokens and `(-1, -1)`
        for everything else.
        """
        budget = max(8, max_len - 5)
        max_a = min(budget // 3, 160)
        ids_a, _ = self.encode_with_offsets(text_a, max_tokens=max_a)
        max_b = max(1, budget - len(ids_a))
        ids_b, off_b = self.encode_with_offsets(text_b, max_tokens=max_b)

        ids = [CLS_ID, prefix_a, *ids_a, SEP_ID, prefix_b, *ids_b, SEP_ID]
        b_start = 4 + len(ids_a)
        offsets = [(-1, -1)] * b_start + off_b + [(-1, -1)]
        return ids, offsets, b_start

    def decode(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in ids:
            if tid >= BYTE_OFFSET and tid in self._id_to_bytes:
                buf.extend(self._id_to_bytes[tid])
        return buf.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": "rebar-bpe-v1", "merges": self.merges}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ByteBpeTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(merges=payload["merges"])
