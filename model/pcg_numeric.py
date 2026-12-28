"""Numeric-span vocabulary index and trie used by the pointer-copy head.

Extracted from ``model/pointer_copy_gen_head.py``: the numeric mask guarantees
that a generated digit sequence is a prefix of a number attested in the source
evidence, so the head cannot hallucinate digits.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import torch

NUM_SPAN_RE = re.compile(r"\d+(?:[.,]\d+)*")

def build_digit_token_mask(tokenizer) -> torch.Tensor:
    """Return a bool tensor [len(tokenizer)] where True marks any digit-bearing token."""
    vocab_size = len(tokenizer)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if any(ch.isdigit() for ch in piece):
            mask[tid] = True
    return mask


class VocabNumericIndex:
    """Precomputed vocabulary index for fast AllowedNumTrie masking.

    Build once per tokenizer and share across all AllowedNumTrie instances.
    """

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.vocab_size = len(pieces)
        self.digit_token_ids: list[int] = []
        self.punct_or_digit_token_ids: list[int] = []
        self.digit_mask = torch.zeros(self.vocab_size, dtype=torch.bool)

        for tid, piece in enumerate(pieces):
            has_digit = any(ch.isdigit() for ch in piece)
            if has_digit:
                self.digit_token_ids.append(tid)
                self.punct_or_digit_token_ids.append(tid)
                self.digit_mask[tid] = True
            elif any(ch in ".," for ch in piece):
                self.punct_or_digit_token_ids.append(tid)

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "VocabNumericIndex":
        vocab_size = len(tokenizer)
        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in range(vocab_size)]
        return cls(pieces)


class AllowedNumTrie:
    """Character/token-level contiguous numeric span trie for 0% numeric hallucination.

    Extracts every exact numeric string (`\\d+(?:[.,]\\d+)*`) present in the source
    evidence (plus optional symbolically computed numbers) and tracks the active
    in-progress numeric prefix(es) during decoding.

    Guarantees:
    - Any generated digit sequence (including `.` / `,` inside a number) must be a
      valid prefix of at least one attested source number.
    - A non-digit boundary (or EOS) is only allowed if the in-progress number is
      empty or a complete attested source number.
    - Concatenating two separate source numbers (e.g. `12` and `34` -> `1234`) is
      strictly blocked.
    """

    def __init__(
        self,
        vocab_index: VocabNumericIndex,
        source_text: str = "",
        extra_numbers: Optional[Iterable[str]] = None,
    ) -> None:
        self.vocab = vocab_index
        self.allowed_numbers: set[str] = set(NUM_SPAN_RE.findall(source_text))
        if extra_numbers is not None:
            for num in extra_numbers:
                for m in NUM_SPAN_RE.findall(str(num)):
                    self.allowed_numbers.add(m)

        self.prefixes: set[str] = {""}
        for num in self.allowed_numbers:
            for i in range(1, len(num) + 1):
                self.prefixes.add(num[:i])

        self._states: set[str] = {""}

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        source_text: str = "",
        extra_numbers: Optional[Iterable[str]] = None,
    ) -> "AllowedNumTrie":
        return cls(VocabNumericIndex.from_tokenizer(tokenizer), source_text, extra_numbers)

    def reset(self) -> None:
        self._states = {""}

    def _transition_piece(self, states: set[str], piece: str) -> set[str]:
        cur = states
        prefixes = self.prefixes
        complete = self.allowed_numbers
        for ch in piece:
            nxt: set[str] = set()
            if ch.isdigit():
                for st in cur:
                    cand = st + ch
                    if cand in prefixes:
                        nxt.add(cand)
            elif ch in ".,":
                for st in cur:
                    if st and st[-1].isdigit():
                        cand = st + ch
                        if cand in prefixes:
                            nxt.add(cand)
                        if st in complete:
                            nxt.add("")
                    elif st == "" or st in complete:
                        nxt.add("")
            else:
                for st in cur:
                    if st == "" or st in complete:
                        nxt.add("")
            cur = nxt
            if not cur:
                break
        return cur

    def can_finish(self) -> bool:
        return "" in self._states or any(st in self.allowed_numbers for st in self._states)

    def is_token_allowed(self, token_id: int, eos_token_id: Optional[int] = None) -> bool:
        if eos_token_id is not None and token_id == eos_token_id:
            return self.can_finish()
        piece = self.vocab.pieces[token_id]
        if not piece:
            return True
        return bool(self._transition_piece(self._states, piece))

    def get_blocked_mask(
        self,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Return bool tensor [vocab_size] where True marks blocked tokens."""
        V = self.vocab.vocab_size
        can_end = self.can_finish()

        if can_end:
            # All non-digit, non-punct tokens trivially terminate to {""} and are valid.
            # Only digit-bearing (and `.`/`,` when mid-number) tokens need checking.
            blocked = torch.zeros(V, dtype=torch.bool)
            candidates = (
                self.vocab.digit_token_ids
                if self._states == {""}
                else self.vocab.punct_or_digit_token_ids
            )
            for tid in candidates:
                if not self._transition_piece(self._states, self.vocab.pieces[tid]):
                    blocked[tid] = True
        else:
            # Mid-incomplete-number: block everything by default, unblock only valid continuations.
            blocked = torch.ones(V, dtype=torch.bool)
            for tid in self.vocab.punct_or_digit_token_ids:
                if self._transition_piece(self._states, self.vocab.pieces[tid]):
                    blocked[tid] = False

        if eos_token_id is not None and 0 <= eos_token_id < V:
            blocked[eos_token_id] = not can_end

        if device is not None:
            blocked = blocked.to(device=device)
        return blocked

    def advance(self, token_id: int) -> None:
        if 0 <= token_id < self.vocab.vocab_size:
            piece = self.vocab.pieces[token_id]
            if piece:
                nxt = self._transition_piece(self._states, piece)
                if nxt:
                    self._states = nxt

    # -- pure helpers shared with CallGrammar (no mutation) -----------------
    def transition(self, states: set[str], piece: str) -> set[str]:
        """Return the numeric-prefix states after consuming ``piece``."""
        return self._transition_piece(set(states), piece)

    def accepts_end(self, states: set[str]) -> bool:
        """True when every in-progress number may terminate at a boundary."""
        return "" in states or any(st in self.allowed_numbers for st in states)
