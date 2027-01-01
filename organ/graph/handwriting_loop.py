# Proven in proofs/RebarWriter.lean
"""Multilingual OCR/Handwriting Correction-to-Crop Loop.

Aligned with `proofs/RebarPersonalModelPromotion.lean`:
- Records user corrections as append-only `(crop_path, predicted_text, corrected_text, language, ts)`
  pairs in JSONL (`~/.rebar/handwriting_pairs/pairs.jsonl` by default) and projects each
  correction into `TurnGraph` as an `evidence` node.
- Evaluates candidate updates strictly on held-out pairs via exact Unicode Levenshtein CER.
- Promotes ONLY when `after_cer < before_cer` (strictly better, zero regression), committing
  either `evidence` (`promoted=True`) or `miss` (`rolled_back=True`) into `TurnGraph`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from organ.graph.turn_graph import TurnGraph

DEFAULT_STORE_DIR = Path.home() / ".rebar" / "handwriting_pairs"


@dataclass(frozen=True)
class HandwritingPair:
    """Single OCR/handwriting crop correction pair."""

    crop_path: str
    predicted_text: str
    corrected_text: str
    language: str = "auto"
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop_path": self.crop_path,
            "predicted_text": self.predicted_text,
            "corrected_text": self.corrected_text,
            "language": self.language,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HandwritingPair:
        return cls(
            crop_path=str(data["crop_path"]),
            predicted_text=str(data["predicted_text"]),
            corrected_text=str(data["corrected_text"]),
            language=str(data.get("language", "auto")),
            ts=float(data.get("ts", 0.0)),
        )


def _levenshtein_distance(a: str, b: str) -> int:
    """Exact Levenshtein edit distance over Unicode code points."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the shorter string as the column dimension for O(min(m, n)) memory.
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def char_error_rate(pred: str, target: str) -> float:
    """Exact Levenshtein Character Error Rate (CER) supporting full Unicode."""
    if not target:
        return 0.0 if not pred else 1.0
    return _levenshtein_distance(pred, target) / len(target)


class HandwritingSelfTrainer:
    """Append-only correction store + held-out CER promotion gate wired into TurnGraph."""

    def __init__(self, store_dir: Path | str | None = None) -> None:
        self.store_dir = Path(store_dir) if store_dir is not None else DEFAULT_STORE_DIR
        self.pairs_path = self.store_dir / "pairs.jsonl"

    def load_pairs(self) -> list[HandwritingPair]:
        """Load all recorded correction pairs from the append-only JSONL store."""
        if not self.pairs_path.exists():
            return []
        pairs: list[HandwritingPair] = []
        with self.pairs_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                pairs.append(HandwritingPair.from_dict(json.loads(raw)))
        return pairs

    def record_correction(
        self,
        crop_path: str | Path,
        predicted_text: str,
        corrected_text: str,
        graph: TurnGraph,
        *,
        language: str = "auto",
        for_: str = "",
        move: str = "handwriting_loop",
    ) -> tuple[str, HandwritingPair]:
        """Append a correction pair to JSONL and commit an `evidence` node to `TurnGraph`."""
        pair = HandwritingPair(
            crop_path=str(crop_path),
            predicted_text=predicted_text,
            corrected_text=corrected_text,
            language=language,
            ts=time.time(),
        )
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with self.pairs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")

        cer = char_error_rate(predicted_text, corrected_text)
        node_id = graph.add(
            "evidence",
            {
                "modality": "handwriting_correction",
                "crop_path": pair.crop_path,
                "predicted_text": pair.predicted_text,
                "corrected_text": pair.corrected_text,
                "language": pair.language,
                "cer": cer,
                "ts": pair.ts,
            },
            move=move,
            for_=for_,
        )
        return node_id, pair

    def ready_to_train(self, min_pairs: int = 20) -> bool:
        """Return True iff at least `min_pairs` correction pairs have been recorded."""
        return len(self.load_pairs()) >= min_pairs

    def gated_promote(
        self,
        eval_before_fn: Callable[[HandwritingPair], str],
        eval_after_fn: Callable[[HandwritingPair], str],
        heldout_pairs: Sequence[HandwritingPair],
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "handwriting_loop",
    ) -> dict[str, Any]:
        """Evaluate mean CER before vs after on held-out pairs and gate promotion.

        Promotes ONLY when `after_cer < before_cer` (strictly better, zero regression).
        Commits an `evidence` node (`promoted=True`) on promotion or a `miss` node
        (`rolled_back=True`) on rollback.
        """
        if not heldout_pairs:
            raise ValueError("heldout_pairs must be non-empty")

        before_cers = [
            char_error_rate(eval_before_fn(p), p.corrected_text)
            for p in heldout_pairs
        ]
        after_cers = [
            char_error_rate(eval_after_fn(p), p.corrected_text)
            for p in heldout_pairs
        ]
        before_cer = sum(before_cers) / len(before_cers)
        after_cer = sum(after_cers) / len(after_cers)
        promoted = after_cer < before_cer

        if promoted:
            node_id = graph.add(
                "evidence",
                {
                    "modality": "handwriting_promotion",
                    "promoted": True,
                    "rolled_back": False,
                    "before_cer": before_cer,
                    "after_cer": after_cer,
                    "n_heldout": len(heldout_pairs),
                },
                move=move,
                for_=for_,
            )
        else:
            node_id = graph.add(
                "miss",
                {
                    "modality": "handwriting_promotion",
                    "promoted": False,
                    "rolled_back": True,
                    "before_cer": before_cer,
                    "after_cer": after_cer,
                    "n_heldout": len(heldout_pairs),
                    "reason": "no_cer_improvement",
                },
                move=move,
                for_=for_,
            )

        return {
            "promoted": promoted,
            "rolled_back": not promoted,
            "before_cer": before_cer,
            "after_cer": after_cer,
            "n_heldout": len(heldout_pairs),
            "node_id": node_id,
        }
