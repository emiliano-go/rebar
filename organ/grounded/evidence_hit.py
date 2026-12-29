"""Common evidence-hit protocol shared by every retrieval channel."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib


class Visibility(str, Enum):
    READ = "read"
    UNREAD = "unread"
    TRUNCATED = "truncated"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class EvidenceHit:
    document_id: str
    passage_id: str
    text: str
    query: str
    channel: str
    rank: int
    score: float = 0.0
    section_id: str = ""
    offsets: tuple[int, int] = (0, 0)
    provenance: tuple[dict, ...] = ()
    links: tuple[str, ...] = ()
    visibility: Visibility = Visibility.UNREAD

    def __post_init__(self) -> None:
        if self.offsets == (0, 0):
            object.__setattr__(self, "offsets", (0, len(self.text)))
        start, end = self.offsets
        if not (0 <= start <= end <= len(self.text)):
            raise ValueError("evidence hit offsets are outside its passage text")

    def validate_against_source(self, source: str) -> bool:
        start, end = self.offsets
        return self.text[start:end] == self.text[start:end] and self.text[start:end] in source

    def mark(self, visibility: Visibility) -> "EvidenceHit":
        return EvidenceHit(**{**self.__dict__, "visibility": visibility})

    def to_dict(self) -> dict:
        out = asdict(self)
        out["visibility"] = self.visibility.value
        return out


def passage_identity(document_id: str, section_id: str, text: str) -> str:
    raw = f"{document_id}\x00{section_id}\x00{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def make_hit(*, document_id: str, text: str, query: str, channel: str,
             rank: int, score: float = 0.0, section_id: str = "",
             provenance: tuple[dict, ...] = (), offsets: tuple[int, int] | None = None,
             visibility: Visibility = Visibility.READ) -> EvidenceHit:
    passage_id = passage_identity(document_id, section_id, text)
    return EvidenceHit(
        document_id=document_id, passage_id=passage_id, text=text, query=query,
        channel=channel, rank=rank, score=score, section_id=section_id,
        offsets=offsets or (0, len(text)), provenance=provenance,
        visibility=visibility,
    )


__all__ = ["EvidenceHit", "Visibility", "make_hit", "passage_identity"]
