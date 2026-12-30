"""Every saved record as a sentence with a real date and amount, so that a calculation finds
"the lunch" or "my trip" in any store the way it finds a fact the user stated.

Read only when a calculation looks for something, and only once a turn.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class RecordFact:
    id: str
    text: str
    dates: tuple[date, ...] | None = None       # None: whatever the sentence itself says
    amounts: tuple[tuple[Decimal, str], ...] | None = None
    said: str = ""                              # how the record is named to the user


def _day(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def of_record(store: str, nouns: str, fields: dict[str, str], record: dict[str, Any]) -> RecordFact:
    """`nouns` are the store's own words for one of its records ("trip travel")."""
    kinds = {name: str(kind).split("@")[0] for name, kind in fields.items()}
    words = [str(record[n]) for n, kind in kinds.items()
             if kind in ("keyword", "person", "place", "value") and record.get(n) not in (None, "")
             and "@" not in str(fields[n])]
    typed = [n for n, kind in kinds.items() if kind in ("date", "money")]
    text = " ".join(["my", *nouns.split(), *words])
    said = ", ".join(words)
    if not typed:       # a stated fact: its value is in its words
        return RecordFact("%s:%s" % (store, record.get("id")), text, said=said)
    days = [d for n in typed if kinds[n] == "date" and (d := _day(record.get(n)))]
    money = [(Decimal(str(record[n])), str(record.get("currency") or "")) for n in typed
             if kinds[n] == "money" and record.get(n) not in (None, "")]
    if "birthday" in fields and record.get("birthday"):
        text += " birthday"
    return RecordFact("%s:%s" % (store, record.get("id")), text, tuple(days[:1]), tuple(money[:1]), said)


class Facts(Sequence):
    """What the user stated, then their records, the records read on first use."""

    def __init__(self, stated: Sequence, load: Callable[[], list[RecordFact]]) -> None:
        self._stated, self._load, self._all = list(stated), load, None

    def _items(self) -> list:
        if self._all is None:
            self._all = [*self._stated, *self._load()]
        return self._all

    def __iter__(self) -> Iterator:
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def __getitem__(self, at):
        return self._items()[at]
