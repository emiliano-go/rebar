"""Document model. Inline text is kept as raw markup-light strings:
`**bold**`, `*italic*`, `` `code` ``, `$math$`, `[text](url)`. The renderer
escapes everything that is not one of those spans."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class Heading:
    level: int  # 1..4
    text: str


@dataclass
class Paragraph:
    text: str


@dataclass
class ListBlock:
    ordered: bool
    items: List[str]


@dataclass
class Table:
    header: List[str]
    rows: List[List[str]]
    caption: Optional[str] = None


@dataclass
class CodeBlock:
    text: str


@dataclass
class MathBlock:
    tex: str  # passed through as LaTeX (validated by compile)
    raw: bool = False  # True: a whole environment or LaTeX line, no \\[ \\] wrapper


@dataclass
class Rule:
    pass


@dataclass
class Quote:
    text: str




@dataclass
class Document:
    title: Optional[str] = None
    author: Optional[str] = None
    blocks: List[Block] = field(default_factory=list)
    # Filled by the parsers: spans that were recognised as things we could not
    # structure (for example an unclosed `$`). Reported, never silently dropped.
    warnings: List[str] = field(default_factory=list)


@dataclass
class Lines:
    """Lines that keep their own line breaks (OCR of handwritten notes)."""
    lines: List[str]


Block = Union[Heading, Paragraph, ListBlock, Table, CodeBlock, MathBlock, Rule, Quote, Lines]
