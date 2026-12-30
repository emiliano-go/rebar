"""Small tracked neural heads for grounded selection and document structure.

All runtime text processing in this module is regex-free: characters are scanned
with Python string predicates, hashed into fixed feature vectors, and passed
through small MLP artifacts under ``organ/grounded/artifacts/neural``.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import math
import os
import zlib
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "neural"
TEXT_DIM = 1024
CONFLICT_DIM = 512
TOKEN_DIM = 128
LINE_DIM = 512
TYPE_LABELS = ("money", "time", "count", "date", "person", "place", "other")
LINE_LABELS = ("prose", "list", "label")
_BULLETS = set("-*•●◦▪–—‣")
_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_MULT = {"hundred": 100, "thousand": 1000, "million": 1_000_000,
         "billion": 1_000_000_000}
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_MONTH_DAY = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}
_INITIAL_STOP = {
    "the", "a", "an", "it", "he", "she", "they", "we", "you", "i", "this", "that",
    "these", "those", "there", "here", "in", "on", "at", "by", "for", "from", "of",
    "to", "with", "and", "but", "or", "so", "now", "then", "thus", "when", "if",
    "as", "after", "before", "until", "while", "because", "though", "although",
}
_PRONOUNS = {
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she",
    "her", "hers", "it", "its", "we", "us", "our", "ours", "they", "them", "their",
    "theirs", "this", "that", "these", "those",
}
_MONEY_UNITS = {
    "dollar", "dollars", "euro", "euros", "pound", "pounds", "cent", "cents",
    "price", "cost", "costs", "paid", "fee", "fees", "salary", "wage", "amount",
    "money", "budget", "balance", "payment", "payments", "tax", "taxes",
    "shekel", "shekels", "talent", "talents", "denarius", "denarii", "pence",
}
_TIME_UNITS = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "night", "nights", "week", "weeks", "month", "months", "year", "years",
    "morning", "evening", "noon", "midnight", "today", "yesterday", "tomorrow",
    "o'clock", "age", "ages", "century", "centuries",
}
_PLACE_NOUNS = {
    "river", "city", "town", "village", "country", "land", "mountain", "mount",
    "hill", "sea", "lake", "island", "region", "place", "nation", "kingdom",
    "world", "house", "home", "road", "way", "path", "valley", "garden",
    "wilderness", "desert", "field", "temple", "church", "tomb", "well",
    "countryside", "province", "state", "park", "street", "address", "airline",
    "company", "bank", "organization", "store", "school", "office",
}
_DATE_NOUNS = {"date", "year", "month", "day", "week", "time", "hour", "age", "when"}
_MONEY_NOUNS = {
    "price", "cost", "amount", "money", "salary", "wage", "fee", "tax", "balance",
    "budget", "payment", "value", "total",
}
_PERSON_NOUNS = {
    "man", "woman", "person", "people", "king", "queen", "father", "mother",
    "brother", "sister", "son", "daughter", "child", "children", "prophet",
    "disciple", "apostle", "leader", "owner", "president", "manager", "author",
    "name", "husband", "wife", "friend", "enemy",
}
_COUNT_NOUNS = {"number", "count", "amount", "many", "much", "years", "days", "children", "sons"}


def _bhash(text: str, dim: int) -> int:
    return zlib.crc32(text.encode("utf-8")) % dim


def tokenize(text: str) -> list[str]:
    """Unicode-aware alphanumeric tokenizer without regular expressions."""
    out: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def tokens_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Tokens with character offsets; numeric commas/dots stay with digits."""
    out: list[tuple[str, int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isalnum():
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c.isalnum():
                    i += 1
                elif (c in ",." and i + 1 < n and text[i - 1].isdigit()
                      and text[i + 1].isdigit()):
                    i += 1
                else:
                    break
            out.append((text[start:i], start, i))
        else:
            i += 1
    return out


def hash_features(text: str, dim: int = TEXT_DIM, max_words: int = 256,
                  max_chars: int | None = 4096) -> np.ndarray:
    """Hashed word + character-trigram features, L2-normalised."""
    vec = np.zeros(dim, np.float32)
    if max_chars is not None:
        text = text[:max_chars]
    words = tokenize(text)[:max_words]
    if not words:
        return vec
    for word in words:
        word = word[:40]
        vec[_bhash("w:" + word, dim)] += 1.0
        padded = "^" + word + "$"
        for j in range(len(padded) - 2):
            vec[_bhash(padded[j:j + 3], dim)] += 0.5
    norm = float(np.sqrt(np.dot(vec, vec)))
    if norm > 0:
        vec /= norm
    return vec


def token_features(token: str) -> np.ndarray:
    """Fixed 128-d token representation with hashed trigrams and shape flags."""
    vec = np.zeros(TOKEN_DIM, np.float32)
    low = token.lower()
    padded = "^" + low[:32] + "$"
    for j in range(len(padded) - 2):
        vec[_bhash(padded[j:j + 3], 112)] += 1.0
    n = max(1, len(token))
    digits = sum(ch.isdigit() for ch in token)
    alphas = sum(ch.isalpha() for ch in token)
    flags = [
        min(1.0, n / 12.0), digits / n, alphas / n,
        1.0 if token.isdigit() else 0.0,
        1.0 if token.isupper() else 0.0,
        1.0 if token.islower() else 0.0,
        1.0 if token[:1].isupper() else 0.0,
        1.0 if digits else 0.0,
        1.0 if any(ch in ",." for ch in token) else 0.0,
        1.0 if low in _UNITS or low in _TENS else 0.0,
        1.0 if low in _MULT else 0.0,
        1.0 if token and all(c in "IVXLCDM" for c in token) else 0.0,
        1.0 if any(c in "IVXLCDM" for c in token) else 0.0,
        1.0 if "-" in token or "–" in token or "—" in token else 0.0,
        1.0 if any(c in "aeiou" for c in low) else 0.0,
        1.0 if len(token) > 12 else 0.0,
    ]
    vec[112:128] = flags
    return vec


def line_features(text: str) -> np.ndarray:
    """512-d structural + hashed lexical representation for one line."""
    limit = text[:200]
    vec = np.zeros(LINE_DIM, np.float32)
    words = tokenize(limit)[:32]
    for word in words:
        vec[_bhash("w:" + word[:40], 480)] += 1.0
    if words:
        vec[_bhash("first:" + words[0][:40], 480)] += 2.0
        vec[_bhash("last:" + words[-1][:40], 480)] += 2.0
    norm = float(np.sqrt(np.dot(vec[:480], vec[:480])))
    if norm > 0:
        vec[:480] /= norm
    n = max(1, len(limit))
    digits = sum(ch.isdigit() for ch in limit)
    alpha = sum(ch.isalpha() for ch in limit)
    upper = sum(ch.isupper() for ch in limit)
    punct = sum((not ch.isalnum()) and (not ch.isspace()) for ch in limit)
    first = limit.lstrip()[:1]
    stripped = limit.strip()
    raw_parts = stripped.split()
    raw_first = raw_parts[0] if raw_parts else ""
    flags = [
        min(1.0, len(stripped) / 200.0),
        min(1.0, len(words) / 20.0),
        digits / n, alpha / n, upper / max(1, alpha), punct / n,
        1.0 if first in _BULLETS else 0.0,
        1.0 if stripped.startswith("#") else 0.0,
        1.0 if first.isdigit() else 0.0,
        1.0 if first.isupper() else 0.0,
        1.0 if stripped.endswith((".", "!", "?")) else 0.0,
        1.0 if stripped.endswith(":") else 0.0,
        1.0 if ":" in stripped else 0.0,
        1.0 if "\t" in limit else 0.0,
        min(1.0, stripped.count(",") / 10.0),
        min(1.0, stripped.count(";") / 10.0),
        1.0 if len(words) == 1 else 0.0,
        min(1.0, len(words[0]) / 20.0) if words else 0.0,
        min(1.0, len(words[-1]) / 20.0) if words else 0.0,
        1.0 if raw_first and raw_first.isupper() else 0.0,
        1.0 if raw_first and raw_first[:1].isupper() and raw_first[1:].islower() else 0.0,
        1.0 if digits else 0.0,
        1.0 if any(c in "[]()" for c in limit) else 0.0,
        1.0 if any(c in "\"'“”‘’" for c in limit) else 0.0,
        1.0 if "-" in stripped or "—" in stripped else 0.0,
        1.0 if "?" in stripped else 0.0,
        1.0 if "." in stripped else 0.0,
        1.0 if len(stripped) < 60 else 0.0,
        1.0 if len(words) <= 6 else 0.0,
        1.0 if any(ch.isdigit() for ch in stripped) else 0.0,
        1.0 if any(c in "[]()" for c in stripped) else 0.0,
    ]
    vec[480:480 + len(flags)] = flags
    return vec


def pair_features(question: str, first: str, second: str) -> np.ndarray:
    q = hash_features(question, CONFLICT_DIM, max_chars=512)
    a = hash_features(first, CONFLICT_DIM, max_chars=1024)
    b = hash_features(second, CONFLICT_DIM, max_chars=1024)
    return np.concatenate([q, a, b, np.abs(a - b), a * b]).astype(np.float32)


class _MLP:
    def __init__(self, path: Path):
        data = np.load(path, allow_pickle=False)
        self.w1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.w2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.labels = [str(x) for x in data["labels"]] if "labels" in data else None
        self.threshold = float(data["threshold"]) if "threshold" in data else 0.5

    def logits(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.w1.T + self.b1)
        return h @ self.w2.T + self.b2

    def probability(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        if z.shape[-1] == 1:
            return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.probability(x), axis=-1)


@lru_cache(maxsize=16)
def _model(name: str) -> _MLP:
    path = ARTIFACT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"neural head artifact missing: {path}; run training/train_grounded_neural.py")
    return _MLP(path)


def _batched(model: _MLP, rows: list[np.ndarray], batch: int = 256) -> np.ndarray:
    if not rows:
        return np.empty((0,), np.float32)
    out = []
    for start in range(0, len(rows), batch):
        out.append(model.probability(np.stack(rows[start:start + batch])))
    return np.concatenate(out, axis=0)


@lru_cache(maxsize=8192)
def question_kind(question: str) -> str | None:
    types = _question_types(question)
    if types is not None:
        return types[0] if types else None
    model = _model("question_type.npz")
    prob = model.probability(hash_features(question))
    label = model.labels[int(np.argmax(prob))] if model.labels else TYPE_LABELS[int(np.argmax(prob))]
    return None if label == "other" else label


@lru_cache(maxsize=8192)
def _question_types(question: str) -> tuple[str, ...] | None:
    words = tokenize(question)
    if not words:
        return None
    skip = {"in", "on", "at", "to", "for", "of", "from", "by", "with", "about",
            "regarding", "according", "please", "can", "could", "would", "will",
            "do", "does", "did", "is", "are", "was", "were", "tell", "give"}
    pos = 0
    while pos < len(words) - 1 and words[pos] in skip:
        pos += 1
    lead = words[pos]
    rest = words[pos + 1:]
    if lead in ("who", "whom", "whose"):
        return ("person",)
    if lead == "where":
        return ("place",)
    if lead == "when":
        return ("date", "time")
    if lead == "why":
        return ()
    if lead == "how":
        second = rest[0] if rest else ""
        if second == "much":
            return ("money",)
        if second in ("many", "old", "far", "often", "high", "wide", "deep", "tall"):
            return ("count", "time")
        if second == "long":
            return ("time", "count", "date")
        return None
    if lead in ("what", "which"):
        for word in rest[:4]:
            if word in _PLACE_NOUNS:
                return ("place",)
            if word in _DATE_NOUNS:
                return ("date", "time")
            if word in _MONEY_NOUNS:
                return ("money",)
            if word in _PERSON_NOUNS:
                return ("person",)
            if word in _COUNT_NOUNS:
                return ("count",)
        return None
    return None


@lru_cache(maxsize=8192)
def sentence_kind(sentence: str) -> str | None:
    model = _model("sentence_type.npz")
    prob = model.probability(hash_features(sentence))
    label = model.labels[int(np.argmax(prob))] if model.labels else TYPE_LABELS[int(np.argmax(prob))]
    return None if label == "other" else label


def _has_number(token: str) -> bool:
    low = token.lower()
    digits = any(ch.isdigit() for ch in token)
    pure_number = digits and all(ch.isdigit() or ch in ",." for ch in token)
    return pure_number or low in _UNITS or low in _TENS or low in _MULT


@lru_cache(maxsize=8192)
def _span_types(sentence: str) -> frozenset[str]:
    tokens = tokens_with_spans(sentence)
    if not tokens:
        return frozenset()
    types: set[str] = set()
    words = [tok.lower() for tok, _, _ in tokens]
    numeric = any(_has_number(tok) for tok in words)
    if numeric:
        types.add("count")
        if any(tok.isdigit() and len(tok) == 4 and 1000 <= int(tok) <= 2100
               for tok in words):
            types.update(("date", "time"))
        if any(word in _TIME_UNITS for word in words):
            types.add("time")
        if any(ch in sentence for ch in "$€£") or any(
                word in _MONEY_UNITS for word in words):
            types.add("money")
    if any(word in _MONTH_DAY for word in words):
        types.add("date")
    if any(word in {"bc", "ad", "bce", "ce"} for word in words):
        types.add("date")
    if any(word in _TIME_UNITS for word in words) or any(
            word in {"today", "yesterday", "tomorrow", "morning", "evening",
                     "noon", "night", "midnight", "sabbath"} for word in words):
        types.add("time")
    for index, (raw, _, _) in enumerate(tokens):
        if len(raw) <= 1 or not any(ch.isalpha() for ch in raw):
            continue
        low = raw.lower()
        if low in _PRONOUNS or low in _MONTH_DAY:
            continue
        if index == 0:
            proper = raw[:1].isupper() and low not in _INITIAL_STOP
        else:
            proper = raw[:1].isupper() or (raw.isupper() and len(raw) > 1)
        if proper:
            types.update(("person", "place"))
    return frozenset(types)


def wanted(question: str, sentence: str) -> float:
    expected = _question_types(question)
    if expected == ():
        return 0.0
    if expected is None:
        try:
            from organ.grounded import span as _span
            score = _span.sentence_score(question, sentence)
        except Exception:
            _fell_back()
            score = None
        if score is None or not math.isfinite(float(score)):
            return 0.0
        # The compatibility head is not calibrated on every domain; weak scores
        # mean "no evidence", not a hard negative that suppresses real prose.
        return round(max(0.0, 2.0 * float(score) - 1.0), 6)
    found = _span_types(sentence)
    if not found:
        return 0.0
    if any(kind in found for kind in expected):
        return 1.0
    if set(expected) <= {"person", "place"}:
        return -0.5
    return -1.0


def _number_value(text: str) -> str | None:
    stripped = text.strip().strip(".,;:()[]{}'\"“”‘’")
    if not stripped:
        return None
    compact = stripped.replace(",", "")
    digits = True
    dot_seen = False
    for i, ch in enumerate(compact):
        if ch.isdigit():
            continue
        if ch == "." and not dot_seen and i > 0 and i < len(compact) - 1:
            dot_seen = True
            continue
        digits = False
        break
    if digits:
        return compact
    words = []
    for chunk in stripped.replace("–", "-").replace("—", "-").split("-"):
        words.extend(chunk.split())
    if not words:
        return None
    if len(words) == 1 and all(c in "IVXLCDM" for c in stripped):
        vals = [_ROMAN[c.lower()] for c in stripped]
        total = 0
        prev = 0
        for val in reversed(vals):
            if val < prev:
                total -= val
            else:
                total += val
                prev = val
        return str(total)
    total = 0
    group = 0
    inside = False
    for word in words:
        low = word.lower()
        if low in _UNITS or low in _TENS:
            group += _UNITS.get(low, _TENS.get(low, 0))
            inside = True
        elif low in _MULT:
            if low == "hundred":
                group = max(1, group) * 100
            else:
                total += max(1, group) * _MULT[low]
                group = 0
            inside = True
        elif low == "and" and inside:
            continue
        elif inside:
            total += group
            group = 0
            inside = False
            if low in _UNITS or low in _TENS:
                group += _UNITS.get(low, _TENS.get(low, 0))
                inside = True
            else:
                return None
        else:
            return None
    if inside:
        total += group
    return str(total) if inside or total else None


def number_spans(text: str) -> list[tuple[int, int, str]]:
    tokens = tokens_with_spans(text)
    if not tokens:
        return []
    model = _model("number_tag.npz")
    rows = []
    for i in range(len(tokens)):
        prev = token_features(tokens[i - 1][0]) if i > 0 else np.zeros(TOKEN_DIM, np.float32)
        cur = token_features(tokens[i][0])
        nxt = token_features(tokens[i + 1][0]) if i + 1 < len(tokens) else np.zeros(TOKEN_DIM, np.float32)
        rows.append(np.concatenate([prev, cur, nxt]))
    probs = _batched(model, rows)[:, 0]
    tags = [bool(p >= model.threshold) for p in probs]
    out: list[tuple[int, int, str]] = []
    i = 0
    while i < len(tokens):
        if not tags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(tokens) and tags[j + 1]:
            gap = text[tokens[j][2]:tokens[j + 1][1]]
            if gap and all(ch.isspace() or ch in "-–—" for ch in gap):
                j += 1
            else:
                break
        start = tokens[i][1]
        end = tokens[j][2]
        value = _number_value(text[start:end])
        if value is not None:
            out.append((start, end, value))
        i = j + 1
    return out


def number_tokens(text: str) -> list[str]:
    return [value for _, _, value in number_spans(text)]


def numbers(text: str) -> str:
    return text.lower() + " " + " ".join(number_tokens(text))


@lru_cache(maxsize=8192)
def conflict_probability(question: str, first: str, second: str) -> float:
    model = _model("conflict.npz")
    x = pair_features(question, first, second)
    return float(model.probability(x[None, :])[0, 0])


def line_role(text: str) -> str:
    model = _model("line_role.npz")
    prob = model.probability(line_features(text)[None, :])[0]
    label = model.labels[int(np.argmax(prob))] if model.labels else LINE_LABELS[int(np.argmax(prob))]
    return label


def model_manifest() -> dict:
    import json
    path = ARTIFACT_DIR / "manifest.json"
    return json.loads(path.read_text()) if path.is_file() else {}


__all__ = [
    "ARTIFACT_DIR", "TYPE_LABELS", "LINE_LABELS", "tokenize", "tokens_with_spans",
    "hash_features", "token_features", "line_features", "pair_features",
    "question_kind", "sentence_kind", "wanted", "number_spans", "number_tokens",
    "numbers", "conflict_probability", "line_role", "model_manifest",
]
