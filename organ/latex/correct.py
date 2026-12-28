"""Conservative OCR correction. It can never invent text.

Rules
1. Only words the recognizer is unsure of are touched (tesseract word
   confidence, or the TrOCR token probability of the word's least likely token).
2. Candidates come from: learned character-confusion substitutions (from the
   user's corrected lines), recogniser n-best alternatives at the same word
   index, and edit-distance-1 words in a dictionary or the document/user
   vocabulary. A small bigram model only ORDERS candidates.
3. A candidate is accepted only if the image still supports it: the
   recogniser's forced-decode score of the candidate line must be within tau
   of the current line's score. Words with digits or formula characters are
   never changed. Capitalised words (possible names) need the candidate to be
   strictly preferred (tau = 0).
4. Words still unsure after correction are marked (\\uncertain{...}) and listed.
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

LETTERS = re.compile(r"^[A-Za-z]+$")
PROTECTED = re.compile(r"[0-9$\\^_{}=+<>/|%#@]")
DICT_PATH = "/usr/share/dict/cracklib-small"


def load_dictionary(path: str = DICT_PATH) -> set:
    with open(path, encoding="utf-8", errors="ignore") as f:
        return {w.strip().lower() for w in f if LETTERS.match(w.strip())}


def strip_punct(w: str) -> Tuple[str, str, str]:
    m = re.match(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$", w)
    return m.group(1), m.group(2), m.group(3)


def learn_confusions(pairs: Iterable[Tuple[str, str]], min_count: int = 2) -> Dict[Tuple[str, str], int]:
    """pairs: (ocr_line, gold_line). Word-level alignment, then character
    substitutions inside aligned replaced words."""
    counts: Counter = Counter()
    for ocr, gold in pairs:
        a, b = ocr.split(), gold.split()
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace" or (i2 - i1) != (j2 - j1):
                continue
            for wa, wb in zip(a[i1:i2], b[j1:j2]):
                _, ca, _ = strip_punct(wa)
                _, cb, _ = strip_punct(wb)
                cm = difflib.SequenceMatcher(a=ca, b=cb, autojunk=False)
                for t, x1, x2, y1, y2 in cm.get_opcodes():
                    if t == "replace" and x2 - x1 <= 2 and y2 - y1 <= 2:
                        counts[(ca[x1:x2], cb[y1:y2])] += 1
    return {k: v for k, v in counts.items() if v >= min_count and k[0] and k[1]}


def edit1(word: str) -> set:
    letters = "abcdefghijklmnopqrstuvwxyz"
    out = set()
    for i in range(len(word) + 1):
        for c in letters:
            out.add(word[:i] + c + word[i:])
    for i in range(len(word)):
        out.add(word[:i] + word[i + 1:])
        for c in letters:
            if c != word[i]:
                out.add(word[:i] + c + word[i + 1:])
    return out


class BigramRanker:
    def __init__(self, texts: Iterable[str]):
        self.uni: Counter = Counter()
        self.bi: Counter = Counter()
        for t in texts:
            ws = ["<s>"] + [w.lower() for w in t.split()] + ["</s>"]
            self.uni.update(ws)
            self.bi.update(zip(ws, ws[1:]))
        self.V = max(1, len(self.uni))

    def score(self, left: str, word: str, right: str) -> float:
        l, w, r = left.lower() if left else "<s>", word.lower(), right.lower() if right else "</s>"
        return (math.log(self.bi[(l, w)] + 0.1) + math.log(self.bi[(w, r)] + 0.1))


def candidates(word: str, confusions, vocab: set, alts: Sequence[str], max_n: int = 30) -> List[str]:
    lead, core, trail = strip_punct(word)
    if not core or PROTECTED.search(core) or not LETTERS.match(core):
        return []
    out: List[str] = []
    seen = {core}

    def add(c: str):
        if c and c not in seen and LETTERS.match(c):
            seen.add(c); out.append(c)

    for (a, b), _ in sorted(confusions.items(), key=lambda kv: -kv[1]):
        if a in core:
            add(core.replace(a, b))
    for alt in alts:
        _, ac, _ = strip_punct(alt)
        if ac and ac != core:
            add(ac)
    if len(core) >= 3:
        for c in edit1(core.lower()):
            if c in vocab:
                add(c if core.islower() else c.capitalize() if core[0].isupper() else c)
    return [lead + c + trail for c in out][:max_n]


def correct_line(words: Sequence[str], confs: Sequence[float], threshold: float,
                 *, line_score: Callable[[str], float], alts_by_index: Callable[[int], Sequence[str]],
                 confusions, vocab: set, ranker: BigramRanker, tau: float,
                 allow_names: bool = True) -> Tuple[List[str], List[dict], List[int]]:
    """Returns (corrected words, change records, still-uncertain indices).
    line_score(text) is the recogniser's support score for a whole line."""
    cur = list(words)
    changes: List[dict] = []
    base = line_score(" ".join(cur))
    for i, (w, c) in enumerate(zip(words, confs)):
        if c >= threshold:
            continue
        lead, core, trail = strip_punct(w)
        if not core or PROTECTED.search(core) or re.search(r"\d", w):
            continue  # numbers, formulas: never changed
        is_name = core[0].isupper() and not core.isupper()
        cands = candidates(w, confusions, vocab, alts_by_index(i))
        if not cands:
            continue
        ok_tau = 0.0 if is_name else tau
        scored = []
        for cand in cands:
            trial = cur[:i] + [cand] + cur[i + 1:]
            s = line_score(" ".join(trial))
            if s - base >= -ok_tau:  # image support within threshold
                left = cur[i - 1] if i > 0 else ""
                right = cur[i + 1] if i + 1 < len(cur) else ""
                scored.append((ranker.score(left, strip_punct(cand)[1], right), s, cand))
        if not scored:
            continue
        scored.sort(reverse=True)
        _, s, best = scored[0]
        changes.append({"index": i, "from": w, "to": best, "line_score_before": round(base, 4),
                        "line_score_after": round(s, 4)})
        cur[i] = best
        base = line_score(" ".join(cur))
    still = [i for i, c in enumerate(confs) if c < threshold and cur[i] == words[i]]
    return cur, changes, still
