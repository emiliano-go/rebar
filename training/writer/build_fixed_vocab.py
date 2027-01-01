"""Build a 16,384-token multilingual fixed vocabulary for the Stage A Writer."""

from __future__ import annotations

import json
import keyword
import re
from collections import Counter
from pathlib import Path

VOCAB_SIZE = 16384
REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO_ROOT = Path("/home/eclipse/Documents/GitHub/rebar")
LANG_DIR = MAIN_REPO_ROOT / "data/languages"
LANG_CODES = ("en", "es", "pt", "fr", "de", "it", "nl")
TRAIN_QA_PATH = MAIN_REPO_ROOT / "data/open_plan/answer_gen_train.jsonl"
TRAIN_REAL_PATH = MAIN_REPO_ROOT / "data/open_real_80k/train.jsonl"
VAL_QA_PATH = MAIN_REPO_ROOT / "data/open_plan/answer_gen_val.jsonl"
OUT_VOCAB_PATH = MAIN_REPO_ROOT / "models/writer/fixed_vocab.json"

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<sep>",
    "<mask>",
    "<copy>",
    "<ptr>",
    "<ref>",
    "<cite>",
    "<code_start>",
    "<code_end>",
    "<sql_start>",
    "<sql_end>",
    "<plan>",
    "<step>",
    "<ans>",
    "<err>",
    "<ok>",
    "<tab>",
    "<nl>",
    "<LANG:en>",
    "<LANG:es>",
    "<LANG:pt>",
    "<LANG:fr>",
    "<LANG:de>",
    "<LANG:it>",
    "<LANG:nl>",
]

PYTHON_BUILTINS = [
    "self", "cls", "super", "len", "range", "enumerate", "zip", "map", "filter",
    "isinstance", "issubclass", "hasattr", "getattr", "setattr", "delattr",
    "print", "open", "int", "str", "float", "bool", "bytes", "list", "dict",
    "set", "tuple", "frozenset", "object", "type", "any", "all", "sum", "min",
    "max", "sorted", "reversed", "abs", "round", "next", "iter", "id", "hash",
    "repr", "format", "Exception", "ValueError", "TypeError", "KeyError",
    "IndexError", "AttributeError", "RuntimeError", "FileNotFoundError",
    "NotImplementedError", "StopIteration", "dataclass", "field", "Path",
    "Optional", "Union", "List", "Dict", "Tuple", "Set", "Any", "Callable",
]

SQL_KEYWORDS = [
    "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "OUTER",
    "FULL", "CROSS", "ON", "AS", "GROUP", "BY", "ORDER", "HAVING", "LIMIT",
    "OFFSET", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "CREATE",
    "TABLE", "DROP", "ALTER", "INDEX", "VIEW", "DISTINCT", "COUNT", "SUM",
    "AVG", "MIN", "MAX", "AND", "OR", "NOT", "IN", "IS", "NULL", "LIKE",
    "ILIKE", "BETWEEN", "CASE", "WHEN", "THEN", "ELSE", "END", "UNION", "ALL",
    "EXISTS", "ASC", "DESC", "PRIMARY", "KEY", "FOREIGN", "REFERENCES",
    "DEFAULT", "UNIQUE", "CHECK", "CONSTRAINT", "WITH", "RECURSIVE",
]

PUNCTUATION_TOKENS = [
    "(", ")", "[", "]", "{", "}", ".", ",", ":", ";", "'", '"', "`",
    "+", "-", "*", "/", "//", "%", "**", "=", "==", "!=", "<", "<=",
    ">", ">=", "->", "=>", ":=", "+=", "-=", "*=", "/=", "@", "#", "$",
    "&", "|", "^", "~", "!", "?", "\\", "_", "...", "::", "&&", "||",
]

MARKDOWN_CITATION_TOKENS = [
    "#", "##", "###", "####", "```", "---", "***", ">", "- ", "* ",
    "**", "__", "~~", "[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]",
    "[8]", "[9]", "[10]", "[source]", "[ref]", "[doc]", "[chunk]", "[cite]",
    "[1][2]", "](", "http://", "https://",
]

WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]*")
NUMBER_RE = re.compile(r"^\d+([.,]\d+)?$")


def is_proper_noun_candidate(token: str, is_sentence_start: bool) -> bool:
    """Heuristic: exclude capitalized tokens not at sentence start, or all-caps acronyms."""
    if not token:
        return True
    if NUMBER_RE.match(token):
        return True
    if token.isupper() and len(token) > 1:
        return True
    if not is_sentence_start and token[0].isupper():
        return True
    return False


def extract_glue_counts(paths: list[Path]) -> Counter[str]:
    """Count lowercase English glue words from training JSONL files."""
    counts: Counter[str] = Counter()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                texts = []
                for key in ("target", "answer", "question", "query"):
                    val = row.get(key)
                    if isinstance(val, str) and val:
                        texts.append(val)
                for text in texts:
                    for sent in re.split(r"[.!?\n]+", text):
                        matches = WORD_RE.findall(sent)
                        for idx, tok in enumerate(matches):
                            if is_proper_noun_candidate(tok, is_sentence_start=(idx == 0)):
                                continue
                            low = tok.lower()
                            if len(low) <= 24 and not any(ch.isdigit() for ch in low):
                                counts[low] += 1
    return counts


def extract_multilang_glue(lang_dir: Path, codes: tuple[str, ...]) -> list[str]:
    """Extract function_words and stopwords from language pack JSON files."""
    words: list[str] = []
    for code in codes:
        path = lang_dir / f"{code}.json"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for key in ("function_words", "stopwords"):
            for w in data.get(key, []):
                if isinstance(w, str) and w.strip():
                    words.append(w.strip().lower())
    return words


def build_vocab() -> dict:
    """Construct the 16,384-token multilingual fixed vocabulary."""
    vocab: list[str] = []
    seen: set[str] = set()

    def add_tokens(tokens: list[str]) -> int:
        added = 0
        for tok in tokens:
            if tok not in seen and len(vocab) < VOCAB_SIZE:
                seen.add(tok)
                vocab.append(tok)
                added += 1
        return added

    n_special = add_tokens(SPECIAL_TOKENS)
    py_tokens = list(keyword.kwlist) + list(getattr(keyword, "softkwlist", [])) + PYTHON_BUILTINS
    n_python = add_tokens(py_tokens)
    sql_tokens = SQL_KEYWORDS + [k.lower() for k in SQL_KEYWORDS]
    n_sql = add_tokens(sql_tokens)
    n_punct = add_tokens(PUNCTUATION_TOKENS)
    n_md = add_tokens(MARKDOWN_CITATION_TOKENS)

    multilang_words = extract_multilang_glue(LANG_DIR, LANG_CODES)
    n_multilang = add_tokens(multilang_words)

    glue_counts = extract_glue_counts([TRAIN_QA_PATH, TRAIN_REAL_PATH])
    glue_candidates = [w for w, _ in glue_counts.most_common()]
    n_glue = add_tokens(glue_candidates)

    # Pad deterministically if corpus has fewer unique glue words than remaining slots
    pad_idx = 0
    while len(vocab) < VOCAB_SIZE:
        tok = f"<reserved_{pad_idx}>"
        pad_idx += 1
        if tok not in seen:
            seen.add(tok)
            vocab.append(tok)

    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}
    return {
        "vocab_size": len(vocab),
        "categories": {
            "special": n_special,
            "python": n_python,
            "sql": n_sql,
            "punctuation": n_punct,
            "markdown_citation": n_md,
            "multilang_glue": n_multilang,
            "glue_words": n_glue,
            "reserved": pad_idx,
        },
        "token_to_id": token_to_id,
        "id_to_token": vocab,
    }


def evaluate_glue_coverage(vocab_dict: dict, val_path: Path) -> tuple[float, int, int]:
    """Compute token-level glue-word coverage on held-out QA targets."""
    if not val_path.exists():
        return 0.0, 0, 0
    token_to_id = vocab_dict["token_to_id"]
    total = 0
    covered = 0
    with val_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("target") or row.get("answer") or ""
            for sent in re.split(r"[.!?\n]+", text):
                matches = WORD_RE.findall(sent)
                for idx, tok in enumerate(matches):
                    if is_proper_noun_candidate(tok, is_sentence_start=(idx == 0)):
                        continue
                    low = tok.lower()
                    if any(ch.isdigit() for ch in low):
                        continue
                    total += 1
                    if low in token_to_id:
                        covered += 1
    cov = (covered / total * 100.0) if total else 0.0
    return cov, covered, total


def main() -> None:
    vocab_dict = build_vocab()
    OUT_VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_VOCAB_PATH.open("w", encoding="utf-8") as f:
        json.dump(vocab_dict, f, indent=2, ensure_ascii=False)

    cov, covered, total = evaluate_glue_coverage(vocab_dict, VAL_QA_PATH)
    print(f"Saved fixed vocab to {OUT_VOCAB_PATH} (size={vocab_dict['vocab_size']})")
    print(f"Categories: {vocab_dict['categories']}")
    print(f"Held-out QA glue-word coverage: {cov:.2f}% ({covered}/{total})")


if __name__ == "__main__":
    main()
