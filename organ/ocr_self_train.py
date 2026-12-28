"""Personal Handwriting / Custom OCR Self-Trainer for Rebar.

Provides two-layer zero-retrain personal OCR adaptation that runs instantly on CPU
and improves accuracy with as few as 2-20 labeled pages:

  1. Personal Confusion-Pair & Domain Lexicon Learner (`fit_personal_ocr_model`):
     Aligns raw Tesseract OCR tokens against user-provided `corrected_text` via
     `difflib.SequenceMatcher` to learn exact misread-word -> corrected-word rules,
     character-level handwriting substitution rules (e.g. `rn` -> `m`, `cl` -> `d`,
     `0` -> `o`), and a personal domain lexicon.
  2. Personal Line/Page Visual Exemplar Memory:
     Stores SigLIP 2 (or fallback visual) embeddings alongside corrected
     transcriptions for fast cosine-similarity lookup on recurring note templates
     or symbols.

Data is persisted per user under:
  `<tool_data>/users/<user>/ocr_personal/samples.jsonl`
  `<tool_data>/users/<user>/ocr_personal/model.json`
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import difflib
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
_TOKEN_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _resolve_data_root(data_root: Optional[Union[str, Path]] = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    env_root = os.environ.get("REBAR_DATA_ROOT")
    if env_root:
        return Path(env_root)
    return _REPO_ROOT / "tool_system" / "rebartools" / "tool_data"


def _safe_user(user: Optional[str]) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", (user or "default").strip())
    return cleaned or "default"


def _personal_dir(user: str = "default", data_root: Optional[Union[str, Path]] = None) -> Path:
    return _resolve_data_root(data_root) / "users" / _safe_user(user) / "ocr_personal"


def _samples_path(user: str = "default", data_root: Optional[Union[str, Path]] = None) -> Path:
    return _personal_dir(user, data_root) / "samples.jsonl"


def _model_path(user: str = "default", data_root: Optional[Union[str, Path]] = None) -> Path:
    return _personal_dir(user, data_root) / "model.json"


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text or "")


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _match_case(original: str, replacement: str) -> str:
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _load_samples(user: str = "default", data_root: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    sp = _samples_path(user, data_root)
    if not sp.is_file():
        return []
    samples: List[Dict[str, Any]] = []
    with sp.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    samples.append(obj)
            except json.JSONDecodeError:
                continue
    return samples


def fit_personal_ocr_model(
    samples: Sequence[Dict[str, Any]],
    user: str = "default",
) -> Dict[str, Any]:
    """Learn personal word confusion rules, char substitution rules, and domain lexicon."""
    word_confusions: Dict[str, Counter] = defaultdict(Counter)
    char_confusions: Dict[Tuple[str, str], int] = Counter()
    lexicon: Counter = Counter()
    exemplars: List[Dict[str, Any]] = []

    for sample in samples:
        ocr_raw = str(sample.get("ocr_raw") or "")
        corrected = str(sample.get("corrected_text") or "")

        raw_toks = [t.lower() for t in _tokenize(ocr_raw)]
        corr_toks = [t.lower() for t in _tokenize(corrected)]

        for tok in corr_toks:
            if len(tok) >= 2:
                lexicon[tok] += 1

        if raw_toks and corr_toks:
            matcher = difflib.SequenceMatcher(None, raw_toks, corr_toks, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag != "replace":
                    continue
                r_slice = raw_toks[i1:i2]
                c_slice = corr_toks[j1:j2]
                if len(r_slice) != len(c_slice):
                    continue
                for r_tok, c_tok in zip(r_slice, c_slice):
                    if r_tok == c_tok or len(r_tok) < 2 or len(c_tok) < 2:
                        continue
                    sim = difflib.SequenceMatcher(None, r_tok, c_tok).ratio()
                    dist = _edit_distance(r_tok, c_tok)
                    max_dist = max(2, min(len(r_tok), len(c_tok)) // 2)
                    if sim < 0.45 and dist > max_dist:
                        continue
                    word_confusions[r_tok][c_tok] += 1

                    # Extract character-level substitution rules from aligned word pair
                    cm = difflib.SequenceMatcher(None, r_tok, c_tok, autojunk=False)
                    for ctag, ci1, ci2, cj1, cj2 in cm.get_opcodes():
                        if ctag == "replace":
                            r_sub = r_tok[ci1:ci2]
                            c_sub = c_tok[cj1:cj2]
                            if 1 <= len(r_sub) <= 3 and 1 <= len(c_sub) <= 3 and r_sub != c_sub:
                                char_confusions[(r_sub, c_sub)] += 1

        emb = sample.get("embedding")
        if isinstance(emb, list) and emb:
            exemplars.append({
                "sample_id": sample.get("sample_id"),
                "backend": sample.get("embedding_backend"),
                "corrected_text": corrected,
                "tags": sample.get("domain_tags") or [],
                "embedding": emb,
            })

    word_rules: Dict[str, Dict[str, Any]] = {}
    for raw_w, counter in word_confusions.items():
        # Never override a word that is itself a known valid word in the user's lexicon
        if raw_w in lexicon:
            continue
        best_target, best_count = counter.most_common(1)[0]
        total = sum(counter.values())
        if best_count >= 1 and (best_count / total) >= 0.6:
            word_rules[raw_w] = {
                "target": best_target,
                "count": int(best_count),
                "total": int(total),
            }

    char_rules: List[Dict[str, Any]] = [
        {"src": src, "dst": dst, "count": int(cnt)}
        for (src, dst), cnt in char_confusions.most_common(64)
        if cnt >= 1
    ]

    return {
        "version": 1,
        "user": _safe_user(user),
        "updated_at": time.time(),
        "sample_count": len(samples),
        "word_rules": word_rules,
        "char_rules": char_rules,
        "lexicon": dict(lexicon.most_common(5000)),
        "exemplar_count": len(exemplars),
        "exemplars": exemplars[-200:],
    }


def _load_model(user: str = "default", data_root: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    mp = _model_path(user, data_root)
    if not mp.is_file():
        return None
    cache_key = str(mp)
    try:
        mtime = mp.stat().st_mtime
    except OSError:
        return None
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached and cached[0] == mtime:
            return cached[1]
    try:
        with mp.open("r", encoding="utf-8") as fh:
            model = json.load(fh)
        if not isinstance(model, dict):
            return None
    except (OSError, json.JSONDecodeError):
        return None
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[cache_key] = (mtime, model)
    return model


def _save_model(model: Dict[str, Any], user: str = "default", data_root: Optional[Union[str, Path]] = None) -> Path:
    mp = _model_path(user, data_root)
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, mp)
    try:
        mtime = mp.stat().st_mtime
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE[str(mp)] = (mtime, model)
    except OSError:
        pass
    return mp


def add_ocr_training_sample(
    image_input: Any,
    corrected_text: str,
    user: str = "default",
    tags: Optional[Sequence[str]] = None,
    *,
    ocr_raw: Optional[str] = None,
    lang: str = "eng",
    data_root: Optional[Union[str, Path]] = None,
    compute_embedding: bool = True,
) -> Dict[str, Any]:
    """Record a labeled OCR training sample, refit the user's personal model, and return stats."""
    if not isinstance(corrected_text, str) or not corrected_text.strip():
        raise ValueError("corrected_text must be a non-empty string")

    from organ.visual_organ import (
        compute_visual_embedding,
        extract_ocr,
        load_image_input,
    )

    img = None
    ocr_res = None
    image_ref: Optional[str] = None

    if isinstance(image_input, str):
        image_ref = image_input if len(image_input) <= 512 and not image_input.startswith("data:") else "<base64>"
    elif isinstance(image_input, Path):
        image_ref = str(image_input)
    else:
        image_ref = "<inline>"

    if ocr_raw is None or compute_embedding:
        img = load_image_input(image_input)
        ocr_res = extract_ocr(img, lang=lang, apply_personal=False)
        if ocr_raw is None:
            ocr_raw = ocr_res.full_text

    embedding: Optional[List[float]] = None
    embedding_backend: Optional[str] = None
    if compute_embedding and img is not None and ocr_res is not None:
        try:
            vec, backend = compute_visual_embedding(img, ocr_res)
            if vec:
                embedding = [round(float(x), 6) for x in vec]
                embedding_backend = backend
        except Exception:
            _fell_back()
            embedding = None
            embedding_backend = None

    sample_record: Dict[str, Any] = {
        "sample_id": f"ocr_{int(time.time() * 1000)}",
        "timestamp": time.time(),
        "image_ref": image_ref,
        "ocr_raw": ocr_raw or "",
        "corrected_text": corrected_text.strip(),
        "domain_tags": [str(t) for t in (tags or []) if str(t).strip()],
        "embedding_backend": embedding_backend,
        "embedding": embedding,
    }

    sp = _samples_path(user, data_root)
    sp.parent.mkdir(parents=True, exist_ok=True)
    with sp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(sample_record, ensure_ascii=False) + "\n")

    samples = _load_samples(user, data_root)
    model = fit_personal_ocr_model(samples, user=user)
    _save_model(model, user=user, data_root=data_root)

    return {
        "user": _safe_user(user),
        "samples": model["sample_count"],
        "learned_word_rules": len(model["word_rules"]),
        "learned_char_rules": len(model["char_rules"]),
        "lexicon_size": len(model["lexicon"]),
        "exemplar_count": model["exemplar_count"],
        "ocr_raw": ocr_raw or "",
    }


def get_ocr_trainer_status(
    user: str = "default",
    *,
    data_root: Optional[Union[str, Path]] = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Return sample count, learned rule counts, and top learned confusions for a user."""
    model = _load_model(user, data_root)
    if not model:
        return {
            "user": _safe_user(user),
            "ready": False,
            "samples": 0,
            "learned_word_rules": 0,
            "learned_char_rules": 0,
            "lexicon_size": 0,
            "exemplar_count": 0,
            "top_word_confusions": [],
            "top_char_confusions": [],
        }

    word_rules = model.get("word_rules") or {}
    sorted_words = sorted(
        (
            {"raw": k, "corrected": v["target"], "count": v["count"]}
            for k, v in word_rules.items()
            if isinstance(v, dict) and "target" in v
        ),
        key=lambda x: (-x["count"], x["raw"]),
    )[:top_n]

    char_rules = (model.get("char_rules") or [])[:top_n]
    return {
        "user": _safe_user(user),
        "ready": True,
        "samples": int(model.get("sample_count", 0)),
        "learned_word_rules": len(word_rules),
        "learned_char_rules": len(model.get("char_rules") or []),
        "lexicon_size": len(model.get("lexicon") or {}),
        "exemplar_count": int(model.get("exemplar_count", 0)),
        "top_word_confusions": sorted_words,
        "top_char_confusions": char_rules,
    }


def lookup_visual_exemplar(
    image_input: Any,
    user: str = "default",
    *,
    min_similarity: float = 0.88,
    data_root: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Find the closest stored visual exemplar for a recurring note template/symbol."""
    model = _load_model(user, data_root)
    if not model:
        return None
    exemplars = model.get("exemplars") or []
    if not exemplars:
        return None

    from organ.visual_organ import compute_visual_embedding, extract_ocr, load_image_input

    img = load_image_input(image_input)
    ocr_res = extract_ocr(img, apply_personal=False)
    vec, backend = compute_visual_embedding(img, ocr_res)
    if not vec:
        return None

    best_match: Optional[Dict[str, Any]] = None
    best_sim = -1.0
    for ex in exemplars:
        if ex.get("backend") != backend:
            continue
        ex_vec = ex.get("embedding")
        if not isinstance(ex_vec, list) or len(ex_vec) != len(vec):
            continue
        sim = _cosine_sim(vec, ex_vec)
        if sim > best_sim:
            best_sim = sim
            best_match = ex

    if best_match is not None and best_sim >= min_similarity:
        return {
            "sample_id": best_match.get("sample_id"),
            "similarity": round(best_sim, 4),
            "corrected_text": best_match.get("corrected_text", ""),
            "tags": best_match.get("tags") or [],
            "backend": backend,
        }
    return None


def _correct_token(
    token: str,
    word_rules: Dict[str, Any],
    char_rules: Sequence[Dict[str, Any]],
    lexicon: Dict[str, int],
) -> str:
    low = token.lower()
    if len(low) < 2:
        return token

    # 1. Exact learned word confusion rule (highest precision)
    rule = word_rules.get(low)
    if isinstance(rule, dict) and rule.get("target"):
        if low not in lexicon:
            return _match_case(token, str(rule["target"]))

    # Never touch words already in the user's verified domain lexicon
    if low in lexicon:
        return token

    # 2. Learned character-level substitution rule gated by personal lexicon membership
    if len(low) >= 4 and char_rules and lexicon:
        for cr in char_rules:
            src = cr.get("src")
            dst = cr.get("dst")
            if not src or not dst or src not in low:
                continue
            # Try replacing each occurrence of `src` with `dst`
            start = 0
            while True:
                idx = low.find(src, start)
                if idx == -1:
                    break
                cand = low[:idx] + dst + low[idx + len(src):]
                if cand in lexicon and _edit_distance(low, cand) <= 2:
                    return _match_case(token, cand)
                start = idx + 1

    return token


def apply_personal_ocr_model(
    lines: List[Any],
    user: str = "default",
    *,
    data_root: Optional[Union[str, Path]] = None,
) -> List[Any]:
    """Apply learned personal OCR correction rules to a list of OcrLine objects."""
    if not lines:
        return lines
    model = _load_model(user, data_root)
    if not model:
        return lines

    word_rules = model.get("word_rules") or {}
    char_rules = model.get("char_rules") or []
    lexicon = model.get("lexicon") or {}
    if not word_rules and not char_rules:
        return lines

    corrected_lines: List[Any] = []
    for ln in lines:
        text = getattr(ln, "text", "")
        if not text:
            corrected_lines.append(ln)
            continue
        new_text = _TOKEN_SPAN_RE.sub(
            lambda m: _correct_token(m.group(0), word_rules, char_rules, lexicon),
            text,
        )
        if new_text != text:
            # Create a shallow copy preserving OcrLine dataclass fields
            cls = type(ln)
            corrected_lines.append(
                cls(
                    line_index=ln.line_index,
                    text=new_text,
                    confidence=ln.confidence,
                    bbox=ln.bbox,
                    word_count=ln.word_count,
                )
            )
        else:
            corrected_lines.append(ln)
    return corrected_lines
