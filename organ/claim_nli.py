"""Optional NLI judge for claim verification, on the Rust encoder (no torch).

A small DeBERTa-v2 cross-encoder decides whether an evidence sentence entails,
contradicts or is neutral about a declarative hypothesis.  The model is an export
written by scripts/export_claim_nli_rust.py; REBAR_CLAIM_NLI_MODEL names that folder.
It is loaded lazily and cached; when the export is missing, ``get_judge`` returns None
(logged once) and claim_verify keeps its lexical fallback.  Nothing is downloaded.
"""
from __future__ import annotations

import os
import re
import threading
from typing import List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.environ.get(
    "REBAR_CLAIM_NLI_MODEL",
    os.path.join(_ROOT, "models_rust_new", "claim_nli"))
_LOCK = threading.Lock()
_STATE = {"loaded": False, "tokenizer": None, "model": None, "labels": {}}
_MAX_LEN = 192


def _aux_words():
    return {"is", "are", "was", "were", "can", "could", "will", "would",
            "should", "has", "have", "had", "do", "does", "did"}


def declarative(question: str) -> str:
    """Turn a yes/no question into a declarative hypothesis sentence.

    Word-order conversion only; no model is needed for this.  The result
    is grammatical enough for an NLI premise/hypothesis pair and keeps the
    question's own words.
    """
    q = " ".join(str(question or "").strip().split()).rstrip("?!. ")
    toks = q.split()
    if not toks:
        return q
    aux = toks[0].lower()
    if aux not in _aux_words():
        # already statement-shaped
        return q
    rest = toks[1:]
    if not rest:
        return q
    # Subject: an optional determiner followed by a noun phrase.  A proper
    # name can be several capitalized words ("Mount Everest", "United
    # States"), and can include a lowercase preposition joining a further
    # capitalized modifier ("the Great Wall of China", "the United States
    # of America", "the Statue of Liberty").  The subject ends where the
    # first ordinary lowercase content word (the predicate) begins, or at an
    # auxiliary verb.
    i = 0
    while i < len(rest) and rest[i].lower() in ("the", "a", "an"):
        i += 1
    j = i
    if j < len(rest):
        j += 1  # the head word
        # keep capitalized proper-name words and "of <Capitalized...>"
        # modifiers while the next token is capitalised or is a joining
        # preposition immediately followed by a capitalised word
        while j < len(rest):
            tok = rest[j]
            tl = tok.lower()
            if tl in _aux_words():
                break
            prev = rest[j - 1]
            if tok[:1].isupper() and prev.lower() in ("of", "for", "in"):
                # "of China", "for Freedom": part of the subject phrase
                j += 1
                continue
            if tok[:1].isupper() and (j == i + 1
                                      or rest[j - 1][:1].isupper()
                                      or rest[j - 1].lower() in ("of", "the")):
                j += 1
                continue
            if tl == "of" and j + 1 < len(rest) and rest[j + 1][:1].isupper():
                j += 1  # consume "of", loop keeps the capitalised word
                continue
            break
    subject = " ".join(rest[i:j])
    pred = rest[j:]
    if not subject or not pred:
        return q
    if aux in ("do", "does", "did"):
        verb = pred[0]
        if aux == "does" and not verb.lower().endswith("s"):
            if verb.lower().endswith(("ch", "sh", "x", "z", "o")):
                verb = verb + "es"
            elif verb.lower().endswith("y") and len(verb) > 1 \
                    and verb[-2].lower() not in "aeiou":
                verb = verb[:-1] + "ies"
            else:
                verb = verb + "s"
        elif aux == "did":
            if verb.lower().endswith("e"):
                verb = verb + "d"
            elif verb.lower().endswith("y") and len(verb) > 1 \
                    and verb[-2].lower() not in "aeiou":
                verb = verb[:-1] + "ied"
            else:
                verb = verb + "ed"
        return " ".join([subject, verb] + pred[1:])
    return " ".join([subject, aux] + pred)


def get_judge():
    """Load and cache the NLI model, or return None when the export is missing."""
    if _STATE["loaded"]:
        return _STATE
    with _LOCK:
        if _STATE["loaded"]:
            return _STATE
        _STATE["loaded"] = True
        from pathlib import Path
        folder = Path(_MODEL_DIR)
        if not (folder / "model.safetensors").is_file():
            # loud, and claim_verify then runs without the judge: no model is substituted
            import logging
            logging.getLogger(__name__).error(
                "claim_nli: no export at %s (run scripts/export_claim_nli_rust.py); "
                "claim verification runs lexically only", folder)
            _STATE.update(tokenizer=None, model=None, labels={})
        else:
            from model.rust_deberta import DebertaClassifier
            try:
                net = DebertaClassifier(folder)  # a present export that fails to load raises
            except Exception:
                _STATE["loaded"] = False  # the next call retries and raises again
                raise
            _STATE.update(tokenizer=None, model=net, labels=dict(enumerate(net.labels)))
        return _STATE


def available() -> bool:
    model = get_judge()
    return bool(model.get("model") is not None)


def score_batch(pairs: Sequence[Tuple[str, str]],
                batch_size: int = 16) -> List[dict]:
    """Score (premise, hypothesis) pairs -> [{entailment, contradiction, neutral}]."""
    model = get_judge()
    if model.get("model") is None or not pairs:
        return []
    import numpy as np
    net = model["model"]
    labels = model["labels"]
    out: List[dict] = []
    with _LOCK:
        for premise, hypothesis in pairs:
            p = str(premise or "").strip()
            h = str(hypothesis or "").strip()
            if not p or not h:
                out.append({"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0})
                continue
            logits = net.logits(p[:1000], h).astype(np.float64)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            d = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
            for idx, value in enumerate(probs):
                name = labels.get(idx, str(idx))
                if name in d:
                    d[name] = float(value)
            out.append(d)
    return out
