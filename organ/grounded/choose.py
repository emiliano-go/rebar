"""Which sentences answer a question. It returns sentence numbers and nothing else.

A funnel: code shortlists, the ranker orders, the extractive reader reads the best few with the
sentences before them (so "It leaves at 10:30" keeps its subject). Features are those two scores,
a learned answer-type match, verifier score, and bias. A small logistic combiner, fitted by
organ/grounded/calibrate.py and stored as a versioned model artifact, decides. The answer-type,
quantity, and conflict heads are small neural artifacts (organ/grounded/neural.py); this module
uses no regular expressions.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from organ.grounded.neural import (
    conflict_probability,
    number_tokens,  # noqa: F401 - re-exported for tests/callers
    numbers,  # noqa: F401 - re-exported for tests/callers
    question_kind,
    tokenize,
    wanted,
)
from organ.grounded.policy import (
    DEFAULT_CONFLICT_MARGIN,
    DEFAULT_CONFLICT_MATCH,
    FEATURES,
    load_policy,
)

# scripts/export_verifier_rust.py writes it: "does this sentence answer this question?"
VERIFIER = Path(__file__).resolve().parents[2] / "models_rust_new" / "verifier"

SHORTLIST, READ = 48, 32   # sentences the ranker sees, and the ones the reader then reads
WINDOW = 3                 # sentences on each side of a candidate that are read with it
# A reworded question shares no words with its sentence, so the reader often finds nothing there.
# Then a sentence the ranker puts far ahead of every other, and the checker agrees on, is quoted.
# Both set on dev questions as the loosest values adding no wrong quote there.
FAR_AHEAD, AGREED = 8.0, 5.0      # ranker logits over the runner-up, checker score


def far_ahead(rows: list[list[float]]) -> int | None:
    """The sentence the ranker puts FAR_AHEAD of all others, if there is one."""
    order = sorted(range(len(rows)), key=lambda i: -rows[i][1])
    if len(order) > 1 and 4 * (rows[order[0]][1] - rows[order[1]][1]) >= FAR_AHEAD:
        return order[0]
    return None


def shortlist(question: str, sentences: list[str], keep: int = SHORTLIST) -> list[int]:
    """The `keep` sentences sharing the rarest words with the question (BM25-style). Code, so
    that the ranker's time does not grow with the number of passages."""
    if len(sentences) <= keep:
        return list(range(len(sentences)))
    bags = [Counter(w[:6] for w in tokenize(s)) for s in sentences]
    words = {w[:6] for w in tokenize(question)}
    mean = sum(sum(b.values()) for b in bags) / len(bags)
    idf = {w: math.log(1 + len(bags) / (1 + sum(w in b for b in bags))) for w in words}

    def score(b):
        size = 0.25 + 0.75 * sum(b.values()) / mean
        return sum(idf[w] * b[w] * 2.2 / (b[w] + 1.2 * size) for w in words if w in b)
    return sorted(range(len(bags)), key=lambda i: -score(bags[i]))[:keep]


def features(question: str, docs: list[str], pool, reader, ranker,
             verifier=None, verifier_scores=None, *, return_detail: bool = False):
    """One row per sentence of `pool`. Sentences the funnel dropped get the lowest scores."""
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    short = list(range(len(sentences)))
    ranked = dict(zip(short, (float(x) for x in ranker(question, [sentences[i] for i in short]))))
    read = sorted(short, key=lambda i: -ranked[i])[:READ]
    regions = _reader_regions(question, docs, pool, read, reader)
    texts = [docs[pool[a].src][pool[a].start:pool[b].start + pool[b].length] for a, b in regions]
    margins = {}
    try:
        answers = reader.answer(question, texts, emit_best=True)
    except TypeError:              # simple/injected readers keep their two-argument API
        answers = reader.answer(question, texts)
    for (a, b), found in zip(regions, answers):
        if found is None:
            continue
        at = pool[a].start + found.start
        score = max(-2.0, min(found.margin, 12.0)) / 4
        for i in range(a, b + 1):
            if pool[i].start <= at < pool[i].start + pool[i].length:
                margins[i] = max(margins.get(i, -1e9), score)
    if verifier_scores is not None:
        stated = [float(x) for x in verifier_scores]
    elif verifier is not None:
        stated = [float(x) for x in verifier(question, sentences)]
    else:
        stated = [0.0] * len(sentences)
    if len(stated) != len(sentences):
        raise ValueError("verifier score count does not match sentence count")
    rows = [[margins.get(i, -0.5),
             max(min(ranked.get(i, -12.0), 8.0), -12.0) / 4,
             wanted(question, sentences[i]),
             1.0,
             max(-3.0, min(3.0, stated[i] / 4.0))]
            for i in range(len(pool))]
    if return_detail:
        return rows, {"sentences": sentences, "ranked": ranked, "read": read,
                      "regions": regions, "margins": margins}
    return rows


def _text(question: str, docs: list[str], pool, a: int, b: int) -> str:
    return docs[pool[a].src][pool[a].start:pool[b].start + pool[b].length]


def _fits(reader, question: str, text: str) -> bool:
    budget = int(getattr(reader, "max_length", 384) or 384)
    tok = getattr(reader, "tokenizer", None)
    if tok is None:
        return len(tokenize(question)) + len(tokenize(text)) < budget
    try:
        # Reader tokenizers truncate to `budget`; hitting the cap means the
        # tail would be silently cut, so treat it as not fitting.
        return len(tok.encode(question, text).ids) < budget
    except Exception:
        return len(tokenize(question)) + len(tokenize(text)) < budget


def _reader_regions(question: str, docs: list[str], pool, read, reader) -> list[list[int]]:
    """Windows around top candidates, packed only while they fit the reader budget.

    Merging touching windows without accounting for the reader's token limit
    truncates the tail of a large merged region and silently leaves late
    candidates with the default reader margin.
    """
    windows: list[list[int]] = []
    for i in sorted(read):
        j = k = i
        while j > 0 and i - j < WINDOW and pool[j - 1].src == pool[i].src:
            if not _fits(reader, question, _text(question, docs, pool, j - 1, k)):
                break
            j -= 1
        while k + 1 < len(pool) and k - i < WINDOW and pool[k + 1].src == pool[i].src:
            if not _fits(reader, question, _text(question, docs, pool, j, k + 1)):
                break
            k += 1
        windows.append([j, k])
    regions: list[list[int]] = []
    for j, k in windows:
        if (regions and pool[regions[-1][0]].src == pool[j].src
                and j <= regions[-1][1] + 1
                and _fits(reader, question, _text(question, docs, pool, regions[-1][0], max(regions[-1][1], k)))):
            regions[-1][1] = max(regions[-1][1], k)
        else:
            regions.append([j, k])
    return regions


def probability(row: list[float], weights: list[float]) -> float:
    return 1 / (1 + math.exp(-sum(a * b for a, b in zip(row, weights))))


def resolve_policy(weights=None) -> dict:
    """Return a validated artifact policy or an injected policy dict."""
    if weights is None:
        return load_policy()
    if not isinstance(weights, dict) or "weights" not in weights or "threshold" not in weights:
        raise ValueError("grounded policy needs weights and threshold")
    vector = [float(x) for x in weights["weights"]]
    if len(vector) != len(FEATURES):
        raise ValueError(
            f"grounded policy needs {len(FEATURES)} weights, got {len(vector)}")
    margin = float(weights.get("conflict_margin", DEFAULT_CONFLICT_MARGIN))
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(f"grounded policy conflict_margin invalid: {margin!r}")
    match = float(weights.get("conflict_match", DEFAULT_CONFLICT_MATCH))
    if not math.isfinite(match) or not 0.0 <= match <= 1.0:
        raise ValueError(f"grounded policy conflict_match invalid: {match!r}")
    return {"weights": vector, "threshold": float(weights["threshold"]),
            "conflict_margin": margin,
            "conflict_margin_source": "calibrated" if "conflict_margin" in weights else "default",
            "conflict_match": match,
            "conflict_match_source": "calibrated" if "conflict_match" in weights else "default",
            "features": tuple(FEATURES)}


def _select_candidates_raw(question: str, rows: list[list[float]], sentences: list[str],
                           policy: dict, *, verifier=None, verifier_scores=None, compat=None):
    """Shared top-2/conflict/fallback selection used by chooser, funnel and calibrate."""
    weight_vector = policy["weights"]
    threshold = float(policy["threshold"])
    margin = float(policy.get("conflict_margin", DEFAULT_CONFLICT_MARGIN))
    match = float(policy.get("conflict_match", DEFAULT_CONFLICT_MATCH))
    scored = sorted(
        ((probability(r, weight_vector), i) for i, r in enumerate(rows)),
        key=lambda pair: -pair[0])
    scored_info = tuple((float(p), int(i)) for p, i in scored[:8])

    def with_scores(info):
        info["scored"] = scored_info
        info["threshold"] = threshold
        return info

    ranked: list[tuple[float, int]] = []
    seen: set[str] = set()
    if compat is not None and sentences:
        rescored: list[tuple[float, int]] = []
        for p, i in scored:
            if p < threshold:
                break
            key = " ".join(sentences[i].lower().split())
            if key in seen:
                continue
            seen.add(key)
            try:
                c = compat(question, sentences[i])
            except Exception:
                c = None
            c = 0.5 if c is None else max(0.0, min(1.0, float(c)))
            # Learned answer compatibility reranks the positive candidates; the
            # original chooser probability still gates eligibility.
            rescored.append((p * (0.55 + 0.45 * c), i))
            if len(rescored) == 12:
                break
        rescored.sort(key=lambda pair: -pair[0])
        ranked = rescored[:2]
    else:
        for p, i in scored:
            if p < threshold:
                break
            if sentences:
                key = " ".join(sentences[i].lower().split())
                if key in seen:
                    continue
                seen.add(key)
            ranked.append((p, i))
            if len(ranked) == 2:
                break
    probability_candidates = tuple(i for _, i in ranked)
    if not ranked:
        top = far_ahead(rows)
        if top is not None:
            if verifier_scores is not None:
                value = float(verifier_scores[top])
            elif verifier is not None and sentences:
                value = float(verifier(question, [sentences[top]])[0])
            else:
                value = 0.0
            if value >= AGREED:
                return [top], with_scores({
                    "decision": "far_ahead",
                    "probability_candidates": (),
                    "tokens": (None, None),
                    "conflict_score": None,
                    "gap": None,
                    "conflict_margin": margin,
                })
        return [], with_scores({
            "decision": "none",
            "probability_candidates": (),
            "tokens": (None, None),
            "conflict_score": None,
            "gap": None,
            "conflict_margin": margin,
        })
    if len(ranked) == 1:
        index = ranked[0][1]
        return [index], with_scores({
            "decision": "single",
            "probability_candidates": probability_candidates,
            "tokens": (None, None),
            "conflict_score": None,
            "gap": None,
            "conflict_margin": margin,
        })
    (p1, i1), (p2, i2) = ranked
    gap = p1 - p2
    info = {
        "decision": "",
        "probability_candidates": probability_candidates,
        "tokens": (None, None),
        "conflict_score": None,
        "gap": gap,
        "conflict_margin": margin,
    }
    with_scores(info)
    if sentences and question_kind(question) is not None:
        same = conflict_probability(question, sentences[i1], sentences[i2])
        info["conflict_score"] = same
        if same >= match:
            info["decision"] = "agree"
            return [i1, i2], info
        if gap >= margin:
            info["decision"] = "top_only_conflict"
            return [i1], info
        # The conflict model is uncertain between two close candidates. Let the
        # verifier break the tie when it strongly supports the top sentence.
        if verifier is not None and len(sentences) > i1:
            try:
                value = float(verifier(question, [sentences[i1]])[0])
            except Exception:
                value = 0.0
            if value >= AGREED:
                info["decision"] = "top_only_verifier"
                return [i1], info
        info["decision"] = "conflict_none"
        return [], info
    # Question type unavailable: fall through to the existing top-2 gap pruning.
    if gap > margin:
        info["decision"] = "top_only_gap"
        return [i1], info
    info["decision"] = "both_no_tokens"
    return [i1, i2], info


def select_candidates(question: str, rows: list[list[float]], sentences: list[str],
                      policy: dict, *, verifier=None, verifier_scores=None, compat=None):
    """Deterministic eligibility/conflict vetoes over raw NN selection."""
    selected, info = _select_candidates_raw(
        question, rows, sentences, policy, verifier=verifier,
        verifier_scores=verifier_scores, compat=compat)
    from organ.grounded import validation as _validation
    from organ.grounded.question import parse_question

    plan = parse_question(question)
    context = " ".join(sentences)
    kept = []
    vetoes = {}
    for index in selected:
        if not (0 <= index < len(sentences)):
            continue
        result = _validation.validate_candidate(question, sentences[index], context, plan)
        if result.checks.all_passed():
            kept.append(index)
        else:
            vetoes[str(index)] = list(result.reasons)
    if vetoes:
        info["deterministic_vetoes"] = vetoes
    conflict_indices = list(kept)
    if (plan.parse_status == "parsed"
            and plan.answer_type in {"person", "place", "time", "quantity"}
            and plan.constraints.completeness not in {"list", "all"}):
        scored = sorted(
            ((probability(row, policy["weights"]), i) for i, row in enumerate(rows)),
            key=lambda pair: -pair[0])
        for _, index in scored[:2]:
            if index not in conflict_indices:
                conflict_indices.append(index)
    if conflict_indices:
        conflict = _validation.relation_conflicts(
            question, [sentences[index] for index in conflict_indices], plan)
        if conflict["conflict"]:
            info["decision"] = "unresolved_relation_conflict"
            info["relation_conflict"] = conflict
            kept = []
    if selected and not kept:
        if info.get("decision") != "unresolved_relation_conflict":
            info["decision"] = "deterministic_veto"
        return [], info
    return kept, info


def chooser(docs: list[str], pool, reader, ranker, verifier, weights=None, why: dict | None = None):
    """A `select` for quote.answer. `why` receives what was weighed and how it was decided."""
    def select(question: str, _listing: str, _grammar: str) -> str:
        selected, info = selection(question, docs, pool, reader, ranker, verifier,
                                   weights=weights)
        if why is not None:
            why.update(judged(info, selected, resolve_policy(weights)["weights"]))
        return ",".join(str(i) for i in selected) or "NONE"
    return select


def judged(info: dict, selected: list[int], weights) -> dict:
    """The selection as a trace record: every sentence with its score, the gate, the conflict."""
    sentences, rows = info.get("sentences"), info.get("rows")
    if sentences is None:       # refused before the sentences were attached
        sentences, rows = [], []
    return {
        "decision": info.get("decision"),
        "picked": list(selected),
        "gate": info.get("answerability"),
        "conflict": info.get("evidence"),
        "sentences": [{"text": text, "p": round(float(probability(row, weights)), 4)}
                      for text, row in zip(sentences, rows)],
    }


ALT_MODELS = None


def select_from_features(question: str, sentences: list[str], rows, stored: dict,
                         verifier=None, compat=None, docs=None, pool=None,
                         alt_rows=None):
    """Production selection decision given already-computed feature rows."""
    from organ.grounded import answerability as _answerability
    from organ.grounded import evidence as _evidence

    gate = _answerability.assess(
        question, sentences, rows, stored["weights"], alt_rows=alt_rows)
    info_gate = gate
    if not gate.get("error") and not gate.get("answerable"):
        fallback_selected, fallback_info = select_candidates(
            question, rows, sentences, stored, verifier=verifier, compat=compat)
        context = " ".join(sentences)
        valid = [
            i for i in fallback_selected
            if 0 <= i < len(sentences)
            and _evidence.deterministic_fallback_ok(
                question, sentences[i], context, fallback_info.get("decision", ""))
        ]
        if valid:
            selected = valid
            info = fallback_info
            info["answerability"] = info_gate
            info["decision"] = "deterministic_validated_fallback"
            threshold = float(stored["threshold"])
            weight_vector = stored["weights"]
            scored = sorted(
                ((probability(row, weight_vector), i) for i, row in enumerate(rows)),
                key=lambda pair: -pair[0])
            eligible = list(dict.fromkeys(
                selected + [i for p, i in scored if p >= threshold][:2]))
            conflict = _evidence.conflict_among(question, sentences, eligible)
            info["evidence"] = {
                "conflict": conflict["conflict"],
                "values": conflict["values"],
                "groups": conflict["groups"],
                "quote_ok": all(
                    _evidence.quote_valid(
                        sentences[i],
                        docs[pool[i].src] if docs is not None and pool is not None else None)
                    for i in selected),
                "missing_anchors": {
                    i: _evidence.missing_anchors(question, sentences[i])
                    for i in selected
                },
            }
            if conflict["conflict"]:
                ranked_values = []
                for value, indices in conflict["groups"].items():
                    best_index = max(
                        indices,
                        key=lambda i: (rows[i][4], probability(rows[i], weight_vector)))
                    ranked_values.append(
                        (rows[best_index][4], probability(rows[best_index], weight_vector),
                         value, best_index))
                ranked_values.sort(reverse=True)
                if ranked_values and (
                        len(ranked_values) == 1
                        or (ranked_values[0][0] > ranked_values[1][0]
                            and ranked_values[0][0] > 0.0
                            and ranked_values[1][0] <= 0.0)):
                    selected = [ranked_values[0][3]]
                    info["decision"] = "top_only_verifier_evidence"
                    info["evidence"]["resolved_value"] = ranked_values[0][2]
                else:
                    selected = []
                    info["decision"] = "ambiguous_candidates"
            info["sentences"] = sentences
            info["rows"] = rows
            return selected, info
        weight_vector = stored["weights"]
        scored = sorted(
            ((probability(row, weight_vector), i) for i, row in enumerate(rows)),
            key=lambda pair: -pair[0])
        info = {
            "decision": "passage_unanswerable",
            "answerability": info_gate,
            "scored": scored[:2],
            "threshold": float(stored["threshold"]),
            "rows": rows,
            "sentences": sentences,
        }
        return [], info
    select_policy = dict(stored)
    if not gate.get("error"):
        select_policy["threshold"] = 0.0
    selected, info = select_candidates(
        question, rows, sentences, select_policy, verifier=verifier,
        compat=compat)
    if (not selected and info.get("decision") == "conflict_none"
            and rows and sentences):
        scored = sorted(
            ((probability(row, stored["weights"]), i) for i, row in enumerate(rows)),
            key=lambda pair: -pair[0])
        if scored:
            top_index = scored[0][1]
            if _evidence.deterministic_answer_ok(
                    question, sentences[top_index], " ".join(sentences)):
                selected = [top_index]
                info["decision"] = "deterministic_conflict_none_top"
    info["answerability"] = info_gate
    threshold = float(stored["threshold"])
    weight_vector = stored["weights"]
    scored = sorted(
        ((probability(row, weight_vector), i) for i, row in enumerate(rows)),
        key=lambda pair: -pair[0])
    eligible = list(dict.fromkeys(
        selected + [i for p, i in scored if p >= threshold][:2]))
    conflict = _evidence.conflict_among(
        question, sentences, list(dict.fromkeys(selected + eligible)))
    info["evidence"] = {
        "conflict": conflict["conflict"],
        "values": conflict["values"],
        "groups": conflict["groups"],
        "quote_ok": all(
            _evidence.quote_valid(
                sentences[i],
                docs[pool[i].src] if docs is not None and pool is not None else None)
            for i in selected),
        "missing_anchors": {
            i: _evidence.missing_anchors(question, sentences[i])
            for i in selected
        },
    }
    if conflict["conflict"]:
        ranked_values = []
        for value, indices in conflict["groups"].items():
            best_index = max(
                indices, key=lambda i: (rows[i][4], probability(rows[i], weight_vector)))
            ranked_values.append(
                (rows[best_index][4], probability(rows[best_index], weight_vector),
                 value, best_index))
        ranked_values.sort(reverse=True)
        if ranked_values and (
                len(ranked_values) == 1
                or (ranked_values[0][0] > ranked_values[1][0]
                    and ranked_values[0][0] > 0.0
                    and ranked_values[1][0] <= 0.0)):
            selected = [ranked_values[0][3]]
            info["decision"] = "top_only_verifier_evidence"
            info["evidence"]["resolved_value"] = ranked_values[0][2]
        else:
            selected = []
            info["decision"] = "ambiguous_candidates"
        info["evidence"]["candidate_values"] = [
            {"value": value, "index": index, "verifier": round(float(ver), 4)}
            for ver, _, value, index in ranked_values
        ]
    info["sentences"] = sentences
    info["rows"] = rows
    return selected, info


def selection(question: str, docs: list[str], pool, reader, ranker, verifier,
              weights=None):
    """Return selected sentence ids plus the scored-candidate trace info."""
    stored = resolve_policy(weights)
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    rows = features(question, docs, pool, reader, ranker, verifier)
    alt_rows = None
    if ALT_MODELS is not None:
        alt_rows = features(question, docs, pool, *ALT_MODELS)
    return select_from_features(
        question, sentences, rows, stored, verifier=verifier,
        docs=docs, pool=pool, alt_rows=alt_rows)
