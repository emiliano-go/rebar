"""Deterministic reranking of sampled decoder proposals.

Sampling can produce several candidate phrasings; the model's own preference
is not the only signal available. These helpers validate a proposal through
independent checks (grammar, slot grounding, optional copy gate and source
evidence) and keep the best valid one. They do not train a verifier and never
let a proposal rewrite the source.
"""

from .grammar import Grammar
from .contract import verify_proposal


def evaluate(source, proposal, templates, copy_ok=None):
    """Return the verifier report for one proposal.

    A proposal is eligible only when the grammar accepts it and the contract
    verifier grounds every slot against the source. `copy_ok`, when supplied,
    is the serving copy gate; it is the final gate on replay and is not
    duplicated here. Evidence counts slot values that appear verbatim in the
    source, so a candidate that grounds more of its values wins ties.
    """
    text = (proposal or "").strip()
    report = {"proposal": text, "grammar": False, "contract": False,
              "copy": None, "evidence": 0, "ok": False, "reason": None}
    if not text:
        report["reason"] = "empty proposal"
        return report
    try:
        report["grammar"] = bool(Grammar(list(templates)).feed(text))
    except Exception as exc:
        report["reason"] = "grammar error: %s" % exc
        return report
    if not report["grammar"]:
        report["reason"] = "grammar reject"
        return report
    verdict = verify_proposal(source, text, templates)
    report["contract"] = bool(verdict.get("ok"))
    if not report["contract"]:
        report["reason"] = verdict.get("reason") or "contract reject"
        return report
    if copy_ok is not None:
        try:
            report["copy"] = bool(copy_ok(source, text))
        except Exception:
            report["copy"] = False
        if not report["copy"]:
            report["reason"] = "copy gate reject"
            return report
    low = (source or "").lower()
    try:
        from .hybrid import align
        got = align(text, list(templates))
        if got is not None:
            _segs, values = got
            report["evidence"] = sum(
                1 for value in values
                if value and str(value).lower() in low)
    except Exception:
        pass
    report["ok"] = True
    return report


def rank(source, proposals, templates, copy_ok=None):
    """Valid proposals ordered by evidence, then shorter tie-break.

    The input order breaks exact ties: a sample that appeared earlier in the
    pool is preferred over a later duplicate.
    """
    scored = []
    for index, proposal in enumerate(proposals):
        report = evaluate(source, proposal, templates, copy_ok)
        if report["ok"]:
            scored.append((report["evidence"], -len(report["proposal"]),
                           -index, report["proposal"]))
    scored.sort(reverse=True)
    return [entry[-1] for entry in scored]


def best(source, proposals, templates, copy_ok=None):
    """The highest-ranked valid proposal, or None when all fail verification."""
    ranked = rank(source, proposals, templates, copy_ok)
    return ranked[0] if ranked else None


def parse_proposal(raw):
    """Canonical tail of a raw decoder output, matching decode()'s parser."""
    text = (raw or "").strip()
    if " >> " in text:
        text = text.rsplit(" >> ", 1)[1].strip()
    return text


def decode_reranked(text, k=5, temp=0.7, max_new=120, templates=None,
                    copy_ok=None):
    """Sample k proposals, strip traces, and return (best, reports).

    Sampling is delegated to `organ.decoder.sample_decode`; a checkpoint that
    cannot sample (think config, copy gate, index) yields no candidates and a
    None result rather than a silently different decode path.
    """
    from .decoder import sample_decode, battery_templates
    if templates is None:
        templates = battery_templates()
    raws = sample_decode(text, k=k, temp=temp, max_new=max_new)
    proposals = [parse_proposal(raw) for raw in raws]
    reports = [evaluate(text, proposal, templates, copy_ok)
               for proposal in proposals]
    ranked = sorted(
        (report for report in reports if report["ok"]),
        key=lambda report: (report["evidence"], -len(report["proposal"])),
        reverse=True)
    chosen = ranked[0]["proposal"] if ranked else None
    return chosen, reports
