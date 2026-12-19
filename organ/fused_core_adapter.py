"""fused_core submodule: fused_core_adapter (split of fused_core.py)."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
from dataclasses import dataclass, field
try:
    from .fused_core_bundle import ADAPTER_ENV, AUTHORITIES, Bundle, MARGIN_ENV, Slot, _AUTH_RANK, _FAMILY_OF, _LETTER_FIELD, _TEMPLATE_SLOT, check_slot, encode, evidence_slot, family, from_envelope, from_text, infer_type, merge, on, value_slot  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from fused_core_bundle import ADAPTER_ENV, AUTHORITIES, Bundle, MARGIN_ENV, Slot, _AUTH_RANK, _FAMILY_OF, _LETTER_FIELD, _TEMPLATE_SLOT, check_slot, encode, evidence_slot, family, from_envelope, from_text, infer_type, merge, on, value_slot  # noqa: F401

def from_organ(result, owner=None, source="turn"):
    """Typed values a routed organ result carries (record fields, evidence)."""
    bundle = Bundle(user=owner)
    if not isinstance(result, dict):
        return bundle
    records = []
    if isinstance(result.get("record"), dict):
        records.append(result["record"])
    for row in result.get("records") or []:
        if isinstance(row, dict):
            records.append(row)
    for index, record in enumerate(records):
        for key, value in record.items():
            if key in ("id", "source", "verified") or value is None:
                continue
            if isinstance(value, (str, int, float, bool)) and str(value).strip():
                bundle.add(value_slot(key, value, "%s:%d" % (source, index),
                                      authority="record", owner=owner,
                                      ftype=infer_type(value)))
    for row in result.get("evidence") or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or row.get("value") or "").strip()
        if text:
            bundle.add(evidence_slot(
                text, str(row.get("id") or row.get("source") or "evidence"),
                authority="document",
                flags=(str(row.get("verified") or "selected"),)))
    for row in result.get("sources") or []:
        if isinstance(row, str) and row.strip():
            bundle.add(check_slot("source", "seen", row.strip(), owner=owner))
    return bundle

def from_contract(source, proposal, template, owner=None):
    """Computed verification results for one proposal, as typed slots."""
    bundle = Bundle(user=owner)
    try:
        from . import contract
        report = contract.slot_report(str(source or ""), str(proposal or ""),
                                      str(template or ""))
    except Exception as why:          # a check that cannot run is not a pass
        bundle.add(check_slot("contract", "error:%s" % why, "contract"))
        return bundle
    for row in report.get("slots") or []:
        verdict = "ok" if row.get("ok") else (row.get("reason") or "bad")
        bundle.add(check_slot(str(row.get("slot") or "slot"), verdict,
                              "contract", flags=(str(row.get("value") or ""),)))
    if report.get("reason"):
        bundle.add(check_slot("contract", str(report["reason"]), "contract"))
    return bundle

def bundle_for(ctl, text, result=None, envelope=None):
    """The turn's fused bundle: text values + organ values + context + checks.

    Deterministic in its inputs and ordered by ``merge``; never raises. A
    caller with no context still gets the typed values of the request, which
    is what makes the grammar and selection modes useful on their own.
    """
    import time as _time
    started = _time.perf_counter()
    user = getattr(ctl, "user", None)
    if user is None and isinstance(ctl, dict):
        user = ctl.get("user")
    try:
        bundle = merge(from_text(text, owner=user),
                       from_organ(result or {}, owner=user),
                       from_envelope(envelope, user=user))
    except Exception as why:
        out = Bundle(query=str(text or ""), user=user)
        out.notes.append("bundle error: %s" % why)
        return out
    if user is not None:
        kept = [s for s in bundle.slots
                if s.owner is None or str(s.owner) == str(user)]
        if len(kept) != len(bundle.slots):
            bundle._drop("private", len(bundle.slots) - len(kept))
            bundle.slots = kept
    for name, values in bundle.conflicts().items():
        bundle.add(check_slot("conflict:%s" % name, "|".join(values),
                              "bundle"))
    bundle.query = str(text or "")
    bundle.ms = (_time.perf_counter() - started) * 1000.0
    return bundle

def facts_line(bundle):
    """The prompt suffix for the decoder's facts block (empty when off/empty)."""
    if not on("slots"):
        return ""
    return encode(bundle)

FEATURES = ("exact_cur", "close_cur", "authority", "fresh", "query_hit",
            "in_source", "verified", "agreement", "length_ratio", "score",
            "model_conf", "field_match")

DEFAULT_WEIGHTS = {
    "exact_cur": 1.5, "close_cur": 1.0, "authority": 0.9, "fresh": 0.8,
    "query_hit": 0.7, "in_source": 1.2, "verified": 0.6, "agreement": 1.1,
    "length_ratio": 0.2, "score": 0.3,
    # The template slot's own field is known at decode time; the candidate's
    # name is not a gold label. Left at zero like model_conf, so the hand-set
    # prior does not silently get a feature the learned adapter is meant to
    # earn its win with.
    "field_match": 0.0,
    # The intent arm's confidence is saturated and flat across candidate
    # values (forced candidates scored .990/.990/.992 in the fusion probe),
    # so it cannot separate them. The feature stays in the interface for an
    # adapter that has a confidence worth reading, at weight zero by default.
    "model_conf": 0.0,
}

class Adapter:
    """Protocol: a named feature vector in, one comparable score out."""

    name = "adapter"

    def score(self, features):
        raise NotImplementedError

    def explain(self, features):
        return {"adapter": self.name, "score": self.score(features),
                "features": dict(features)}

@dataclass(frozen=True)
class LinearAdapter(Adapter):
    """A weighted sum of named features - the shipped learned interface."""

    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    bias: float = 0.0
    name: str = "linear"

    def score(self, features):
        total = self.bias
        for key, weight in self.weights.items():
            try:
                total += float(weight) * float(features.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
        return total

    def to_dict(self):
        return {"name": self.name, "bias": self.bias,
                "weights": dict(self.weights)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("adapter must be an object")
        weights = {str(k): float(v)
                   for k, v in (data.get("weights") or {}).items()
                   if isinstance(v, (int, float))}
        return cls(weights=weights or dict(DEFAULT_WEIGHTS),
                   bias=float(data.get("bias") or 0.0),
                   name=str(data.get("name") or "linear"))

    @classmethod
    def from_json(cls, path):
        with open(path) as handle:
            return cls.from_dict(json.load(handle))

_ADAPTER_CACHE = {}

def adapter():
    """The configured adapter, or the deterministic prior.

    A path from ``REBAR_FUSED_ADAPTER`` is cached by (mtime, size), so a
    retrained file is picked up without a restart and a missing or malformed
    one falls back to the prior instead of failing the turn.
    """
    path = (os.environ.get(ADAPTER_ENV) or "").strip()
    if not path:
        return LinearAdapter()
    try:
        stat = os.stat(path)
    except OSError:
        return LinearAdapter()
    key = (path, stat.st_mtime_ns, stat.st_size)
    hit = _ADAPTER_CACHE.get(key)
    if hit is None:
        try:
            hit = LinearAdapter.from_json(path)
        except (OSError, ValueError, TypeError):
            hit = LinearAdapter()
        if len(_ADAPTER_CACHE) > 4:
            _ADAPTER_CACHE.clear()
        _ADAPTER_CACHE[key] = hit
    return hit

def fit_adapter(rows, epochs=400, lr=0.15, l2=0.01):
    """Fit a LinearAdapter from labeled feature rows, deterministically.

    ``rows`` is an iterable of ``(features, label)`` with label 1 for the
    candidate that should win. Full-batch logistic regression with L2 and
    class balancing: no shuffling, no randomness, the same rows give the same
    weights. This is the training side of the adapter interface; a caller
    that has labels (a dev split) can replace the hand-set prior without
    touching selection.
    """
    data = [(dict(f), float(y)) for f, y in rows]
    if not data:
        return LinearAdapter()
    names = FEATURES
    weights = {name: 0.0 for name in names}
    bias = 0.0
    positives = sum(1 for _f, y in data if y > 0.5)
    negatives = len(data) - positives
    w_pos = len(data) / (2.0 * positives) if positives else 0.0
    w_neg = len(data) / (2.0 * negatives) if negatives else 0.0
    for _ in range(int(epochs)):
        grad = {name: 0.0 for name in names}
        grad_bias = 0.0
        for f, y in data:
            z = bias + sum(weights[n] * float(f.get(n, 0.0) or 0.0)
                           for n in names)
            p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
            cost = (p - y) * (w_pos if y > 0.5 else w_neg)
            grad_bias += cost
            for n in names:
                grad[n] += cost * float(f.get(n, 0.0) or 0.0)
        scale = 1.0 / len(data)
        bias -= lr * grad_bias * scale
        for n in names:
            weights[n] -= lr * (grad[n] * scale + l2 * weights[n])
    return LinearAdapter(weights=weights, bias=bias, name="learned")

def features(value, current="", slot=None, bundle=None, context="",
             model_conf=None, field=""):
    """Named features for one candidate value.

    Every feature is a plain number so a linear adapter (or any other) can
    consume the same vector; none of them looks at a gold label.
    """
    value = str(value or "")
    current = str(current or "")
    slot = slot if isinstance(slot, Slot) else None
    bundle = bundle if isinstance(bundle, Bundle) else Bundle()
    low_value, low_cur = value.lower(), current.lower()
    query_tokens = set(re.findall(r"[a-z0-9]+", bundle.query.lower()))
    value_tokens = set(re.findall(r"[a-z0-9]+", low_value))
    same = [s for s in bundle.citable_values()
            if s.value.strip().lower() == low_value]
    ctx = str(context or "")
    want = str(field or "").lower()
    want = _LETTER_FIELD.get(want, want)
    out = {
        "exact_cur": 1.0 if current and low_value == low_cur else 0.0,
        "close_cur": 1.0 if current and _close(low_value, low_cur) else 0.0,
        "authority": ((_AUTH_RANK.get(slot.authority, 0) / len(AUTHORITIES))
                      if slot else 0.0),
        "fresh": 1.0 if (slot is None or not slot.stale) else 0.0,
        "query_hit": (len(query_tokens & value_tokens) / len(value_tokens)
                      if value_tokens else 0.0),
        "in_source": (1.0 if ctx and low_value in ctx.lower() else 0.0),
        "verified": 1.0 if (slot is not None
                            and "verified" in (slot.flags or ())) else 0.0,
        "agreement": float(len({s.source for s in same})),
        "length_ratio": (min(len(low_value), len(low_cur))
                         / max(len(low_value), len(low_cur))
                         if low_value and low_cur else 0.0),
        "score": float(slot.score) if slot else 0.0,
        "model_conf": float(model_conf) if model_conf is not None else 0.0,
        "field_match": (1.0 if (want and slot is not None
                                and slot.name.lower() == want) else 0.0),
    }
    return out

def _close(a, b):
    try:
        from . import grounding
        return bool(grounding.close_within(a, b))
    except Exception:
        return a == b

_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%y", "%d/%m/%Y", "%m/%d/%y",
                 "%Y/%m/%d")

def canonical(ftype, value):
    """The comparable form of a typed value (lowercase text when unknown).

    One definition used by matching, answer grouping and verification: the
    decoder writes ``15:00`` where the source said ``3pm`` and ``2027-02-11``
    where it said ``11/02/27``; those are the same value and must not be
    counted as a mismatch or a fabrication.
    """
    import time as _time
    text = str(value or "").strip().lower()
    family_ = ftype if ftype in ("amount", "date", "time") else "text"
    if family_ == "amount":
        num = re.sub(r"[^0-9.]", "", text)
        try:
            return "%.4f" % float(num)
        except ValueError:
            return text
    if family_ == "date":
        for fmt in _DATE_FORMATS:
            try:
                return _time.strftime("%Y-%m-%d", _time.strptime(text, fmt))
            except ValueError:
                continue
        return text
    if family_ == "time":
        if text == "midnight":
            return "00:00"
        if text == "noon":
            return "12:00"
        match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text)
        if match:
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            if match.group(3) == "pm" and hour != 12:
                hour += 12
            if match.group(3) == "am" and hour == 12:
                hour = 0
            return "%02d:%02d" % (hour, minute)
        return text
    return re.sub(r"\s+", " ", text.strip(" .'\""))

def _template_slots(template):
    from .grammar import _segments
    return _segments(template)

def _slot_family(name, segs, index):
    """The family a template slot declares, from its own name and neighbours."""
    low = str(name or "").lower()
    if low in _TEMPLATE_SLOT:
        return _TEMPLATE_SLOT[low]
    fam = family(low)
    if fam != "text":
        return fam
    prefix = ""
    for i in range(index - 1, -1, -1):
        if segs[i][0] == "lit":
            prefix = segs[i][1]
            break
    low_prefix = prefix.lower()
    # Only the prefix declares what a value denotes ("a meeting with X").
    # A suffix is a weaker signal and one it is easy to be wrong about: "at"
    # introduces a time in one template and a place in the next, and reading
    # `{title}` in "i took my {title} at {time}" as a time made the grammar
    # substitute a clock value for a medicine name.
    if re.search(r"(with|to|for)\s*$", low_prefix) and "meeting" in low_prefix:
        return "person"
    return "text"

def candidates_for(template, bundle, index, segs=None, command=False,
                   limit=None, rivals=False):
    """Typed slots that may fill one template slot, best match first.

    Matching is conservative on purpose: an exact name or a typed-family
    agreement, never a guess from position alone. ``command`` keeps only
    slots the copy gate can accept in a command (the user's own words, or a
    computed value that came with an ``ok`` check); the answer surface passes
    False and may use Layer 1/2 evidence.

    ``rivals`` keeps the weaker same-family rows as well, so a learned scorer
    sees hard negatives instead of a one-candidate list. It is off by default:
    a text field is not a rival of another text field just because both are
    text (the ``key``/``value`` pair), and that conflation is how "my gym is
    thinkpad" became "my gym is gym".
    """
    if not isinstance(bundle, Bundle):
        return []
    segs = segs if segs is not None else _template_slots(template)
    slot_name = segs[index][1]
    fam = _slot_family(slot_name, segs, index)
    expected = _LETTER_FIELD.get(str(slot_name).lower())
    pool = bundle.values()
    out = []
    for slot in pool:
        if slot.stale:
            continue
        if command and slot.authority != "user":
            continue
        sfam = slot.ftype if slot.ftype in _FAMILY_OF.values() else \
            family(slot.name)
        strength = 0.0
        if slot.name.lower() == str(slot_name).lower():
            strength = 4.0
        elif expected and slot.name.lower() == expected:
            strength = 4.0
        elif expected and family(slot.name) == family(expected) \
                and family(expected) != "text":
            # A typed synonym ("cost" for an amount slot) is the same field.
            # Two text names are not: `key` and `value` are different fields.
            strength = 3.0
        elif sfam == fam:
            strength = 2.0
        elif fam == "text" and sfam == "text":
            strength = 1.5
        if strength <= 0:
            continue
        out.append((strength, slot.score, slot))
    if not out:
        return []
    out.sort(key=lambda row: (-row[0], -row[1], row[2].sort_key()))
    if rivals:
        # Every row above the floor is a plausible rival, strongest first; the
        # scorer decides. This is the headroom a saturated single-tier list
        # never gives it.
        pass
    else:
        # Exact matches first, then a typed synonym; a plain text row never
        # rides along with a named field.
        top = out[0][0]
        cut = min(top, 3.0)
        out = [row for row in out if row[0] >= cut]
    picked, seen = [], set()
    for _strength, _score, slot in out:
        key = canonical(slot.ftype, slot.value)
        if not key or key in seen:
            continue
        seen.add(key)
        picked.append(slot)
        if limit is not None and len(picked) >= limit:
            break
    return picked

def _safe_literal(value):
    text = str(value or "")
    return bool(text) and "{" not in text and "}" not in text \
        and "\n" not in text and "\r" not in text

def specialize(templates, bundle, cap=32, per_slot=4, keep=None):
    """Contract shortlist -> value-specialised template union.

    For each template, a *prefix* of its slots with typed candidates is
    replaced by the union of those candidate literals, so the grammar admits
    only values the bundle already carries instead of any byte string. That
    is the hard constraint. ``keep`` is the soft one: when more than ``keep``
    variants survive, the highest-support ones stay and the rest of the union
    is dropped.

    Why a prefix and not every slot with a candidate: the value class is
    generous by design, so an open slot can swallow the literal that follows
    it. Specialising the time in ``log my {m} dose at {t}`` while ``m`` stays
    open produced ``log my ibuprofen dose at 14:30 and add beowulf ...`` -
    ``{m}`` ate " dose at 19:45" and the model kept going. A slot is therefore
    only closed when every slot before it is closed too; the first slot with
    no candidate stops specialisation for the rest of that template.

    A slot with no typed candidate stays open (``{name}``): this narrows what
    it can prove, never invents a value. When no template can be specialised
    the input list is returned unchanged, so the deterministic grammar is the
    fallback rather than an empty one.
    """
    if not isinstance(bundle, Bundle) or not bundle.values():
        return list(templates or [])
    templates = list(templates or [])
    if not templates:
        return templates
    variants, seen, support = [], set(), {}

    def push(template, score=0.0):
        if template not in seen:
            seen.add(template)
            variants.append(template)
            support[template] = score

    for template in templates:
        try:
            segs = _template_slots(template)
        except Exception:
            push(template)
            continue
        slot_specs = []
        closed = True
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            if not closed:
                break
            cands = [s for s in candidates_for(template, bundle, index, segs,
                                              command=False, limit=per_slot)
                     if _safe_literal(s.value)]
            if not cands:
                closed = False
                break
            slot_specs.append((index, [c.value for c in cands]))
        if not slot_specs:
            push(template)
            continue
        combos = list(itertools.islice(
            itertools.product(*[values for _i, values in slot_specs]), cap))
        base = _template_support(template, bundle)
        for combo in combos:
            chosen = {slot_specs[j][0]: combo[j] for j in range(len(combo))}
            parts = []
            for index, (kind, text) in enumerate(segs):
                parts.append(text if kind == "lit" else
                             (chosen.get(index) or "{%s}" % text))
            push("".join(parts), base)
    if not variants:
        return templates
    if keep is not None and len(variants) > int(keep):
        ranked = sorted(variants, key=lambda t: (-support.get(t, 0.0),
                                                len(t), t))
        variants = ranked[:int(keep)]
    return variants or templates

def _template_support(template, bundle):
    """How much typed evidence one template binds (used for the soft cap)."""
    try:
        segs = _template_slots(template)
    except Exception:
        return 0.0
    total = 0.0
    for index, (kind, _name) in enumerate(segs):
        if kind != "slot":
            continue
        cands = candidates_for(template, bundle, index, segs, command=False,
                               limit=1)
        if cands:
            total += 1.0 + cands[0].score
    return total

def _rebuild(segs, values):
    parts, at = [], 0
    for kind, text in segs:
        if kind == "lit":
            parts.append(text)
        else:
            parts.append(values[at] if at < len(values) else "")
            at += 1
    return "".join(parts)

def _margin():
    try:
        value = float(os.environ.get(MARGIN_ENV) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    # A NaN margin makes every comparison false, which would turn the
    # "must beat the current value" gate into "always replace".
    return value if math.isfinite(value) else 0.0

def select(bundle, proposal, templates, scorer=None, context=""):
    """Re-pick each slot value from the typed candidates; return decisions.

    A replacement happens only when the candidate outscores the value the
    model wrote by the configured margin *and* the candidate is admissible
    for a command (the user's own words). A typo repair is the one exception:
    a candidate within the copy gate's edit tolerance of the model's value is
    still the model's intent, and the gate re-checks it downstream.

    ``scorer`` is the adapter (anything with ``score(features)``). It never
    sees the proposal's template words, only the candidate and its slot.
    """
    adapter_obj = scorer if scorer is not None else adapter()
    if not isinstance(bundle, Bundle) or not proposal or not templates:
        return proposal, []
    try:
        from .hybrid import align
        pair = align(proposal, list(templates))
    except Exception:
        pair = None
    if pair is None:
        return proposal, []
    segs, values = pair
    values = list(values)
    decisions = []
    slot_at = 0
    margin = _margin()
    for index, (kind, name) in enumerate(segs):
        if kind != "slot":
            continue
        if slot_at >= len(values):
            break
        current = values[slot_at]
        slot_at += 1
        cands = candidates_for("", bundle, index, segs, command=True,
                               limit=8)
        if not cands:
            continue
        best, best_score = None, None
        for cand in cands:
            f = features(cand.value, current, cand, bundle, context=context,
                         field=name)
            score = adapter_obj.score(f)
            if best_score is None or score > best_score:
                best, best_score = cand, score
        if best is None:
            continue
        cur_slot = Slot(kind="value", name=best.name, value=current,
                        source="proposal", authority="user")
        cur_score = adapter_obj.score(
            features(current, current, cur_slot, bundle, context=context,
                     field=name))
        if canonical(best.ftype, best.value) == \
                canonical(best.ftype, current):
            continue
        if best_score <= cur_score + margin:
            continue
        if not (_close(best.value, current)
                or best.value.strip().lower() in str(context).lower()
                or best.authority == "user"):
            continue
        decisions.append({
            "slot": name, "was": current, "now": best.value,
            "source": best.source, "authority": best.authority,
            "features": features(best.value, current, best, bundle,
                                 context=context, field=name),
            "score": round(best_score, 4), "was_score": round(cur_score, 4)})
        values[slot_at - 1] = best.value
    if not decisions:
        return proposal, []
    return _rebuild(segs, values), decisions

def verify(bundle, proposal, allowed, source="", allow_evidence=False):
    """Check a proposal against the contract and against the bundle.

    The contract stays the authority on the text: a value it cannot ground in
    what the user wrote is refused unless the caller explicitly allows
    evidence-backed values (the answer surface), in which case a slot must be
    backed by a *citable* bundle slot - guidance-only memory never counts.

    Returns a JSON-able verdict with one row per slot, so the trace can say
    which value was refused and by which check.
    """
    out = {"ok": False, "reason": None, "template": None, "source": None,
           "slots": [], "checks": []}
    try:
        from . import contract
        query = source or (bundle.query if isinstance(bundle, Bundle) else "")
        base = contract.verify_proposal(str(query), str(proposal or ""),
                                        list(allowed or []))
    except Exception as why:
        out["reason"] = "contract error: %s" % why
        return out
    out.update({"ok": bool(base.get("ok")), "reason": base.get("reason"),
                "template": base.get("template"), "source": "text"})
    if not bundle or not isinstance(bundle, Bundle):
        return out
    try:
        from .hybrid import align
        pair = align(str(proposal or ""), list(allowed or []))
    except Exception:
        pair = None
    if pair is not None:
        segs, values = pair
        slot_at = 0
        for kind, name in segs:
            if kind != "slot":
                continue
            value = values[slot_at] if slot_at < len(values) else ""
            slot_at += 1
            backing = [s for s in bundle.slots
                       if s.citable and canonical(s.ftype, s.value)
                       == canonical(s.ftype, value)]
            in_text = bool(value) and \
                str(value).lower() in str(source or bundle.query).lower()
            ok = bool(in_text or (allow_evidence and backing))
            row = {"slot": name, "value": value, "ok": ok,
                   "grounded_by": ("text" if in_text else
                                   ("fused" if backing else "none")),
                   "authority": backing[0].authority if backing else None,
                   "source": backing[0].source if backing else None}
            out["slots"].append(row)
            if not ok:
                out["ok"] = False
                out["reason"] = out["reason"] or \
                    "ungrounded slot %s" % name
        if allow_evidence and out["slots"] and \
                all(row["ok"] for row in out["slots"]):
            # The contract grounds against the text alone. On the answer
            # surface a value the bundle can cite is grounded too, so the
            # text verdict may be overridden - but only by rows that each
            # found a citable backing.
            out["source"] = "fused"
            out["ok"] = True
            out["reason"] = None
    out["checks"] = [s.value for s in bundle.verifications()]
    if any(v.startswith(("conflict:", "stale:")) for v in out["checks"]):
        out["notes"] = [v for v in out["checks"]
                        if v.startswith(("conflict:", "stale:"))]
    return out

def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()

def answer_candidates(query, bundle):
    """Distinct candidate values, with the slots that assert each one."""
    groups = {}
    for slot in bundle.citable_entries() if isinstance(bundle, Bundle) else []:
        key = _norm(slot.value)
        if not key:
            continue
        groups.setdefault(key, []).append(slot)
    scored = []
    for key, slots in groups.items():
        best = max(slots, key=lambda s: (
            _AUTH_RANK[s.authority], 0 if s.stale else 1, s.score))
        f = features(best.value, "", best, bundle, context=query)
        f["agreement"] = float(len({s.source for s in slots}))
        scored.append((adapter().score(f), best, slots))
    scored.sort(key=lambda row: (-row[0], row[1].sort_key()))
    return scored

def answer(query, bundle, scorer=None):
    """The value the typed bundle answers with, or an honest refusal.

    Same contract as ``reason_context.answer``: conflicting undated sources
    are refused, a dated conflict resolves to the newest with a correction,
    and a question with no relevant candidate refuses. The difference is
    that the candidates come from typed slots and are ranked by the adapter,
    so a learned re-ranker changes the choice without changing the gates.
    """
    if not isinstance(bundle, Bundle) or not bundle.slots:
        return {"answer": None, "reason": "no_relevant_memory", "sources": []}
    adapter_obj = scorer if scorer is not None else adapter()
    entries = bundle.citable_entries()
    # A record asserts; a passage is evidence for an assertion. When the
    # bundle has any assertion, passages support it instead of competing with
    # it - otherwise one document that agrees with a record would read as a
    # disagreement and the question would be refused.
    asserted = [s for s in entries if s.kind == "value"]
    if asserted:
        entries = asserted
    groups = {}
    for slot in entries:
        key = canonical(slot.ftype, slot.value)
        if key:
            groups.setdefault(key, []).append(slot)
    if not groups:
        return {"answer": None, "reason": "no_relevant_memory", "sources": []}
    ranked = []
    for key, slots in groups.items():
        best = max(slots, key=lambda s: (
            _AUTH_RANK[s.authority], 0 if s.stale else 1, s.score))
        f = features(best.value, "", best, bundle, context=query)
        f["agreement"] = float(len({s.source for s in slots}))
        ranked.append((adapter_obj.score(f), best, slots))
    ranked.sort(key=lambda row: (-row[0], row[1].sort_key()))
    top = ranked[0]
    rivals = [row for row in ranked[1:]
              if canonical(row[1].ftype, row[1].value)
              != canonical(top[1].ftype, top[1].value)]
    # A passage is evidence, not an assertion: two documents that disagree
    # about the world are not two claims about one key, they are two
    # readings of one question. Pick the best-scoring one instead of
    # refusing the question. A record beside a passage is different: the
    # record asserts, so it takes part in the conflict rule below.
    if rivals and top[1].kind == "evidence" \
            and all(row[1].kind == "evidence" for row in rivals):
        return {"answer": top[1].value, "source_id": top[1].source,
                "sources": [row[1].source for row in [top] + rivals],
                "supporting": [row[1].source for row in rivals]}
    if rivals:
        dated = [row for row in [top] + rivals if row[1].ts is not None]
        if len(dated) == len([top] + rivals):
            dated.sort(key=lambda row: (row[1].ts, row[1].source))
            winner, loser = dated[-1], dated[0]
            return {"answer": winner[1].value,
                    "source_id": winner[1].source,
                    "sources": [row[1].source for row in [top] + rivals],
                    "correction": {"was": loser[1].value,
                                   "now": winner[1].value,
                                   "from": loser[1].source,
                                   "to": winner[1].source}}
        return {"answer": None, "reason": "conflicting_sources",
                "sources": [row[1].source for row in [top] + rivals]}
    return {"answer": top[1].value, "source_id": top[1].source,
            "sources": [s.source for s in top[2]]}
