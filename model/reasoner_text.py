"""Word-level text rules shared by the reasoner's runtime and its training."""
from __future__ import annotations

import re

import numpy as np

VALUE_TYPES = ["date_day", "date_month", "date_year", "number", "text", "bool"]
EXTRACT_TAGS = ["O", "B-ENT", "I-ENT", "B-ATTR", "I-ATTR", "B-VAL", "I-VAL"]
CUES = ["LOOKUP", "HOME", "AGE", "SINCE", "UNTIL", "COUNT"]
PLAN_TAGS = ["O"] + [f"{p}-{c}" for c in CUES for p in ("B", "I")] + \
    ["B-ENT", "I-ENT", "B-ATTR", "I-ATTR"]

# first-person words name the speaker, who is the entity "user" in every fact and goal
FIRST_PERSON_WORDS = frozenset({"i", "me", "my", "mine", "myself"})
USER_ENTITY = "user"


def canonical_entity(norm: str) -> str:
    """Entity text (lower-cased words) to the entity name the reasoner stores."""
    return USER_ENTITY if norm in FIRST_PERSON_WORDS else norm


MONTH_INDEX = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


KIND = {"LOOKUP": "lookup", "HOME": "home", "AGE": "age", "SINCE": "since", "UNTIL": "until",
        "COUNT": "count"}
KEEP_ATTR = {"lookup", "since", "until", "count"}


def norm_words(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.lower()))


def parse_value(text: str, cls: str) -> tuple[str, str] | None:
    """Normalise a value span's text for its predicted class. Returns (canonical, unit)."""
    s = re.sub(r"\s+", " ", text.strip())
    s = re.sub(r"\s+,", ",", s)
    if cls == "date_day":
        s = re.sub(r"\s*-\s*", "-", s)
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
        if m:
            return f"{int(m[1]):04d}-{int(m[2]):02d}-{int(m[3]):02d}", ""
        m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?(?: of)? ([A-Za-z]+)\.? (\d{4})", s)
        if m and m[2][:3].lower() in MONTH_INDEX:
            return f"{int(m[3]):04d}-{MONTH_INDEX[m[2][:3].lower()]:02d}-{int(m[1]):02d}", ""
        m = re.fullmatch(r"([A-Za-z]+)\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", s)
        if m and m[1][:3].lower() in MONTH_INDEX:
            return f"{int(m[3]):04d}-{MONTH_INDEX[m[1][:3].lower()]:02d}-{int(m[2]):02d}", ""
        return None
    if cls == "date_month":
        s = re.sub(r"\s*-\s*", "-", s)
        m = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
        if m:
            return f"{int(m[1]):04d}-{int(m[2]):02d}", ""
        m = re.fullmatch(r"([A-Za-z]+)\.? (\d{4})", s)
        if m and m[1][:3].lower() in MONTH_INDEX:
            return f"{int(m[2]):04d}-{MONTH_INDEX[m[1][:3].lower()]:02d}", ""
        return None
    if cls == "date_year":
        return (s, "") if re.fullmatch(r"\d{4}", s) else None
    if cls == "number":
        m = re.fullmatch(r"(\d+(?:\.\d+)?) ?([A-Za-z]*)", s)
        if not m:
            return None
        return m[1], m[2]
    if cls == "text":
        return s.lower(), ""
    if cls == "bool":
        low = s.lower()
        if low in ("yes", "true"):
            return "true", ""
        if low in ("no", "false"):
            return "false", ""
        return None
    raise ValueError(cls)


def spans_of(tag_ids: list[int], probs: list[list[float]] | None):
    """BIO spans over tag indices with mean chosen-tag probability as confidence."""
    out = []
    i, n = 0, len(tag_ids)
    while i < n:
        name = EXTRACT_TAGS[tag_ids[i]]
        if name == "O":
            i += 1
            continue
        kind = name[2:]
        j = i + 1
        while j < n and EXTRACT_TAGS[tag_ids[j]] == f"I-{kind}":
            j += 1
        conf = 1.0
        if probs is not None:
            conf = float(np.mean([probs[k][tag_ids[k]] for k in range(i, j)]))
        out.append({"start": i, "end": j, "kind": kind, "conf": conf})
        i = j
    return out


def decode_facts(words: list[str], tags_p, types_p) -> list[dict]:
    """Turns per-word probabilities into facts with confidence (no threshold applied)."""
    n = len(words)
    tag_ids = [int(np.argmax(p)) if p is not None else 0 for p in tags_p]
    probs = [p if p is not None else [1.0] + [0.0] * (len(EXTRACT_TAGS) - 1) for p in tags_p]
    spans = spans_of(tag_ids, probs)
    # hyphenated words ("left - handed") are one unit: a span that starts right after "-"
    # takes the word before the hyphen too, when that word is untagged
    for s in spans:
        if s["kind"] in ("ATTR", "ENT"):
            while (s["start"] >= 2 and words[s["start"] - 1] == "-"
                   and tag_ids[s["start"] - 2] == 0):
                s["start"] -= 2
                s["conf"] = min(s["conf"], probs[s["start"]][0])
    ents = [s for s in spans if s["kind"] == "ENT"]
    attrs = [s for s in spans if s["kind"] == "ATTR"]
    vals = [s for s in spans if s["kind"] == "VAL"]

    def dist(a, b):
        return abs((a["start"] + a["end"]) / 2 - (b["start"] + b["end"]) / 2)

    def pick_owner(cands, v):
        # prefer the nearest span before the value (statements name the owner first);
        # fall back to the nearest span after it when none precedes
        before = [s for s in cands if s["end"] <= v["start"]]
        pool = before or cands
        return min(pool, key=lambda s: dist(s, v))

    facts = []
    for v in vals:
        idxs = range(v["start"], v["end"])
        tprobs = np.mean([types_p[k] for k in idxs if types_p[k] is not None], axis=0)
        tcls = int(np.argmax(tprobs))
        vtype = VALUE_TYPES[tcls]
        text = " ".join(words[k] for k in idxs)
        parsed = parse_value(text, vtype)
        if not ents or not attrs:
            continue
        e = pick_owner(ents, v)
        a = pick_owner(attrs, v)
        ent_text = " ".join(words[k] for k in range(e["start"], e["end"]))
        attr_text = " ".join(words[k] for k in range(a["start"], a["end"]))
        conf = min(e["conf"], a["conf"], v["conf"], float(tprobs[tcls]))
        facts.append({
            "entity": canonical_entity(norm_words(ent_text)), "attribute": norm_words(attr_text),
            "value_text": text, "vtype": vtype,
            "value": parsed[0] if parsed else None, "unit": parsed[1] if parsed else "",
            "parsed": parsed is not None, "conf": conf,
        })
    return facts


def decode_goals(words: list[str], tag_probs: list[list[float] | None], threshold: float):
    """Returns goals as dicts {kind, entity, attribute, conf} above the threshold."""
    n = len(words)
    tag_ids = [int(np.argmax(p)) if p is not None else 0 for p in tag_probs]
    probs = [p if p is not None else [1.0] + [0.0] * (len(PLAN_TAGS) - 1) for p in tag_probs]
    names = [PLAN_TAGS[i] for i in tag_ids]

    # cue spans
    cues = []
    i = 0
    while i < n:
        name = names[i]
        if name.startswith("B-") and name[2:] in CUES:
            kind_tag = name[2:]
            j = i + 1
            while j < n and names[j] == f"I-{kind_tag}":
                j += 1
            conf = float(np.mean([probs[k][tag_ids[k]] for k in range(i, j)]))
            cues.append((i, j, kind_tag, conf))
            i = j
        else:
            i += 1

    # ENT and ATTR spans, with the hyphen rule from model A
    spans = []
    for kind in ("ENT", "ATTR"):
        k = 0
        while k < n:
            if names[k] == f"B-{kind}" or names[k] == f"I-{kind}" and (k == 0 or names[k - 1] == "O"):
                s = k
                e = k + 1
                while e < n and names[e] == f"I-{kind}":
                    e += 1
                while s >= 2 and words[s - 1] == "-" and names[s - 2] == "O":
                    s -= 2
                spans.append((s, e, kind))
                k = e
            else:
                k += 1

    goals = []
    for idx, (cs, ce, kind_tag, conf) in enumerate(cues):
        end = cues[idx + 1][0] if idx + 1 < len(cues) else n
        region = [sp for sp in spans if sp[0] >= ce and sp[1] <= end]
        ent = next((sp for sp in region if sp[2] == "ENT"), None)
        attr = next((sp for sp in region if sp[2] == "ATTR"), None)
        kind = KIND[kind_tag]
        if ent is None:
            # every goal names an entity; a cue without one is a spurious cue
            continue
        goals.append({
            "kind": kind,
            "entity": canonical_entity(norm_words(" ".join(words[ent[0]:ent[1]])))
            if ent else None,
            "attribute": (norm_words(" ".join(words[attr[0]:attr[1]])) if attr else None)
            if kind in KEEP_ATTR else None,
            "conf": conf,
        })
    return [g for g in goals if g["conf"] >= threshold]
