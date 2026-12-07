"""Dense tool routing - closed form, no training (Wall 3: coverage).

Every spec gets a sparse embedding built from hashed byte n-grams of
its name, description and field anchors; a query embeds the same way;
cosine scores them. This is the sthiti-inspired mechanism (an untrained
detector computed in closed form from a text vs ordinary text) applied
to routing, and the ToolRet/Tool-Retrieval-Bridge finding implemented:
vague instructions match semantics, not claimed keywords.

Policy (v1, augment - never replace): the doorman's keyword routing
stays the source of truth. The dense router fires ONLY when keyword
routing abstains with no hits at all; a top-1 above tau1 with a
top1-top2 margin above tau2 routes the request (note: dense_route).
Everything else abstains exactly as before.

New specs auto-enroll (coverage becomes emergent for routing):
ToolCtl computes the embedding at registration; no claiming pass, no
per-tool curation. Outcome updates (OATS-style: nudge a spec's
embedding toward the centroid of queries it historically served) are
deliberately v1.1 - measured first with the static closed form.
"""
import re

_DIM = 4096
_NGRAMS = (3, 4)
_W_NAME = 3.0      # name n-grams are the handle: they dominate
_W_DESC = 1.0
_W_ANCHOR = 2.0

_WORD = re.compile(r"[a-z0-9]+")


def _ngrams(low):
    """Byte n-grams over word boundaries, space-joined words kept
    (a 3-gram may span a space inside the name: 'cal_cul_ate')."""
    out = []
    for w in _WORD.findall(low):
        b = " " + w + " "
        for n in _NGRAMS:
            for i in range(len(b) - n + 1):
                out.append(b[i:i + n])
    return out


def _hash(g):
    h = 2166136261
    for ch in g:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % _DIM


def embed_text(low):
    """Sparse embedding {dim: weight} of a query (lowercased)."""
    v = {}
    for g in _ngrams(low):
        d = _hash(g)
        v[d] = v.get(d, 0.0) + 1.0
    return v


def embed_spec(name, description, anchors):
    """Sparse embedding of a spec: name dominates, description dilutes,
    field anchors are second-class handles."""
    v = {}
    for txt, w in ((name, _W_NAME), (description or "", _W_DESC)):
        for g in _ngrams(txt.lower()):
            d = _hash(g)
            v[d] = v.get(d, 0.0) + w
    for a in anchors or []:
        for g in _ngrams(a.lower()):
            d = _hash(g)
            v[d] = v.get(d, 0.0) + _W_ANCHOR
    return v


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    dot = sum(w * b.get(d, 0.0) for d, w in a.items())
    if not dot:
        return 0.0
    na = sum(w * w for w in a.values()) ** 0.5
    nb = sum(w * w for w in b.values()) ** 0.5
    return dot / (na * nb)


def spec_anchors(t):
    """Field anchor words from a spec's declared fields (number@x,
    value@x, boolean@x -> x)."""
    out = []
    for ty in (t.get("fields") or {}).values():
        if isinstance(ty, str) and "@" in ty:
            a = ty.split("@", 1)[1]
            if a:
                out.append(a)
    return out


def build_index(tools):
    """{tool_name: sparse_embedding} for the whole registry."""
    idx = {}
    for name, t in tools.items():
        idx[name] = embed_spec(name, t.get("description", ""),
                              spec_anchors(t))
    return idx


def route(low, idx, tau1=0.22, tau2=0.045):
    """(tool | None, margin). None keeps the doorman's refusal."""
    q = embed_text(low)
    scores = sorted(((cosine(q, emb), name) for name, emb in idx.items()),
                    reverse=True)
    if not scores:
        return None, 0.0
    top_s, top = scores[0]
    runner_s = scores[1][0] if len(scores) > 1 else 0.0
    if top_s < tau1 or (top_s - runner_s) < tau2:
        return None, top_s - runner_s
    return top, top_s - runner_s
