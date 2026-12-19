"""Synthetic organ-context episodes for the fusion injector experiment.

An episode is (organ context, question, answer). The organ context is the
payload a retrieval/facts layer would hand the core: typed values, not prose.

    facts   [{"key": k, "value": v}]        the facts graph
    spans   [{"id": s, "text": t}]          retrieval spans
    values  {field: value}                 structured record values

The same episode is rendered two ways:

    render_context(ctx)   the organ payload as bytes (memory input / prompt)
    question + answer     the decoder side

Splits: ``train`` draws entities and templates from the training pools;
``heldout`` draws from disjoint pools and can switch on task families that
never appear in training (multi-hop, conflict/update). Values are random
strings so an answer can only come from the context, never from a prior.
"""
import random

ALPHA = "abcdefghjkmnpqrstuvwxyz"
DIGITS = "23456789"

ADJ = ["amber", "violet", "bronze", "crimson", "olive", "ivory",
       "indigo", "scarlet", "teal", "azure", "copper", "slate"]

NOUNS_TRAIN = ["harbor", "quartz", "lantern", "meadow", "cipher", "orchard",
               "summit", "willow", "ember", "falcon", "garnet", "thistle"]
NOUNS_HELD = ["vellum", "obsidian", "tundra", "marigold", "cobalt", "sable",
              "pinecrest", "aurora", "basalt", "juniper", "meridian", "zephyr"]

FIELDS_TRAIN = ["owner", "seat", "badge", "route", "vault", "contact"]
FIELDS_HELD = ["warden", "berth", "sigil", "conduit", "relay", "depot"]

TEMPLATES_TRAIN = [
    "what is {k}?",
    "which value is stored for {k}?",
    "recall {k}.",
]
TEMPLATES_HELD = [
    "tell me the value bound to {k}.",
    "{k} maps to what?",
    "look up {k} and report it.",
]


def _word(rng, pool):
    return rng.choice(pool) + "_" + "".join(rng.choice(DIGITS) for _ in range(2))


HARD_VALUES = False

#: facts per fact-recall episode (lo, hi); a curriculum raises it.
FACT_RANGE = (3, 6)


def _value(rng, n=5):
    """A value drawn from a 100-item compound vocabulary.

    Default: adjective_number ("amber_26"). Every value is a plausible byte
    string but only one is bound to a key, so the answer still has to come
    from the context; the vocabulary just keeps copying learnable for a 3M
    frozen byte model. HARD_VALUES switches to random 5-byte strings, which
    need a copy mechanism rather than an LM prior.
    """
    if HARD_VALUES:
        return "".join(rng.choice(ALPHA) for _ in range(n))
    return rng.choice(ADJ) + "_" + "".join(rng.choice(DIGITS) for _ in range(2))


def _facts(rng, n, pool):
    keys = []
    while len(keys) < n:
        k = _word(rng, pool)
        if k not in keys:
            keys.append(k)
    return [{"key": k, "value": _value(rng)} for k in keys]


def _question(rng, key, split):
    tpl = rng.choice(TEMPLATES_TRAIN if split == "train" else TEMPLATES_HELD)
    return tpl.format(k=key)


def gen_fact_recall(rng, split="train", n=None):
    pool = NOUNS_TRAIN if split == "train" else NOUNS_HELD
    n = n or rng.randint(*FACT_RANGE)
    facts = _facts(rng, n, pool)
    row = rng.choice(facts)
    return ({"facts": facts}, _question(rng, row["key"], split), row["value"])


def gen_structured(rng, split="train", n=None):
    fields = FIELDS_TRAIN if split == "train" else FIELDS_HELD
    n = n or rng.randint(2, 4)
    keys = rng.sample(fields, n)
    rec = {k: _value(rng) for k in keys}
    ask = rng.choice(keys)
    ctx = {"values": rec}
    tpl = "what is the {k}?" if split == "train" else "{k}: which value?"
    return ctx, tpl.format(k=ask), rec[ask]


def gen_span(rng, split="train", n=None):
    pool = NOUNS_TRAIN if split == "train" else NOUNS_HELD
    n = n or rng.randint(2, 4)
    spans = []
    target = None
    for i in range(n):
        k = _word(rng, pool)
        v = _value(rng)
        text = rng.choice([
            "the {k} is recorded as {v}",
            "{k} was set to {v} on file",
            "note: {k} -> {v}",
        ]).format(k=k, v=v)
        spans.append({"id": "s%d" % (i + 1), "text": text})
        if target is None or rng.random() < 0.5:
            target = (k, v)
    k, v = target
    return ({"spans": spans}, _question(rng, k, split), v)


def gen_multihop(rng, split="heldout"):
    """a -> b -> c: the answer needs two facts joined, never one lookup."""
    pool = NOUNS_TRAIN if split == "train" else NOUNS_HELD
    k1, k2 = _word(rng, pool), _word(rng, pool)
    v1, v2 = _value(rng), _value(rng)
    facts = [{"key": k1, "value": k2}, {"key": k2, "value": v2}]
    # distractor
    facts.append({"key": _word(rng, pool), "value": _value(rng)})
    rng.shuffle(facts)
    return ({"facts": facts}, "what is the value of the value of %s?" % k1, v2)


def gen_update(rng, split="heldout"):
    """The same key twice: the later fact wins (memory update)."""
    pool = NOUNS_TRAIN if split == "train" else NOUNS_HELD
    k = _word(rng, pool)
    old, new = _value(rng), _value(rng)
    facts = [{"key": k, "value": old},
             {"key": _word(rng, pool), "value": _value(rng)},
             {"key": k, "value": new}]
    return ({"facts": facts}, _question(rng, k, split), new)


MQAR_PAIRS = 4
_MQAR_KEYS = ("abcde", "fghij")
_MQAR_VALS = ("vwxyz", "pqrst")


def gen_mqar(rng, split="train", n=None):
    """Byte-level associative recall, the capacity probe the architecture
    already has (training/mqar_probe.py), in organ-context form.

    Keys and values are single bytes from disjoint alphabets, so a value can
    never be mistaken for a key and the only way to answer is to bind the
    queried key to the byte stored beside it.
    """
    n = n or MQAR_PAIRS
    si = 0 if split == "train" else 1
    ks = rng.sample(_MQAR_KEYS[si], n)
    vs = [rng.choice(_MQAR_VALS[si]) for _ in ks]
    facts = [{"key": k, "value": v} for k, v in zip(ks, vs)]
    i = rng.randrange(n)
    return {"facts": facts}, "what is %s?" % ks[i], vs[i]


TASKS = {
    "mqar": gen_mqar,
    "fact_recall": gen_fact_recall,
    "structured": gen_structured,
    "span": gen_span,
    "multihop": gen_multihop,
    "update": gen_update,
}
TRAIN_TASKS = ("fact_recall", "structured", "span")
PROBE_TASKS = ("mqar",)
TRANSFER_TASKS = ("multihop", "update")


def gen_episode(rng, task, split="train"):
    return TASKS[task](rng, split=split)


# ---- rendering ---------------------------------------------------------

def render_context(ctx):
    """The organ payload as bytes: deterministic, compact, typed."""
    parts = []
    if ctx.get("facts"):
        parts.append("facts: " + "; ".join(
            "%s=%s" % (f["key"], f["value"]) for f in ctx["facts"]))
    if ctx.get("spans"):
        parts.append("spans: " + " | ".join(
            "[%s] %s" % (s["id"], s["text"]) for s in ctx["spans"]))
    if ctx.get("values"):
        parts.append("values: " + "; ".join(
            "%s=%s" % (k, v) for k, v in ctx["values"].items()))
    return " ".join(parts)


def render_prompt(ctx, question):
    return render_context(ctx) + "\nq: " + question + "\na: "


def encode(text):
    return list(text.encode("utf-8"))


EOT = 256
