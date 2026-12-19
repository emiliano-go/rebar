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
import json
import os
import random
import re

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

#: copy-episode shape; the study can shorten it to make exact copy learnable
#: for the small arm instead of measuring pure noise at every variant.
COPY_PAYLOAD = (8, 20)
COPY_LEN = (3, 6)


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


# ---- product-shaped suites --------------------------------------------

def gen_copy(rng, split="train", n=None):
    """Copy an exact byte span from the payload.

    The payload is random letters/digits, so no language prior can supply the
    answer: an EM here is a copy, and the answer CE is the copy CE. The
    requested span is given by offset and length, which also makes it a
    binding probe (position -> bytes), not only a repeat.
    """
    alphabet = ALPHA + DIGITS
    L = rng.randint(*COPY_PAYLOAD)
    text = "".join(rng.choice(alphabet) for _ in range(L))
    start = rng.randrange(0, max(1, L - 3))
    length = rng.randint(COPY_LEN[0], min(COPY_LEN[1], L - start))
    return {"copy": text}, "copy %d+%d?" % (start, length), text[start:start + length]


_ARGS = None


def _args_items():
    """The real command/value battery: tool, action and typed argument values.

    Loaded from tool_system/args_battery.json so the QA suite asks about the
    commands Rebar actually parses (expenses/meetings/notes with amounts,
    dates, times, people, items) instead of invented ones.
    """
    global _ARGS
    if _ARGS is None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        with open(os.path.join(root, "tool_system", "args_battery.json")) as fh:
            items = json.load(fh)["items"]
        _ARGS = [i for i in items if i.get("gold", {}).get("check")]
    return _ARGS


def _fmt_value(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _bucket(text, k=5):
    return sum(text.encode("utf-8")) % k


#: answer bucket reserved for held-out episodes: a train episode never asks
#: for a value in it, so a held-out answer string was never a training answer.
HELDOUT_BUCKET = 1


def gen_command_value(rng, split="train", n=None):
    """Bind a value to a command id, Rebar's own command/value vocabulary.

    The payload lists n commands with ids, tools, actions and typed fields;
    the question names one id and one field. A ``conflict`` episode repeats
    an id with one field changed later in the payload, so the answer is the
    later value (a counterfactual the context, not a prior, decides).
    Held-out rows are those whose target value falls in a reserved hash
    bucket, so a held-out answer was never a training answer.
    """
    items = _args_items()
    want = None if split == "train" else HELDOUT_BUCKET
    rows = target = field = alt = None
    value = ""
    for _ in range(400):
        rows = rng.sample(items, rng.randint(3, 6))
        target = rng.choice(rows)
        field = rng.choice(sorted(target["gold"]["check"]))
        value = _fmt_value(target["gold"]["check"][field])
        alt = None
        if rng.random() < 0.35:
            alt = dict(target["gold"]["check"])
            new = _value(rng) if isinstance(alt[field], str) else \
                float(rng.randint(2, 90))
            alt[field] = new
            value = _fmt_value(new)
        bucket = _bucket(field + "=" + value) % 5
        if (want is None and bucket != HELDOUT_BUCKET) or bucket == want:
            break
    else:
        raise RuntimeError("no %s episode for bucket %r after 400 draws"
                           % (split, want))
    cmds = []
    for i, row in enumerate(rows):
        check = row["gold"]["check"]
        cmds.append({"id": "c%d" % (i + 1), "tool": row["gold"]["tool"],
                     "action": row["gold"]["action"],
                     "fields": {k: _fmt_value(v) for k, v in check.items()}})
    tid = cmds[rows.index(target)]["id"]
    if alt is not None:
        cmds.append({"id": tid, "tool": target["gold"]["tool"],
                     "action": target["gold"]["action"],
                     "fields": {k: _fmt_value(v) for k, v in alt.items()}})
    return ({"commands": cmds}, "%s %s?" % (tid, field), value)


TASKS = {
    "mqar": gen_mqar,
    "fact_recall": gen_fact_recall,
    "structured": gen_structured,
    "span": gen_span,
    "multihop": gen_multihop,
    "update": gen_update,
    "copy": gen_copy,
    "command_value": gen_command_value,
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
    if ctx.get("commands"):
        parts.append("cmds: " + "; ".join(
            "%s %s %s %s" % (c["id"], c["tool"], c["action"],
                             " ".join("%s=%s" % kv for kv in c["fields"].items()))
            for c in ctx["commands"]))
    if ctx.get("copy"):
        parts.append("copy: " + ctx["copy"])
    return " ".join(parts)


def render_prompt(ctx, question):
    return render_context(ctx) + "\nq: " + question + "\na: "


_WORD = re.compile(r"[A-Za-z0-9_]+")


def locate_answer(ctx, question, answer):
    """Byte offset of ``answer`` inside the rendered ``ctx``.

    Used to supervise the pointer/copy head and to measure whether a
    variant's pointer looks at the right binding.  The question names the
    key, so among several occurrences of the answer the one whose nearest
    preceding question token sits latest in the payload wins: in
    ``c3 ... amount=7; c1 ... amount=9`` the ``amount`` that follows ``c3``
    is the right one.  The copy task is special because its question carries
    the offset directly.  Returns None when the answer cannot be located.
    """
    if not answer or not ctx:
        return None
    m = re.search(r"copy (\d+)\+(\d+)\?", question)
    if m:
        # the offset is into the copy payload, and render_context() prefixes it
        pre = ctx.find("copy: ")
        return (pre + len("copy: ") if pre >= 0 else 0) + int(m.group(1))
    cands = []
    for key in sorted(set(_WORD.findall(question)), key=len, reverse=True):
        for pat in (key + "=", key + " -> ", key + " is ", key + " was "):
            i = ctx.find(pat)
            while i >= 0:
                j = ctx.find(answer, i + len(pat))
                if j >= 0:
                    cands.append((i, j))
                i = ctx.find(pat, i + 1)
    if cands:
        return max(cands)[1]
    i = ctx.find(answer)
    return i if i >= 0 else None


def encode(text):
    return list(text.encode("utf-8"))


EOT = 256
