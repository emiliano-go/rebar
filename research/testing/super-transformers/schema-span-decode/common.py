"""Shared data, alignment and metric helpers for the SpanDecode test.

Everything here is experiment-only: the shipped model, decoder and benchmark
scorers are read, never edited.  Paths point at the existing 3.08M intent arm and
at saved BFCL/LME rows on this host.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (ROOT / "model", ROOT / "training", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from intent_build import TOOL_PREFIX  # noqa: E402
from constants import EOT  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
INTENT_DIR = "/data/ornith-byte/intent_v3d"
BFCL_SAVED = "/data/agent-work/tmp/bfcl-after2-r1.json"
BFCL_DATA = "/data/bfcl_v3"
LME_SAVED = "/data/agent-work/tmp/lme100-base.json"

TEMPLATE_N = 4
MAX_SPAN = 32


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_intent(root=INTENT_DIR):
    return (read_jsonl(os.path.join(root, "train.jsonl")),
            read_jsonl(os.path.join(root, "val.jsonl")))


def blen(text):
    return len(str(text).encode("utf-8"))


def encode_example(text, target):
    """[EOT] text TOOL_PREFIX target [10, EOT], and where the target starts.

    Query position for target byte k is ``target_start + k - 1``: the hidden
    state there predicts byte k (the model's causal next-byte convention).
    Source positions are ``0 .. target_start-1``.
    """
    tb = list(bytes(text, "utf-8"))
    gb = list(bytes(target, "utf-8"))
    ids = [EOT] + tb + list(TOOL_PREFIX) + gb + [10, EOT]
    prompt_end = 1 + len(tb) + len(TOOL_PREFIX)
    return ids, prompt_end, gb


def align_target_to_prompt(prompt: bytes, target: bytes, minlen: int = 2):
    """Map every target byte to a source position, or None.

    Longest matching blocks first (difflib), only blocks of ``minlen`` or more.
    This is the same kind of alignment the repo's pointer supervision uses; it
    is deliberately conservative and leaves ambiguous short coincidences out.
    """
    out = [None] * len(target)
    matcher = difflib.SequenceMatcher(None, prompt, target, autojunk=False)
    for a, b, n in matcher.get_matching_blocks():
        if n < minlen:
            continue
        for k in range(n):
            out[b + k] = a + k
    return out


def span_runs(mapping, max_len=MAX_SPAN):
    """(target_start, length, source_start) for contiguous copy runs >= 2."""
    runs = []
    i = 0
    n = len(mapping)
    while i < n:
        if mapping[i] is None:
            i += 1
            continue
        j = i + 1
        while (j < n and mapping[j] is not None
               and mapping[j] == mapping[j - 1] + 1 and j - i < max_len):
            j += 1
        if j - i >= 2:
            runs.append((i, j - i, mapping[i]))
        i = j
    return runs


def build_template_entries(targets, n=TEMPLATE_N):
    """The n-gram template dictionary, in deterministic byte order."""
    counts = Counter()
    for target in targets:
        b = bytes(target, "utf-8")
        counts.update(b[i:i + n] for i in range(len(b) - n + 1))
    return [g for g in sorted(counts) if counts[g] >= 1], counts


def template_ids(entries):
    return {g: i for i, g in enumerate(entries)}


def byte_pair_coverage(target: bytes, prompt: bytes):
    """Target bytes inside any verbatim substring of length >= 2."""
    covered = [False] * len(target)
    grams = {prompt[i:i + 2] for i in range(max(0, len(prompt) - 1))}
    for i in range(len(target) - 1):
        if target[i:i + 2] in grams:
            covered[i] = covered[i + 1] = True
    return sum(covered), len(target)


def greedy_cover(target: bytes, prompt: bytes, templates):
    """Greedy longest match: prompt copy first, then an n-gram template, else
    one fallback byte.  Returns (covered_bytes, template_bytes, pointer_bytes,
    fallback_bytes, n_steps)."""
    covered = 0
    n_tpl = n_ptr = n_fb = steps = 0
    i = 0
    while i < len(target):
        best = 0
        for j in range(len(prompt)):
            k = 0
            while (i + k < len(target) and j + k < len(prompt)
                   and target[i + k] == prompt[j + k]):
                k += 1
            if k > best:
                best = k
        take = best if best >= 2 else 0
        kind = "ptr"
        if not take and target[i:i + TEMPLATE_N] in templates:
            take = TEMPLATE_N
            kind = "tpl"
        if not take:
            take = 1
            kind = "byte"
        covered += min(take, len(target) - i)
        if kind == "ptr":
            n_ptr += take
        elif kind == "tpl":
            n_tpl += take
        else:
            n_fb += take
        i += take
        steps += 1
    return covered, n_tpl, n_ptr, n_fb, steps


def parse_segments(target: bytes, mapping, templates, max_len=MAX_SPAN):
    """Teacher segmentation into POINTER / TEMPLATE / BYTE actions.

    A copy run of length >= 2 is a pointer span; otherwise a matching n-gram is
    a template; otherwise one fallback byte.  Returns a list of
    ``(kind, start, length, source)``.
    """
    segs = []
    i = 0
    n = len(target)
    while i < n:
        if mapping[i] is not None:
            j = i + 1
            while (j < n and mapping[j] is not None
                   and mapping[j] == mapping[j - 1] + 1
                   and j - i < max_len):
                j += 1
            if j - i >= 2:
                segs.append(("ptr", i, j - i, mapping[i]))
                i = j
                continue
        g = target[i:i + TEMPLATE_N]
        if len(g) == TEMPLATE_N and g in templates:
            segs.append(("tpl", i, TEMPLATE_N, None))
            i += TEMPLATE_N
            continue
        segs.append(("byte", i, 1, None))
        i += 1
    return segs


def parse_segments_optimal(target: bytes, mapping, templates, max_len=MAX_SPAN):
    """Minimum-fallback segmentation by dynamic programming.

    The greedy parser above takes the first matching option, so a 4-byte
    template can consume the first byte of a longer copy run and make the
    fallback rate look worse than the grammar actually is.  This version tries
    every pointer length, every template, and the byte fallback, and minimises
    (fallback bytes, steps) over the whole target.  It is the honest ceiling for
    a given trie.
    """
    n = len(target)
    inf = (10 ** 9, 10 ** 9)
    best = [inf] * (n + 1)
    choice = [None] * (n + 1)
    best[n] = (0, 0)
    for i in range(n - 1, -1, -1):
        opts = []
        if mapping[i] is not None:
            j = i + 1
            while (j < n and mapping[j] is not None
                   and mapping[j] == mapping[j - 1] + 1 and j - i < max_len):
                j += 1
            for length in range(2, j - i + 1):
                fb, st = best[i + length]
                opts.append((fb, st + 1, 0, ("ptr", i, length, mapping[i])))
        if len(target[i:i + TEMPLATE_N]) == TEMPLATE_N and target[i:i + TEMPLATE_N] in templates:
            fb, st = best[i + TEMPLATE_N]
            opts.append((fb, st + 1, 1, ("tpl", i, TEMPLATE_N, None)))
        fb, st = best[i + 1]
        opts.append((fb + 1, st + 1, 2, ("byte", i, 1, None)))
        fb, st, _order, act = min(opts, key=lambda x: (x[0], x[1], x[2]))
        best[i] = (fb, st)
        choice[i] = act
    segs = []
    i = 0
    while i < n:
        act = choice[i]
        segs.append(act)
        i += act[2]
    return segs


def canonical_calls(calls):
    return json.dumps(calls, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compact_bfcl_prompt(instance):
    q = instance["question"][0][0]["content"]
    tools = []
    for fn in instance.get("function") or []:
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        tools.append("%s(%s)" % (fn.get("name", ""), ",".join(props)))
    return q + "\nTools: " + "; ".join(tools)


def _norm_value(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().strip("'\"")).casefold()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def _value_ok(pred, alternatives):
    alts = alternatives if isinstance(alternatives, list) else [alternatives]
    if pred is None:
        return any(a in ("", None) for a in alts)
    p = _norm_value(pred)
    for a in alts:
        if a in ("", None):
            continue
        if p == _norm_value(a):
            return True
    return False


def argument_em(calls, gold):
    """Fraction of gold calls whose every gold argument matches.

    Calls are matched by function name; duplicate names consume in order.  An
    empty argument list counts as a match when the gold call has no required
    value.  Returns (matched, total, all_calls_exact).
    """
    pool = list(calls or [])
    matched = 0
    total = 0
    all_exact = True
    for g in gold or []:
        for name, args in g.items():
            total += 1
            found = None
            for idx, cand in enumerate(pool):
                if name in cand:
                    found = idx
                    break
            if found is None:
                all_exact = False
                continue
            pred_args = pool.pop(found)[name] or {}
            ok = all(_value_ok(pred_args.get(k), v) for k, v in (args or {}).items())
            matched += int(ok)
            all_exact = all_exact and ok
    return matched, total, all_exact


def lme_prompt(row, max_bytes=512):
    source = str((row.get("result") or {}).get("source_text") or "")
    if not source:
        ev = (row.get("result") or {}).get("evidence") or []
        source = "\n".join(str(e.get("text", "")) for e in ev)
    question = str(row.get("question") or "")
    if len(source.encode()) > max_bytes - len(question.encode()) - 20:
        source = source.encode()[-(max_bytes - len(question.encode()) - 20):].decode("utf-8", "ignore")
    return (source + "\nQuestion: " + question).strip()


def norm_answer(s):
    if s is None:
        return ""
    s = str(s).strip().casefold()
    s = re.sub(r"[\s\.\,\;\:\!\?\"'`]+$", "", s)
    s = re.sub(r"^[\s\.\,\;\:\!\?\"'`]+", "", s)
    return re.sub(r"\s+", " ", s)


def em(pred, gold):
    return int(norm_answer(pred) == norm_answer(gold))


def load_model():
    from loader import load_arm
    model, ck = load_arm(CKPT)
    model.eval()
    return model, ck


def extract_hidden(model, examples, max_batch=16, budget=8192, progress=None):
    """Run the frozen arm once per example and return hidden states.

    ``examples`` are dicts with ``ids`` and ``prompt_end``.  Rows are grouped by
    length so padding is small.  Returns a list, in input order, of
    ``{"h": (T,d) float32, "prompt_end": int}``.
    """
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["ids"]))
    out = [None] * len(examples)
    # no_grad, not inference_mode: the cached tensors are later used as inputs
    # to a trainable probe, and inference tensors cannot be saved for backward.
    with torch.no_grad():
        at = 0
        while at < len(order):
            max_t = len(examples[order[at]]["ids"])
            bs = max(1, min(max_batch, budget // max(1, max_t)))
            chunk = order[at:at + bs]
            width = max(len(examples[i]["ids"]) for i in chunk)
            batch = torch.full((len(chunk), width), EOT, dtype=torch.long)
            for r, i in enumerate(chunk):
                ids = examples[i]["ids"]
                batch[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            _logits, _bank, hidden = model(batch, return_hidden=True)
            for r, i in enumerate(chunk):
                t = len(examples[i]["ids"])
                out[i] = {"h": hidden[r, :t].float().cpu(),
                          "prompt_end": examples[i]["prompt_end"]}
            at += len(chunk)
            if progress:
                progress(at, len(order))
    return out


def cache_hidden(path, examples, hidden):
    torch.save({"examples": examples, "hidden": hidden}, path)


def load_cached(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["examples"], d["hidden"]
