"""Fine-tune rebar8_v6_clean.pt as the intent decoder (build-order item 2).

Task: messy user text -> canonical doorman command, byte-level SFT. The skill
must live in WEIGHTS (the shipped-skill doctrine), so the persistent index is
OFF both here and at inference: canonical commands repeat heavily across
training streams and a live index would become load-bearing, which a fresh
session would not reproduce.

Stream format (matches intent_decode.py exactly):
  [EOT] <text> \n tool> <target> \n [EOT] <text> \n tool> <target> \n ...

Eval during training: val CE + greedy-decode exact accuracy on held-out
examples (the metric that matters; CE is only a proxy).
"""
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import argparse
import hashlib
import json
import ledger
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6, PersistentIndex, SummaryConv, recon_term  # noqa: E402

EOT = 256
TOOL_PREFIX = b"\ntool> "
DATA = "/data/ornith-byte/intent"


def load_report(missing, unexpected):
    """What a checkpoint did not supply, and what it carried that was dropped.

    Both directions, because they mean different things and only one of them was ever
    printed. A missing parameter is a parameter that starts from initialisation, which is
    legitimate for a successor whose checkpoint predates the mechanism - the 16,384 stage's
    compressor began cold against an 8,192 checkpoint that has none - but it is a fact about
    the run, and the reconstruction column cannot be read without it: a reader who does not
    know the compressor started at init cannot tell a mechanism that plateaued from one that
    was handed warm weights.

    Unexpected keys were printed as "ok, index grafts" for years because index grafts were
    the only source of them. That was an assumption wearing a label, and the label made it
    invisible: a renamed or retired tensor announced itself as fine. Named here instead.
    """
    lines = []
    if missing:
        lines.append("missing from the checkpoint, starting cold: %d %s"
                     % (len(missing), sorted(missing)[:4]))
    if unexpected:
        lines.append("unexpected in the checkpoint, dropped: %d %s"
                     % (len(unexpected), sorted(unexpected)[:4]))
    return lines


def migrate_conv_keys(missing, loaded, rate=None):
    """Missing keys a single-rate checkpoint supplied under the alias name.

    A multi-rate SummaryConv registers its construction-rate conv twice, as
    `conv` (the name every pre-multi-rate checkpoint carries) and as
    `convs.<rate>`. Loading such a file leaves the `convs.<rate>` spellings
    "missing" although the alias key loaded the very same parameter. Naming
    them cold would bury the one fact that matters - the compressor arrived -
    under a list of other rates' genuinely cold convs, so the migrated ones
    are separated here and reported as what they are.
    """
    fixed = []
    for k in missing:
        p = k.split(".")
        if len(p) >= 4 and p[:2] == ["summary_conv", "convs"] \
                and (rate is None or p[2] == str(int(rate))) \
                and ("summary_conv.conv." + ".".join(p[3:])) in loaded:
            fixed.append(k)
    return [k for k in missing if k not in fixed], fixed


def load_model(ckpt, dev, use_index=False, summary=0, rate=2, rates=None,
               copy_ngram=0, pointer_head=0):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = dict(levels=4, gdn2=True, use_index=use_index, exact_every=4,
              moe=True, zp=True, copy_ngram=int(copy_ngram or 0),
              pointer_head=int(pointer_head or 0))
    m = Rebar6(d=128, layers=8, **kw).to(dev)
    # A summarised carry has to exist before the state dict is loaded, not after.
    # strict=False turns a compressor built later into an "unexpected keys (ok,
    # index grafts)" line in a log, so a summarised checkpoint scored without this
    # reads as a model that truncates its carry rather than one that compresses it:
    # the weights are dropped, win_kv cuts at the bank width, and the number printed
    # is about a different model than the run. The two kwargs default to off, so
    # every existing caller stays bit-identical.
    if int(summary or 0) > 0:
        heads = max(1, int(getattr(m.blocks[0], "h", 1) or 1))
        m.summary_tiles = int(summary)
        m.summary_rate = int(rate or 2)
        m.summary_conv = SummaryConv(int(m.d) // heads, int(rate or 2),
                                     rates=rates).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if int(summary or 0) > 0:
        missing, migrated = migrate_conv_keys(missing, set(ck["model"]),
                                              rate=int(rate or 2))
        if migrated:
            print("compressor weights migrated from the single-rate keys: %d"
                  % len(migrated))
        m.migrated_params = migrated
    # Kept on the model as well as printed, because a caller that records the recipe can
    # then state which parameters started cold instead of leaving it in a log line.
    m.cold_params = sorted(missing)
    m.dropped_params = sorted(unexpected)
    for line in load_report(missing, unexpected):
        print(line)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    pidx = None
    if use_index:
        # index-graft variant: the session graft is live during training
        # (it updates from stream snapshots) and its trained state ships
        # with the checkpoint so eval/inference see the same graft.
        pidx = PersistentIndex(table_bits=18, d=128, device=dev)
        ix = ck.get("index") or {}
        if isinstance(ix, dict) and "table" in ix:
            pidx.table = ix["table"].to(dev)
            pidx.seen = ix["seen"].to(dev)
            print("persistent index: loaded from ckpt")
        else:
            print("persistent index: fresh (none in ckpt)")
    return m, ck, kw, pidx


def rows_digest(rows):
    """A short fingerprint of the exact rows a number was measured on.

    Two runs can agree on a percentage while disagreeing about the corpus behind it,
    and this program has already been fooled by that once: a score measured over rows
    whose text already normalised is not comparable with one measured over rows that
    had to be rewritten (plan section 2.18). The val file and a limit do pin the row
    set, but the pinning then lives only in the command line a person happened to type.
    The digest travels with the number instead, so a later reader checks the row set
    rather than trusting it.

    Rows are hashed as sorted JSON, so key order in the source file cannot change the
    fingerprint, and the digest is short enough to print on the same line as the count.
    """
    joined = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def carry_span(carry, slots=0, rate=2):
    """How many positions the carried bank can stand for.

    The bank is [sink][summaries][recent], and a summary slot is one key standing
    for `rate` evicted positions, so the reach is the real keys plus what the
    summaries represent. This is the number the refusal has to compare with the
    window. Without it compression could never buy reach, which is the only thing
    item 26d exists for, and the guard would refuse precisely the geometries in
    which a summary is load-bearing.
    """
    return (int(carry)
            + max(0, int(slots or 0)) * max(1, int(rate or 2)))


def check_reach(window, carry, slots=0, rate=2):
    """The sentence explaining a reach refusal, or None when the pair is legal.

    Returns a string rather than calling argparse so a gate can ask both
    directions without an argument parser in the way, which is the difference
    between a rule that is tested and a rule that is merely written down.
    """
    span = carry_span(carry, slots, rate)
    if span < int(window):
        return ("--carry %d plus %d summary slots at rate %d covers %d positions, "
                "below --window %d: the carried keys are the only route by which "
                "a byte reaches past its own tile, so a smaller bank turns every "
                "tile join into a discontinuity"
                % (int(carry), int(slots or 0), max(1, int(rate or 2)), span,
                   int(window)))
    return None


def cadence_warning(steps, save_every):
    """What a run loses by writing only its last checkpoint.

    The flag's own help has said for a while that saving only at the end is right for a
    smoke and wrong for a run measured in hours. What could not be answered from the
    record was whether a given run had passed it, and the first draft of this docstring
    answered wrongly: it said the 16,384 stage had been launched without a cadence. That
    process's own command line, still readable, says --save-every 500, and the absence of
    a note in its log proved nothing because this function did not exist when it loaded.
    A claim about a run, made from the run's record, is only as good as the fields that
    record actually has - which is the whole reason the cadence is a field now. Said at
    launch, where the person who can still pass the flag is looking, rather than found
    later by an empty directory.
    """
    if save_every or int(steps or 0) < 1000:
        return ""
    return ("%d steps and no --save-every: one checkpoint at the end, nothing to "
            "audit while it runs, and an interruption leaves nothing" % int(steps))


def set_geometry(model, window, carry=None, tile=0,
                 detach_carry=None, sink=None, summary=None, rate=None,
                 recon=None, ramp=None, rates=None, copy=None, pointer=None):
    """Put a reach on the model, in every name that carries it.

    The window is four names: the model's own `window`, each block's `window` (the mask
    reads that one), `win_kv` (the tile join reads that one) and `carry` (kept for the
    older builders). Setting some and not the others widens the mask and then drops the
    extra reach at the join, which reads as "the window did nothing" rather than as a
    half-set window.

    The fifth name is the carry's *graph*, which costs memory rather than reach. At the
    backward pass the join re-concatenates the carry into every tile, so a wide window
    retains one window's worth of keys once per tile - at `win_kv` 8,192 with 128 tiles
    that is 4.3 GB holding the same bytes over and over (model/v6.py, `detach_carry`).
    Cutting it is a recipe change with a learning consequence: the carry stays
    differentiable inside a tile and stops being differentiable across tiles, which is
    truncated backprop across the join rather than a different model. It travels here
    rather than in the trainer because it is geometry in the same sense the other four
    are, and `None` means "leave the model's own value", so a caller that does not ask is
    bit-identical to every run before this parameter existed.

    It lives in one place because the trainer and the scorer both need it, and two
    copies of this are how they drift - the scorer had its own copy of the four lines
    before this, which is how a checkpoint's geometry became askable at all (plan
    section 2.28). Returns the carry used, which is the window when none is given.
    """
    window = int(window)
    carry = int(carry or window)
    model.window = window
    model.carry = carry
    model.win_kv = carry
    for block in model.blocks:
        block.window = window
    if tile:
        model.tile = int(tile)
    if detach_carry is not None:
        model.detach_carry = bool(detach_carry)
    if sink is not None:
        # Keep this many of the *first* keys at the tile join, beside the most
        # recent ones (item 26c). 0 is the old truncation exactly, and leaving it
        # unset leaves whatever the checkpoint carried, so no existing run moves.
        model.sink_tiles = int(sink)
    if summary is not None:
        # Summarised carry (item 26d): how many pooled slots survive the join,
        # and how many evicted keys each one stands for. 0 is `keep_keys`
        # exactly, and leaving it unset leaves whatever the checkpoint carried,
        # so no existing run moves.
        model.summary_tiles = int(summary)
        model.summary_rate = int(rate or 2)
        model.recon_weight = float(recon or 0.0)
        # The compressor is a module on the model rather than a closure inside the
        # join, because the optimizer is built from model.parameters() a few lines
        # after this function returns: a module created lazily in forward would sit
        # outside that list, be trained by nothing, and the run would report the idea
        # failing when it was never wired. The channel count is the per-head width,
        # which is what the carry's last axis actually is; the model's own width is
        # heads times too large and fails inside the convolution.
        heads = max(1, int(getattr(model.blocks[0], "h", 1) or 1))
        hd = int(getattr(model, "d", 0)) // heads
        conv = SummaryConv(hd, int(rate or 2), rates=rates) \
            if int(summary) > 0 and hd > 0 else None
        model.summary_rates = sorted({int(r) for r in (rates or [])}) \
            if conv is not None else []
        if conv is not None:
            # A module built here is a module built on the CPU: the model was loaded
            # straight onto the card, so the first forward would meet cuda activations
            # and a float32 weight and refuse. Cheap to get right here, and a run
            # wasted to discover, which is how it was found.
            try:
                conv = conv.to(next(model.parameters()).device)
            except StopIteration:
                pass
        model.summary_conv = conv
    if recon:
        # A weight with nothing to reconstruct is a silent no-op: the flag is accepted,
        # the run proceeds, and the term the recipe claims is never computed. Better to
        # refuse than to produce a record that says the mechanism was on.
        if not int(getattr(model, "summary_tiles", 0) or 0):
            raise ValueError(
                "--recon-weight %.4f asks for a reconstruction loss over carried "
                "summaries and this model has none: pass --summary-tiles as well, or "
                "the term is never computed and the record would claim otherwise"
                % float(recon))
    if pointer is not None:
        # The learned pointer's parameters must exist before the optimizer,
        # for the same reason the compressor's and the copy strength's do.
        model.pointer_head = int(pointer)
        if int(pointer) and not hasattr(model, "ptr_q"):
            model.ptr_q = torch.nn.Linear(int(model.d), int(model.d), bias=False)
            model.ptr_k = torch.nn.Linear(int(model.d), int(model.d), bias=False)
            model.ptr_gate = torch.nn.Linear(int(model.d), 1)
            torch.nn.init.constant_(model.ptr_gate.bias, 2.0)
            dev0 = next(model.parameters()).device
            model.ptr_q.to(dev0); model.ptr_k.to(dev0); model.ptr_gate.to(dev0)
    if copy is not None:
        if not 0 <= int(copy) <= 8:
            raise ValueError("--copy-ngram %d is outside 1..8 (0 is off): the "
                             "folding behind the match is int64 and wider "
                             "n-grams alias" % int(copy))
        # The hardwired induction bias (model/v6.py copy_candidates). The
        # strength parameter is registered here, before the optimizer is
        # built, for the same reason the compressor is: a module created
        # lazily in forward is trained by nothing.
        model.copy_ngram = int(copy)
        if int(copy) > 0 and not hasattr(model, "copy_beta"):
            model.copy_beta = torch.nn.Parameter(torch.tensor(30.0))
    if rates:
        # Rates with no slots to summarise are the same silent no-op: the record
        # would claim a randomised ratio over a carry that does not exist.
        if not int(getattr(model, "summary_tiles", 0) or 0):
            raise ValueError(
                "--summary-rates %s asks to randomise the compression ratio and "
                "this model carries no summaries: pass --summary-tiles as well, "
                "or the ratios are never deployed" % (list(rates),))
    if ramp:
        # Same class of mistake as a reconstruction weight with no summaries: the flag
        # is accepted, the run proceeds, and the schedule the record claims never
        # happens. The cap is taken from wherever summary_tiles now stands, because a
        # resumed checkpoint carries its own.
        cap = int(getattr(model, "summary_tiles", 0) or 0)
        if cap <= 0:
            raise ValueError(
                "--summary-ramp %d asks to open a slot budget over time and this model "
                "carries none: pass --summary-tiles as well, or the ramp is never "
                "applied and the record would claim otherwise" % int(ramp))
        model.summary_tiles_cap = cap
        model.summary_ramp = int(ramp)
    return carry

def summary_schedule(step, cap, ramp=0):
    """How many summaries a step carries.

    Proteus: a static bottleneck lets early bytes sit in the state before the compressor
    can write anything worth carrying, so the budget is held tight while it learns and
    opened afterwards, at no extra cost. Held to the rule every switch here follows - a
    schedule nobody asked for returns the cap unchanged, and a cap of zero stays zero
    rather than becoming a slot the join would carry empty.
    """
    cap = int(cap or 0)
    if cap <= 0:
        return 0
    ramp = int(ramp or 0)
    if ramp <= 0 or step >= ramp:
        return cap
    grown = 1 + (cap - 1) * max(0, int(step) - 1) // max(1, ramp - 1)
    return int(min(cap, max(1, grown)))


def enc(row):
    b = bytes(row["text"], "utf-8") + TOOL_PREFIX + bytes(row["target"], "utf-8")
    return list(b) + [10, EOT]


def weights_sha256(model):
    """A digest of the weights, so two runs can be compared with one kept.

    The tensors are hashed rather than the checkpoint file, because torch.save
    writes a zip archive with timestamps: two byte-identical models produce two
    different files, and a gate that compared files would never pass.

    Accepts a model or a plain state dict, so a run record can be checked
    against the checkpoint on disk rather than trusted as written.
    """
    digest = hashlib.sha256()
    state = model.state_dict() if hasattr(model, "state_dict") else model
    for name in sorted(state):
        shape = tuple(state[name].shape)
        flat = state[name].detach().to("cpu").contiguous().reshape(-1)
        digest.update(name.encode("utf-8"))
        digest.update(str(shape).encode("utf-8"))
        digest.update(flat.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def build_streams(path, seq_len, rng):
    rows = [json.loads(l) for l in open(path)]
    ids_pool = []
    for r in rows:
        ids_pool.append(enc(r))
    streams = []
    cur = [EOT]
    i = 0
    while True:
        if i >= len(ids_pool) and len(cur) > 1:
            if len(cur) < seq_len:
                cur = cur + [EOT] * (seq_len - len(cur))
            streams.append(cur[:seq_len])
            break
        ex = ids_pool[i]
        i += 1
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                cur = cur + [EOT] * (seq_len - len(cur))
                streams.append(cur[:seq_len])
            cur = [EOT]
        cur = cur + ex
    return streams, rows


def long_budget(seq, question, target, window=0):
    """Bytes of document that fit in one long example, exactly.

    The layout is [EOT] doc \\n question \\ntool> target \\n [EOT], so the budget is
    whatever is left after the parts that cannot be dropped. A budget below the
    minimum means the question and the target alone do not fit, and the caller
    drops the row rather than teaching a truncated command.

    `window` is the reach, and it binds before the sequence does: the question
    sits at the end of the example, so a document longer than the window minus
    the question puts the answer-bearing line further back than the model can
    attend. The first S2 attempt used the sequence as the budget, which left
    about half its draws showing an answer it could not see - training a model to
    answer from nothing, and then reading the result as if it were about reach.
    """
    used = 1 + 1 + len(question) + len(TOOL_PREFIX) + len(target) + 2
    room = seq - used
    if window:
        room = min(room, window - len(question) - 1 - len(TOOL_PREFIX))
    return room


def long_slice(doc, budget, at, rng):
    """The document window one long example is built from.

    Split out from long_example so the window can be checked directly: a reader
    shown page one of a 30 KB lease never learns to reach the end of one, and a
    reader shown only the page before the question never learns to search. With
    `at` the window is placed so the answer sits at a uniformly drawn depth
    inside it; without one (control and negative rows) it takes the tail, which
    is what the eval shows the decoder for the same row.
    """
    if at is None:
        return doc[-budget:] if len(doc) > budget else doc
    at = max(0, min(int(at), max(0, len(doc) - 1)))
    deep = min(len(doc), budget)
    lo = max(0, at - deep + 1)
    hi = min(at, max(0, len(doc) - deep))
    start = rng.randint(lo, hi) if hi >= lo else lo
    return doc[start:start + deep]


def value_mask(body, prompt_len, values):
    """One on the target bytes that had to be read out of the document.

    The template around the answer is 27 of the target's 35 bytes and the stage
    already knows it, so a loss over the whole target spends most of its gradient
    there - the same dilution item 10 measured at short range, where the model
    learned the shape of a command and never the value inside it. This asks for
    the value alone: the price, the item, the person with the day, whichever
    bytes the generator says were read out of the page. The two bytes that end
    the target stay supervised so the stage still learns where a command stops.

    None when the row has nothing to read - a control or a negative - because the
    caller then keeps the whole target: those rows exist to hold the echo and the
    abstain behaviour, and asking them for a value they do not contain would
    leave them with no gradient at all.
    """
    spans = []
    blob = bytes(body)   # the body arrives as byte values, one per position
    for value in values or ():
        needle = str(value).encode("utf-8")
        if not needle:
            continue
        at = blob.find(needle)
        while at >= 0:
            spans.append((at, at + len(needle)))
            at = blob.find(needle, at + 1)
    if not spans:
        return None
    mask = [0] * (prompt_len + len(body) + 2)
    for start, end in spans:
        for i in range(start, end):
            mask[prompt_len + i] = 1
    mask[-2] = mask[-1] = 1
    return mask


def long_example(row, seq, rng, window=0, value_only=False):
    """One long-document example and its loss mask, or None if it cannot fit.

    The mask is one on the target bytes and on the two bytes that end them, and
    zero everywhere else. The document is context to read, not text to learn to
    write: supervising it would spend most of the gradient on leases and notices,
    which is both most of the bytes and none of the task. `value_only` narrows
    the same mask again, to the bytes that were read, where the corpus recorded
    them.
    """
    doc = row.get("text", "")
    question = row.get("question", "")
    target = row.get("target", "")
    budget = long_budget(seq, question, target, window)
    if budget < 16:
        return None
    tail = long_slice(doc, budget, row.get("answer_at"), rng)
    prompt = (list(tail.encode("utf-8")) + [10]
              + list(question.encode("utf-8")) + list(TOOL_PREFIX))
    body = list(target.encode("utf-8"))
    ids = [EOT] + prompt + body + [10, EOT]
    # position j predicts ids[j+1], so the first supervised position is the last
    # prompt byte's position and the run of ones is the target plus its terminator
    mask = [0] * len(prompt) + [1] * (len(body) + 2)
    if value_only:
        asked = value_mask(body, len(prompt), row.get("values"))
        if asked is not None:
            mask = asked
    if len(ids) > seq:
        return None
    ids = ids + [EOT] * (seq - len(ids))
    mask = mask + [0] * (seq - 1 - len(mask))
    return ids, mask


def long_pool(path, seq, rng, window=0, value_only=False):
    """Every row of a long-document corpus as (ids, mask).

    Returns the pool, the row count and how many rows did not fit, so a run
    record can say "1,600 of 1,605" instead of quietly training on fewer
    documents than it claims.
    """
    rows = [json.loads(l) for l in open(path)]
    pool, skipped = [], 0
    for row in rows:
        made = long_example(row, seq, rng, window, value_only)
        if made is None:
            skipped += 1
            continue
        pool.append(made)
    return pool, len(rows), skipped


def decode_once(model, text, dev, pidx=None, max_new=200):
    """Inference decode: EOT + text + '\\ntool> ' -> greedy until EOT/\\n."""
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([prompt + out], device=dev, dtype=torch.long)
            logits, _ = model(ids, ids_cpu=ids.cpu(),
                              persistent_index=pidx)
            nxt = int(logits[0, -1].argmax())
            if nxt == EOT or nxt == 10:
                break
            if nxt >= 256:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace")


def masked_loss(logits, ids, mask):
    """Cross-entropy where every sample counts once, however much of it is scored.

    A replayed short pair is scored on every one of the thousand-odd positions in
    its packed stream; a long document is scored on the thirty-five bytes of its
    answer. Averaging over scored positions therefore gives the document about
    three per cent of the gradient, and at that weight "the model cannot read" is
    unfalsifiable — the recipe would have decided it before the model was asked.
    Averaging the per-sample means instead gives each sample the same weight.

    It also leaves the short-only recipe exactly as it was: when every sample has
    the same number of scored positions, the mean of the per-sample means is the
    old mean. The gate holds that.
    """
    got = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                          ids[:, 1:].reshape(-1), reduction="none")
    got = got.view(ids.shape[0], -1)
    weight = mask.float()
    per_sample = (got * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
    return per_sample.mean()


def chunked_logits(model, ids, chunk, pidx):
    """Logits for a window longer than one call, cut at chunk boundaries.

    `state` and `state_out` are the model's own contract for continuing a window,
    so the carry crosses each boundary detached and the next chunk starts where
    the last ended - the same scan a decode loop runs. Without a chunk this is the
    plain call, which is what every earlier run used.
    """
    if not chunk:
        return model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)[0]
    state, out = {}, []
    for at in range(0, ids.shape[1], chunk):
        piece = ids[:, at:at + chunk]
        got, _ = model(piece, ids_cpu=piece.cpu(), persistent_index=pidx,
                       state=state, state_out=state)
        out.append(got)
    return torch.cat(out, dim=1)


def aligned_chunk(chunk, tile):
    """`chunk` when the grafts can carry it across the join, else a launch-time refusal.

    The state a chunk hands to the next one is tile-keyed, so a chunk that does not end
    on a tile boundary is not a smaller graph - it is a state the model refuses. That was
    measured rather than assumed: `cost_probe --chunk 256 --tile 512` at window 32,768
    raised "state of a tile-keyed graft must be tile-aligned: t=256 tile=512" from
    `model/v6.py` while sweeping chunk shapes (plan section 2.46). The refusal is correct
    and it arrives too late - a run has already loaded its data and built its streams by
    the time the first step asks - so the same rule is asked here, before the model sees
    a byte. `chunk` 0 is one call for the whole window and has no join, so it is legal at
    any tile.
    """
    chunk, tile = int(chunk or 0), int(tile or 0)
    if chunk and tile and chunk % tile:
        raise SystemExit(
            "--chunk %d is not a multiple of the tile %d: the state a chunk hands "
            "across its join is tile-keyed, so the model refuses a chunk that does not "
            "end on a tile boundary instead of stepping it" % (chunk, tile))
    return chunk


def chunked_loss(model, batch, mask, chunk, pidx):
    """One step's loss with the forward cut into graph boundaries.

    A window is not a call. The peak of a step is 17-40 MB for every tile of graph
    it holds, so 8,192 bytes in one call dies at 7 GiB where the same window cut
    into 1,024-byte pieces costs 0.78 GB (plan sections 2.21 and 2.22). The cut is
    worth having only if it is loss-neutral, so this reproduces `masked_loss`
    rather than approximating it: the per-sample reach is counted from the mask
    before the model runs, each chunk adds its share of the same per-sample mean,
    and the backward runs per chunk so no chunk's graph outlives its own share.

    Logits at position p predict byte p+1, so a chunk covering [at, to) scores
    targets at+1..to through all of its logits, and the next chunk starts at `to`:
    every target is scored exactly once with no overlap. The window's last byte
    has no successor to score it, which is the same byte `masked_loss` cannot
    score either.
    """
    B, T = batch.shape
    reach = mask.float().sum(dim=1).clamp(min=1)
    state = {}
    total = torch.zeros((), device=batch.device)
    parts, sizes = [], []
    for at in range(0, T - 1, chunk):
        to = min(at + chunk, T - 1)
        if to <= at:
            break
        piece = batch[:, at:to]
        logits, _ = model(piece, ids_cpu=piece.cpu(), persistent_index=pidx,
                          state=state, state_out=state)
        ys = batch[:, at + 1:min(to + 1, T)]
        got = F.cross_entropy(logits[:, :ys.shape[1]].reshape(-1, 260).float(),
                              ys.reshape(-1), reduction="none")
        got = got.view(B, -1)
        w = mask[:, at:at + got.shape[1]].float()
        share = ((got * w).sum(dim=1) / reach).mean()
        # The reconstruction term joins the backward but not the reported loss: it is
        # the same optimisation step, and a loss column that silently included it
        # could not be compared with any run that came before. Whether it was on is a
        # recipe field on the record instead, and recon_term returns None when the
        # weight is zero, so nothing here fires unless a caller asked for it.
        term = recon_term(getattr(model, "recon_weight", 0.0),
                          getattr(model, "recon_parts", None))
        # The reconstruction column is a step's number, not a chunk's. The forward
        # resets its accumulator on every call, so keeping only what the last chunk
        # left would report one chunk's joins as the whole step's evidence - and the
        # last chunk of a window is the one holding the fewest evicted positions. The
        # term still joins each chunk's own backward above; this only collects the
        # values the column is read from.
        parts.extend(p.detach() for p in
                     (getattr(model, "recon_parts", None) or []))
        sizes.extend(getattr(model, "recon_sizes", None) or [])
        (share + term if term is not None else share).backward()
        total = total + share.detach()
    model.recon_parts = parts
    model.recon_sizes = sizes
    return total


def run_record(a, model, carry, dev, long_rows, kind, base=(None, None),
               measured=None):
    """One row about a run, at the moment it starts or the moment it ends.

    A run that records itself only when it finishes is invisible to every tool that
    would audit it while it runs, and the S-stage job is five hours long: it had no row
    in the log at all until its last step, so `skill_curve` - which reads a run's target
    from this log rather than guessing it - could not draw a curve for the run it was
    written to watch, and the standing instruction to read the tail of the log could not
    see the job that mattered. So there are two events and one shape: `kind` says which
    one this is, and every key the end row fills in is present and None on the start row,
    so a reader cannot crash on a live run and cannot mistake an unfinished one for a
    finished one. The end record stays the authority on how the run went; the start
    record says what it was asked for, while that is still all there is to say. The
    field is `kind` and not a second name for the same idea: the evals, the gates and the
    copy-ceiling rows have said `kind` since they existed, so a training row that said
    `event` was invisible to every reader asking the one question a log is read for.
    """
    done = measured or {}
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kind": kind,
        "tag": a.tag,
        "out": a.out,
        "base": a.ckpt,
        "data": a.data,
        "steps": a.steps,
        "batch": a.batch,
        "seq": a.seq,
        "lr": a.lr,
        "seed": a.seed,
        "window": a.window,
        "carry": carry,
        # The forward's unit and the graph boundary are part of the recipe, not of the
        # machine: a supertile is 4.6x faster and a model change past the window, and a
        # chunk is loss-neutral. A report that does not name them cannot be compared
        # with one that does (item 21).
        "tile": int(getattr(model, "tile", 0)),
        # A sink is part of the recipe the same way the tile is: two runs that
        # differ on it are not comparable, and the join is where reach lives.
        "sink_tiles": int(getattr(model, "sink_tiles", 0) or 0),
        # Summarised carry is the join's other half and is named for the same
        # reason: two runs that differ on it are not comparable, and the loss
        # that trains the summaries is only judgeable against the untrained
        # control it replaces, so the recipe has to say which one ran.
        "summary_tiles": int(getattr(model, "summary_tiles", 0) or 0),
        # The term is part of the objective, so a record that omits it describes a
        # different optimisation problem than the one that ran.
        "recon_weight": float(getattr(model, "recon_weight", 0.0) or 0.0),
        "summary_rate": int(getattr(model, "summary_rate", 2) or 2),
        "summary_rates": [int(r) for r in (getattr(model, "summary_rates", []) or [])],
        "copy_ngram": int(getattr(model, "copy_ngram", 0) or 0),
        "pointer_head": int(getattr(model, "pointer_head", 0) or 0),
        "summary_ramp": int(getattr(model, "summary_ramp", 0) or 0),
        "chunk": a.chunk,
        "long": a.long or None,
        "long_share": a.long_share if a.long else None,
        "long_rows": len(long_rows),
        # Named for the same reason the loss is named below: a stage judged on reading
        # has to say whether it was asked for the value or for the whole command, or two
        # runs cannot be compared at all.
        "long_values_only": bool(a.value_only) if a.long else None,
        # Named because the first long run averaged its loss over scored positions,
        # which gave the document path about three per cent of the gradient; a record
        # that cannot tell the two apart cannot explain a failure or a success.
        "loss": "per-sample" if long_rows else "positions",
        "device": dev,
        "deterministic": bool(a.deterministic),
        "val_every": a.val_every,
        # The cadence belongs in the recipe because it decides what a judgement of this
        # run can consist of: without it the curve is a point, and a crashed run leaves
        # nothing at all. It was invisible here until the 16,384 stage turned out to be
        # that case, and a reader of the record had no way to see it coming.
        "save_every": int(getattr(a, "save_every", 0) or 0),
        # Which parameters this run started from initialisation rather than from its base
        # checkpoint. A successor's new mechanism is exactly that case - the 16,384 stage's
        # compressor began cold against an 8,192 checkpoint that has none - and a reader who
        # cannot see it will read a plateau in the reconstruction column as a mechanism that
        # failed rather than as one that started from nothing.
        "cold_params": list(getattr(model, "cold_params", []) or []),
        "base_val_ce": None if a.no_val else round(float(base[0]), 4),
        "base_val_exact": None if a.no_val else round(float(base[1]), 4),
        # The peak belongs beside the tile and the chunk, not instead of them: a recipe
        # that fits an 8 GB card is a claim about the machine, and a record without it
        # leaves the next reader guessing which term bound.
        "peak_gb": done.get("peak_gb"),
        "seconds": done.get("seconds"),
        "last_loss": done.get("last_loss"),
        "val_ce": done.get("val_ce"),
        "val_exact": done.get("val_exact"),
        "weights_sha256": done.get("weights_sha256"),
    }


def record_run(a, record):
    """Append one record to the log, or nothing at all when the log is switched off."""
    ledger.append(record, a.runlog)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_intent.pt")
    ap.add_argument("--data", default="/data/ornith-byte/intent")
    ap.add_argument("--use_index", action="store_true",
                    help="index-graft variant: live PersistentIndex during "
                         "training; its trained state ships with the ckpt")
    ap.add_argument("--window", type=int, default=128,
                    help="per-layer attention reach in bytes; 128 is the "
                         "shipped number and leaves every existing run "
                         "bit-identical, because 128 is also the default the "
                         "model already carries")
    ap.add_argument("--carry", type=int, default=0,
                    help="keys carried across tile joins; defaults to "
                         "--window, and must not be smaller than it or every "
                         "tile join is a discontinuity (see copy_train.py)")
    ap.add_argument("--device", default="auto",
                    help="`auto` uses CUDA when it is present and the CPU "
                         "otherwise; a determinism gate pins `cpu`, because the "
                         "delivered tier is a CPU tier")
    ap.add_argument("--no-deterministic", dest="deterministic",
                    action="store_false",
                    help="let cuBLAS and the kernels pick their own reductions:"
                         " faster, and two runs of the same recipe stop being "
                         "comparable, so every later stage loses its baseline")
    ap.add_argument("--tile", type=int, default=0,
                    help="the forward's own unit; 0 keeps the model's 64. A "
                         "supertile is 4.6x faster and 5.8x smaller at the same "
                         "window and is the same arithmetic over a wider visible "
                         "prefix, but it is a model change when sequences exceed "
                         "the window, so it is recorded in the run and the skill "
                         "is re-gated after (plan sections 2.22, 2.23, item 20)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="cut the forward into graph boundaries this many bytes "
                         "wide; 0 is one call for the whole window. The peak of a "
                         "step is 17-40 MB for every tile of graph it holds, so an "
                         "8,192-byte window dies at 7 GiB in one call where the "
                         "same window costs 0.78 GB cut into 1,024-byte pieces "
                         "(plan sections 2.21, 2.22, item 21). Measured 09/12/26: "
                         "0.58 GB peak with the allocator reset at window 8,192, "
                         "tile 512, batch 2. It is NOT quite loss-neutral - "
                         "4.465889 in one call against 4.451546 cut at 128 and "
                         "4.449511 at 256, at seq 512, so the cut keeps about "
                         "0.3%% more reach than the single call and the claim that "
                         "it is neutral by construction was wrong. It changes no "
                         "semantics the model can see beyond that reach, which is "
                         "why it is adopted with the number recorded rather than "
                         "asserted. It must be a multiple of the tile, because the "
                         "state a chunk hands across its join is tile-keyed and the "
                         "model refuses a chunk that does not end on a tile boundary "
                         "- refused here, before the run loads its data (section 2.46)")
    ap.add_argument("--sink", type=int, default=None,
                    help="keys kept from the *start* of the carry at each tile "
                         "join, beside the most recent win_kv - the attention "
                         "sink StreamingLLM shows window attention collapsing "
                         "without. 0 is the old truncation exactly and is the "
                         "default for every run that does not set it (item 26c)")
    ap.add_argument("--recon-weight", type=float, default=0.0,
                    dest="recon_weight",
                    help="weight on the attention-reconstruction loss for the carried "
                         "summaries (item 26d). 0 is off, and leaves both the join's "
                         "arithmetic and the objective exactly as they were.")
    ap.add_argument("--summary-tiles", type=int, default=None, dest="summary_tiles",
                    help="summarised slots carried beside the window at each tile "
                         "join: the evicted middle is mean-pooled in groups of "
                         "--summary-rate and the most recent --summary-tiles summaries "
                         "ride beside the sink and the recent keys (item 26d). 0 "
                         "is keep_keys exactly, and unset leaves whatever the "
                         "checkpoint carried. Carrying summaries without the "
                         "attention-reconstruction loss measures an untrained "
                         "summary - the control that loss has to beat, not a "
                         "mechanism credited in advance")
    ap.add_argument("--summary-rate", type=int, default=None, dest="summary_rate",
                    help="how many evicted keys pool into one summary; 1 keeps "
                         "them verbatim, 2 halves the slots. Ignored unless "
                         "--summary-tiles is set")
    ap.add_argument("--summary-rates", type=str, default=None, dest="summary_rates",
                    help="comma-separated compression ratios sampled per step "
                         "(item 26d, after Activation Beacon), e.g. 2,4,8. One conv "
                         "per rate is built before the optimizer, and a single-rate "
                         "checkpoint's compressor migrates onto its own rate. Unset "
                         "is the fixed --summary-rate, exactly as before")
    ap.add_argument("--pointer-head", action="store_true", dest="pointer_head",
                    help="learned pointer over source positions (pointer-"
                         "generator style): content matching trained directly "
                         "by the value-byte loss. Probe-scale: scores are "
                         "sequence-by-sequence, so chunked long training sees "
                         "matches within a chunk only")
    ap.add_argument("--copy-ngram", type=int, default=0, dest="copy_ngram",
                    help="hardwired induction bias over this many trailing bytes "
                         "(1..8): the byte that followed the last previous "
                         "occurrence of the current n-gram gets a learned logit "
                         "bonus. 0 is off and bit-identical. Applies on the "
                         "full-sequence forward; chunked training sees matches "
                         "within a chunk only")
    ap.add_argument("--summary-ramp", type=int, default=0, dest="summary_ramp",
                    help="open the summarised-slot budget over this many steps, from "
                         "one slot to --summary-tiles (item 26d, after Proteus). A "
                         "static bottleneck lets early bytes sit in the state before "
                         "the compressor can write anything worth carrying. 0 is off "
                         "and leaves the geometry exactly as it was")
    ap.add_argument("--detach-carry", action="store_true", dest="detach_carry",
                    help="cut the carry's graph at the tile join, so the backward "
                         "pass does not hold one window's keys once per tile. Measured "
                         "09/12/26: a 32,768-byte training step at tile 512, chunk "
                         "1,024 and batch 1 peaked near 4.25 GB against 1.58 GB for a "
                         "forward pass at the same window, and that gap is retention "
                         "rather than attention (plan section 2.42). It is a recipe "
                         "change - the carry stays differentiable inside a tile and "
                         "not across tiles - so the skill is re-gated after any run "
                         "that uses it")
    ap.add_argument("--long", default="",
                    help="directory holding long-document train.jsonl and "
                         "val.jsonl; each example is a document window plus the "
                         "question, and only the target bytes are scored")
    ap.add_argument("--long-share", type=float, default=0.5,
                    help="fraction of each batch drawn from the long-document "
                         "pool; the rest replays short pairs, so a window is not "
                         "bought by trading away the 82-byte skill")
    ap.add_argument("--value-only", action="store_true",
                    help="supervise only the target bytes that were read out of "
                         "the document, not the sentence around them, where the "
                         "corpus records them. The template is most of the "
                         "target and is already known, so a loss over all of it "
                         "is mostly a loss on what the stage can already write")
    ap.add_argument("--no-val", action="store_true",
                    help="skip the validation passes; for a gate that compares "
                         "arithmetic rather than accuracy")
    ap.add_argument("--save-every", type=int, default=0, metavar="N",
                    help="also save a step-numbered checkpoint every N steps; 0 "
                         "saves only at the end, which is right for a smoke and "
                         "wrong for a run measured in hours")
    ap.add_argument("--val-every", type=int, default=400,
                    help="steps between validation passes (the stage table in "
                         "the plan asks for 100)")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl",
                    help="append one JSON record per run, so the plan's status "
                         "can be read from what the runs said rather than from "
                         "what a report remembered")
    ap.add_argument("--tag", default="",
                    help="free-text label for the run record, e.g. s1-gate")
    a = ap.parse_args()
    carry = a.carry or a.window
    a.summary_rates = [int(r) for r in str(a.summary_rates).split(",") if r.strip()] \
        if a.summary_rates else None
    # With a randomised ratio the reach guarantee has to hold at the smallest
    # rate deployed, since that is the step where a slot stands for the fewest
    # evicted positions.
    why = check_reach(a.window, carry, a.summary_tiles,
                      min(a.summary_rates) if a.summary_rates else a.summary_rate)
    if why:
        ap.error(why)
    torch.manual_seed(a.seed)
    dev = (("cuda" if torch.cuda.is_available() else "cpu")
           if a.device == "auto" else a.device)
    if a.deterministic:
        # Two runs of one recipe have to land on the same bytes, or a stage
        # comparison measures the machine instead of the window. The workspace
        # variable must be set before the first CUDA kernel, because cuBLAS
        # otherwise picks a split-k reduction that varies run to run.
        _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        print("determinism: off (--no-deterministic); runs are not comparable")
    print("device: %s, deterministic: %s, seed: %d"
          % (dev, a.deterministic, a.seed))

    model, ck, kw, pidx = load_model(a.ckpt, dev, use_index=a.use_index)
    set_geometry(model, a.window, carry, a.tile, a.detach_carry, a.sink,
                 a.summary_tiles, a.summary_rate, a.recon_weight, a.summary_ramp,
                 rates=a.summary_rates, copy=a.copy_ngram or None,
                 pointer=1 if a.pointer_head else None)
    aligned_chunk(a.chunk, getattr(model, "tile", 0))
    if a.window != 128 or carry != 128:
        print("window: reach %d bytes, carry %d keys (default 128/128)"
              % (a.window, carry))
    cadence = cadence_warning(a.steps, a.save_every)
    if cadence:
        print("note: " + cadence)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    tr_streams, _ = build_streams(a.data + "/train.jsonl", a.seq, None)
    va_rows = [json.loads(l) for l in open(a.data + "/val.jsonl")]
    print("train streams: %d (%d bytes), val rows: %d"
          % (len(tr_streams), len(tr_streams) * a.seq, len(va_rows)))
    long_rows, va_long = [], []
    if a.long:
        long_rows, n_long, n_skip = long_pool(a.long + "/train.jsonl", a.seq,
                                              random.Random(a.seed),
                                              window=a.window,
                                              value_only=a.value_only)
        va_long = long_pool(a.long + "/val.jsonl", a.seq,
                            random.Random(a.seed + 1), window=a.window,
                            value_only=a.value_only)[0]
        print("long pool: %d examples from %d rows (%d did not fit %d bytes), "
              "val %d, share %.2f, loss %s"
              % (len(long_rows), n_long, n_skip, a.seq, len(va_long),
                 a.long_share, "value only" if a.value_only else "whole target"))
        if not long_rows:
            ap.error("--long %s produced no examples that fit %d bytes"
                     % (a.long, a.seq))

    def val_pass():
        """Val CE over packed single-example rows + exact-decode on a small
        sample. Full decode accuracy is measured once by eval_intent.py after
        training - the per-byte re-prefill decode is too slow to run over the
        whole val set on every checkpoint."""
        model.eval()
        ces, exact, n_ex = [], 0, 0

        def fwd(t):
            # The val window is as long as the training one and would otherwise
            # hit the same wall the step did (item 21); no_grad keeps it cheap.
            return chunked_logits(model, t, a.chunk, pidx)

        with torch.no_grad():
            for r in va_rows[:100]:
                ids = torch.tensor([enc(r)], device=dev, dtype=torch.long)
                logits = fwd(ids)
                ce = F.cross_entropy(logits[0, :-1].reshape(-1, 260).float(),
                                     ids[0, 1:])
                ces.append(float(ce))
            for r in va_rows[:30]:
                got = decode_once(model, r["text"], dev, pidx)
                # canonical-only exact: trace targets ('... >> canonical')
                # and plain targets score the same contract - the replayed
                # proposal - so the metric is comparable across formats
                if " >> " in got:
                    got = got.rsplit(" >> ", 1)[1]
                tgt = (r["target"].rsplit(" >> ", 1)[1]
                       if " >> " in r["target"] else r["target"])
                if got.strip() == tgt.strip():
                    exact += 1
                n_ex += 1
            long_ce = float("nan")
            if va_long:
                lces = []
                for ids, mask in va_long[:40]:
                    t = torch.tensor([ids], device=dev, dtype=torch.long)
                    logits = fwd(t)
                    m = torch.tensor(mask, device=dev, dtype=torch.bool)
                    lces.append(float(F.cross_entropy(
                        logits[0, :-1][m].float(), t[0, 1:][m])))
                long_ce = sum(lces) / len(lces)
        model.train()
        return sum(ces) / len(ces), exact / max(1, n_ex), long_ce

    def report(step, ce, ex, long_ce):
        if long_ce == long_ce:
            print("step %d: val CE %.3f exact %.3f, long CE %.3f"
                  % (step, ce, ex, long_ce))
        else:
            print("step %d: val CE %.3f exact %.3f" % (step, ce, ex))

    def step_path(out, step):
        """`run.pt` -> `run-step400.pt`, so a long run's steps do not collide."""
        stem, dot, tail = out.rpartition(".")
        return ("%s-step%d.%s" % (stem, step, tail) if dot
                else "%s-step%d" % (out, step))

    def checkpoint(step, path):
        """Write what a resume needs, and say where it went.

        A smoke can afford one save at the end; an eight-hour run cannot, because
        one failure then costs the whole night and afterwards the recipe looks like
        it simply did not work - which is the failure mode this repository keeps
        paying for. What is written is the weights, the arm's kwargs, the step, and
        a digest another run can be held against.
        """
        # The live geometry, not the base's. A run that widens the window and then
        # writes back the kwargs it loaded produces a checkpoint claiming 128, and the
        # checkpoint is what serving loads - so the 8,192-byte run would have been
        # audited, served and described as a 128-byte model, which is the quietest way
        # for a whole run's point to go missing.
        arm = dict(kw)
        arm["window"] = model.window
        arm["carry"] = getattr(model, "carry", model.win_kv)
        arm["win_kv"] = model.win_kv
        arm["tile"] = model.tile
        arm["detach_carry"] = bool(getattr(model, "detach_carry", False))
        state = {"model": model.state_dict(), "arm_kw": arm, "steps": a.steps,
                 "base": a.ckpt, "step": step}
        if a.use_index:
            state["index_state"] = {"table": pidx.table.detach().cpu(),
                                    "seen": pidx.seen.detach().cpu()}
        digest = weights_sha256(model)
        state["weights_sha256"] = digest
        torch.save(state, path)
        print("saved %s at step %d (weights %s)"
              % (path, step, digest[:16]), flush=True)
        return digest

    val_on = not a.no_val
    if val_on:
        ce0, ex0, long0 = val_pass()
        report(0, ce0, ex0, long0)
    else:
        ce0, ex0, long0 = float("nan"), float("nan"), float("nan")
        print("val: skipped (--no-val)")
    # The memory figure the record carries has to be the training loop's own, so
    # the counter is reset after the model and the first validation pass have
    # allocated. Without this the run reports nothing, and "fits in 8 GB" is
    # inferred from the run not dying rather than measured (item 21).
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # The run enters the log before its first step, not after its last. An audit tool
    # that reads a run's target from this log cannot see a job that only records itself
    # on completion, and the five-hour S-stage run it exists for had no row at all until
    # the very end, so the curve could not be drawn for the run it was written to watch.
    record_run(a, run_record(a, model, carry, dev, long_rows, "start",
                             base=(ce0, ex0)))
    t0 = time.time()
    order = torch.randperm(len(tr_streams)).tolist()
    ptr = 0
    pick = random.Random(a.seed + 2)
    for step in range(1, a.steps + 1):
        if ptr + a.batch > len(order):
            order = torch.randperm(len(tr_streams)).tolist()
            ptr = 0
        batch = torch.tensor([tr_streams[order[ptr + i]]
                              for i in range(a.batch)], device=dev,
                             dtype=torch.long)
        ptr += a.batch
        # A short stream is a run of replayed pairs and every byte after the first
        # is scored, as it always was. A long example is a document window scored
        # on its target bytes alone, and the two mix by replacing samples rather
        # than by a second loop: with no --long the mask is all ones, so the
        # arithmetic is the recipe that produced every earlier rung.
        mask = torch.ones((a.batch, a.seq - 1), device=dev)
        if long_rows:
            for i in range(a.batch):
                if pick.random() < a.long_share:
                    ids, one = long_rows[pick.randrange(len(long_rows))]
                    batch[i] = torch.tensor(ids, device=dev, dtype=torch.long)
                    mask[i] = torch.tensor(one, device=dev, dtype=torch.long)
        # The slot budget this step carries. A run that asked for no ramp leaves the
        # number exactly where set_geometry put it, so every earlier rung keeps the
        # arithmetic it was measured with.
        if getattr(model, "summary_ramp", 0):
            model.summary_tiles = summary_schedule(
                step, getattr(model, "summary_tiles_cap", 0), model.summary_ramp)
        # The deployed ratio for this step, sampled (Activation Beacon) so one
        # checkpoint serves every length it trained at. `pick` is seeded in
        # main, so the sequence of ratios is part of the recipe a record can
        # reproduce. A run that asked for no rates leaves summary_rate alone.
        if getattr(model, "summary_rates", None):
            model.summary_rate = int(pick.choice(model.summary_rates))
        opt.zero_grad()
        if a.chunk:
            # The step belongs to the chunk, not the window: see chunked_loss.
            loss = chunked_loss(model, batch, mask, a.chunk, pidx)
        else:
            logits, _ = model(batch, ids_cpu=batch.cpu(),
                              persistent_index=pidx)
            loss = masked_loss(logits, batch, mask)
            term = recon_term(getattr(model, "recon_weight", 0.0),
                              getattr(model, "recon_parts", None))
            (loss + term if term is not None else loss).backward()
        opt.step()
        if step % 50 == 0:
            # The reconstruction term's own magnitude, because a weight cannot be
            # tuned against a number nobody printed: 0.1 times a term of 1e-4 is a
            # comment and 0.1 times a term of 10 is a different objective wearing
            # the loss column's name. The printed loss stays cross-entropy so runs
            # remain comparable; this is the second number beside it.
            parts = getattr(model, "recon_parts", None)
            sizes = getattr(model, "recon_sizes", None) or []
            extra = ("" if not parts
                     else ", recon %.4f (n=%d)" % (
                         float(torch.stack(parts).detach().mean()), sum(sizes)))
            print("step %d: loss %.4f%s (%.1fs)" % (step, float(loss.detach()),
                                                  extra, time.time() - t0))
        if a.save_every and step % a.save_every == 0:
            checkpoint(step, step_path(a.out, step))
        if val_on and (step % a.val_every == 0 or step == a.steps):
            ce, ex, long_ce = val_pass()
            report(step, ce, ex, long_ce)
    digest = checkpoint(a.steps, a.out)
    record_run(a, run_record(a, model, carry, dev, long_rows, "end",
                             base=(ce0, ex0),
                             measured={
                                 "peak_gb": (round(torch.cuda.max_memory_allocated()
                                                   / 1e9, 2)
                                             if dev == "cuda" else None),
                                 "seconds": round(time.time() - t0, 1),
                                 "last_loss": round(float(loss.detach()), 6),
                                 "val_ce": (None if a.no_val
                                            else round(float(ce), 4)),
                                 "val_exact": (None if a.no_val
                                               else round(float(ex), 4)),
                                 "weights_sha256": digest,
                             }))


if __name__ == "__main__":
    main()
