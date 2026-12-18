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
import os as _os
import sys as _sys
import torch  # before model/ goes on sys.path
import torch.nn.functional as F
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import argparse
import hashlib
import json
import ledger
import random
import signal
import sys
import math
import time


_STOP_REQUESTED = False

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
_ecl = _os.path.join(_os.path.dirname(_REPO), "eclipse", "src")
if _os.path.isdir(_ecl):
    sys.path.insert(0, _ecl)
sys.path.insert(0, _os.path.join(_REPO, "model"))
sys.path.insert(0, _REPO)
from v6 import Rebar6, PersistentIndex, SummaryConv, recon_term  # noqa: E402

from intent_build import EOT, TOOL_PREFIX  # noqa: E402,F401 (re-exported)
DATA = "/data/ornith-byte/intent"


from intent_build import build_streams, enc, long_budget, long_example, long_slice, long_pool, value_mask  # noqa: F401 (re-exported)
import intent_mix  # noqa: E402
from run_record import rows_digest, run_record  # noqa: E402,F401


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


INDEX_FIELDS = ("table", "seen", "fp", "pos", "age", "tick")


def index_state_dict(pidx):
    """The persistent index's trained state, off the device and ready to save.

    One list of fields for saving and loading: the checkpoint wrote five and the
    loader read two, so a resumed run silently started with empty fingerprints
    and positions - an index that cannot hit is not an index.

    `tick` is the eviction clock, not a weight: `store` stamps a new entry with
    it and evicts the smallest age. Dropped on resume, the clock restarts at 0
    while every loaded age is larger, so each freshly written entry looks like
    the oldest one and is evicted first. It is saved beside the tensors, as a
    scalar, and restored through the same one-field list.
    """
    state = {}
    for name in INDEX_FIELDS:
        value = getattr(pidx, name)
        state[name] = (value.detach().cpu() if torch.is_tensor(value)
                       else torch.tensor(int(value)))
    return state


def load_index_state(pidx, state):
    """Restore a saved index state onto `pidx`, in `pidx`'s dtype and device.

    The checkpoint is CPU-side and may predate a field (older saves carry only
    table/seen): a missing entry keeps the fresh value, and a present one is cast
    rather than assigned, so a float64 table cannot turn the index's arithmetic
    into double. Returns whether anything was restored.
    """
    if not isinstance(state, dict):
        return False
    restored = False
    for name in INDEX_FIELDS:
        if name not in state:
            continue
        want = getattr(pidx, name)
        if torch.is_tensor(want):
            setattr(pidx, name,
                    state[name].to(device=want.device, dtype=want.dtype))
        else:
            setattr(pidx, name, int(state[name]))
        restored = True
    return restored


def recorded_copy_ngram(ck, ckpt=""):
    """The copy-table width a checkpoint's own record says it trained with.

    The weights say THAT a copy table was trained (copy_beta exists) but not
    how wide its n-gram is, so the width has to come from arm_kw. A checkpoint
    that carries the weights without the record is refused rather than scored
    with the feature dropped: a dropped copy table is a different model, and
    every number after it would be about that one. 0 when there is no table.
    """
    recorded = (ck.get("arm_kw") or {}).get("copy_ngram")
    carries = any(str(key).startswith("copy_beta") for key in ck["model"])
    if recorded is not None:
        return int(recorded)
    if carries:
        raise SystemExit(
            "%s carries a copy table but its arm_kw records no copy_ngram;"
            " the n-gram width cannot be recovered from the weights alone"
            % (ckpt or "checkpoint"))
    return 0


def load_model(ckpt, dev, use_index=False, summary=0, rate=2, rates=None,
               copy_ngram=0, pointer_head=0, loop=False, weights_only=True):
    ck = torch.load(ckpt, map_location=dev, weights_only=bool(weights_only))
    if pointer_head is None:
        # Evaluation callers can ask the checkpoint what it carries instead of
        # dropping trained ptr_* keys as "unexpected"; installation of the head
        # must precede load_state_dict so the weights land in real modules.
        pointer_head = 1 if any(str(key).startswith("ptr_")
                                for key in ck["model"]) else 0
    if copy_ngram is None:
        copy_ngram = recorded_copy_ngram(ck, ckpt)
    loop = bool(loop or any(str(key).startswith("loop_")
                            for key in ck["model"]))
    kw = dict(levels=4, gdn2=True, use_index=use_index, exact_every=4,
              moe=True, zp=True, copy_ngram=int(copy_ngram or 0),
              pointer_head=int(pointer_head or 0))
    m = Rebar6(d=128, layers=8, loop=loop, **kw).to(dev)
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
        # "index" is the key an older writer used; "index_state" is what this
        # trainer writes. Reading only the new one made every older index
        # checkpoint resume empty, which is the bug this loader exists to fix.
        if load_index_state(pidx, ck.get("index_state") or ck.get("index") or {}):
            print("persistent index: loaded from ckpt")
        else:
            print("persistent index: fresh (none in ckpt)")
    return m, ck, kw, pidx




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


def ckpt_geometry(arm_kw):
    """The window and carry a checkpoint recorded, or (0, 0) when it has none.

    A reader that has `arm_kw` can ask the checkpoint what geometry produced it
    instead of applying the trainer's defaults to a model measured with another.
    """
    kw = arm_kw if isinstance(arm_kw, dict) else {}
    window = int(kw.get("window") or 0)
    carry = int(kw.get("carry") or 0) or window
    return window, carry


def geometry_mismatch(flag_window, flag_carry, arm_kw):
    """The sentence explaining a geometry refusal, or None when they agree.

    Training overwrites the model's reach with the flag values, so a resume of a
    512-byte-checkpoint at the 128 default scores a window 128 bytes narrower
    than the one the weights were fit for and replays the base's own recipe as a
    forgetting run. The flag is still honoured when a run means to narrow the
    window deliberately; it just cannot happen silently.
    """
    window, carry = ckpt_geometry(arm_kw)
    if not window:
        return None
    if int(flag_window) == window and int(flag_carry or flag_window) == carry:
        return None
    return ("the checkpoint trained at window %d, carry %d and --window %d "
            "--carry %d would retrain a different reach: pass --window %d and "
            "--carry %d, or --allow-regauge to narrow it on purpose"
            % (window, carry, int(flag_window), int(flag_carry or flag_window),
               window, carry))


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
        _have = set(getattr(getattr(model, "summary_conv", None),
                            "rates", []) or [])
        _want = ({int(r) for r in (rates or [])}
                 | {int(rate or 2)}) if conv is not None else set()
        if conv is not None and _have and _want <= _have:
            conv = model.summary_conv  # built + loaded by load_model: keep weights
        # Otherwise the module already on the model cannot serve a requested
        # rate (a single-rate compressor kept where a multi-rate build was
        # asked for): keeping it would deploy the construction-rate conv at
        # every rate, which forward's fallback turned into wrongly-shaped
        # slots instead of an error (long_train_test, _part3's second
        # set_geometry on one stub).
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
            torch.nn.init.zeros_(model.ptr_gate.weight)
            torch.nn.init.zeros_(model.ptr_gate.bias)
            model.ptr_temp = torch.nn.Parameter(torch.tensor(8.0))
            model.ptr_state_kernel = torch.nn.Parameter(torch.zeros(5))
            model.ptr_rel_bias = torch.nn.Parameter(torch.zeros(8))
            dev0 = next(model.parameters()).device
            model.ptr_q.to(dev0)
            model.ptr_k.to(dev0)
            model.ptr_gate.to(dev0)
            model.ptr_temp.data = model.ptr_temp.data.to(dev0)
            model.ptr_state_kernel.data = model.ptr_state_kernel.data.to(dev0)
            model.ptr_rel_bias.data = model.ptr_rel_bias.data.to(dev0)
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


def parse_summary_rates(text):
    """'2,4,8' -> [2, 4, 8]: the sampled ratios as numbers, validated once.

    The flag is a comma-separated string and every reader wants numbers: min()
    over the string compares characters, int() meets the comma, and the geometry
    check compares a rate against a list. One parse here means argparse and the
    trainer cannot disagree about what was asked, and a malformed value fails at
    launch instead of inside check_reach.
    """
    if text is None:
        return None
    parts = text if isinstance(text, (list, tuple)) else str(text).split(",")
    rates = set()
    for part in parts:
        raw = str(part).strip()
        if not raw:
            raise ValueError("--summary-rates %r has an empty entry" % (text,))
        try:
            rate = int(raw)
        except ValueError:
            raise ValueError("--summary-rates %r: %r is not an integer"
                             % (text, raw))
        if rate <= 0:
            raise ValueError("--summary-rates %r: rates are positive ints, "
                             "got %d" % (text, rate))
        rates.add(rate)
    if not rates:
        raise ValueError("--summary-rates %r names no rates" % (text,))
    return sorted(rates)


def _summary_rates_arg(text):
    """argparse adapter: a bad list is a usage error, not a traceback."""
    try:
        return parse_summary_rates(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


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


def _make_stepper(model, pidx=None):
    """The shipped per-byte stepper for this model, or None when it cannot carry it.

    `organ.kvcache.SlowStepper` is the existing semantics for a decode over
    tile-keyed grafts: it closes a tile at its boundary and replays the bank,
    slow path, pool and pointer read at the right tile index, which a plain
    `state=` handoff cannot do (a one-byte call would make every byte a tile).
    It refuses the models it cannot carry - a live index, a summarised carry,
    an engram, a fast-weight mem - and those, plus the n-gram copy bias and
    thinking modes it does not reproduce, keep the re-prefill decode.
    """
    if int(getattr(model, "copy_ngram", 0) or 0):
        return None
    if getattr(model, "think_mode", "off") != "off":
        return None
    if pidx is not None and getattr(model, "use_index", False):
        return None
    try:
        from organ.kvcache import SlowStepper
        # The band is the mask's row-anchor width (model/v2.py TILE = 64), not
        # the forward's call unit: rows in one stepper call must share a
        # 64-byte anchor group, or the later rows are shown keys older than
        # their own window. A supertile (--tile 128/512) makes model.tile the
        # larger number, and passing it here measured 0.23/0.41 of logit error
        # against the full forward instead of 7.6e-6.
        tile = int(getattr(model, "tile", 64) or 64)
        return SlowStepper(model, window=int(getattr(model, "window", 128)),
                           band=min(64, tile))
    except Exception:
        # Import or construction refusal is the signal to use the slow path,
        # not an error: a decode must still answer.
        return None


def can_decode_incrementally(model, pidx=None):
    """Whether the per-byte stepper can carry this model (a call proxy)."""
    return _make_stepper(model, pidx) is not None


def _decode_repfill(model, prompt, dev, pidx, max_new):
    """The original decode: rebuild the whole prompt for every byte.

    Kept as the fallback for the models can_decode_incrementally refuses, and
    as the reference the incremental path is checked against.
    """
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
    return out


def decode_once(model, text, dev, pidx=None, max_new=200):
    """Inference decode: EOT + text + '\\ntool> ' -> greedy until EOT/\\n.

    The prompt is prefilled once and each greedy byte is stepped through the
    shipped per-byte stepper, so the decode is O(n) instead of re-running the
    growing prompt per byte (O(n^2)). The greedy bytes are the same ones the
    re-prefill loop chooses; `_decode_repfill` is kept as the fallback for the
    models the stepper refuses.
    """
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    if max_new <= 0:
        return ""
    stepper = _make_stepper(model, pidx)
    if stepper is None:
        out = _decode_repfill(model, prompt, dev, pidx, max_new)
        return bytes(out).decode("utf-8", "replace")
    out = []
    with torch.no_grad():
        ids = torch.tensor([prompt], device=dev, dtype=torch.long)
        logits = stepper.chunk(ids)
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax())
            if nxt == EOT or nxt == 10:
                break
            if nxt >= 256:
                break
            out.append(nxt)
            one = torch.tensor([[nxt]], device=dev, dtype=torch.long)
            logits = stepper.byte(one)
    return bytes(out).decode("utf-8", "replace")


def ptr_aux_term(model):
    """Weighted pointer CE from the last forward, or None when not asked.

    Mirrors recon_term's contract: weight 0 means the term does not exist, so
    a recipe that never asked is bit-identical to every run before this term
    existed. With a weight but no supervised positions the model's CE is
    exactly zero, so the term adds nothing (it is not None, because deciding
    that would need a device synchronisation on every step).
    """
    w = float(getattr(model, "ptr_aux_weight", 0.0) or 0.0)
    s = getattr(model, "_ptr_aux_sum", None)
    c = getattr(model, "_ptr_aux_cnt", None)
    if not w or s is None or c is None:
        return None
    return w * s / c.clamp(min=1)


def anchor_kl(logits, anchor_logits, mask, weight):
    """KL(arm || anchor) over the scored positions, per sample then averaged.

    A pointer head learns where to copy from the copy loss alone, and the copy
    loss is happy with a mixture that repeats whenever an n-gram repeats. The
    anchor is the arm this run started from, held frozen: the term says "stay
    the distribution you were" at the same positions the cross-entropy scores,
    so the gate can learn to copy where the trunk is uncertain and leave it
    alone where it is not. Forward KL (arm as p, anchor as q) is the direction
    that punishes the arm for putting mass where the anchor has none.

    Per sample, like masked_loss, so a replayed short pair with a thousand
    scored positions does not outvote a long example with thirty.
    """
    arm = F.log_softmax(logits[:, :-1].float(), dim=-1)
    with torch.no_grad():
        ref = F.log_softmax(anchor_logits[:, :-1].float(), dim=-1)
    kl = (arm.exp() * (arm - ref)).sum(dim=-1)
    w = mask.float()
    per_sample = (kl * w).sum(dim=1) / w.sum(dim=1).clamp(min=1)
    return float(weight) * per_sample.mean()


def prompt_key_mask(ids):
    """(B, T) bool: pointer source keys that are prompt, not generated, bytes.

    The packed short layout is `[EOT] text TOOL_PREFIX target [10, EOT]` per
    example, so a key is a generated byte exactly when it sits between a
    TOOL_PREFIX and the EOT that closes that target. Greedy decode appends its
    own bytes after the prompt, and letting the pointer attend them creates
    self-reinforcing repetition; masking them at training time makes the head
    see the same key set it will see at inference. The closing EOT stays
    allowed: it is the leading EOT of the next example, a prompt byte at
    inference.
    """
    rows = ids.detach().cpu().tolist()
    keep = torch.zeros_like(ids, dtype=torch.bool)
    pre = list(TOOL_PREFIX)
    n = len(pre)
    for b, row in enumerate(rows):
        j = 0
        while j < len(row):
            if row[j:j + n] == pre:
                k = j + n
                while k < len(row) and row[k] != EOT:
                    k += 1
                j = k          # the EOT itself is kept below
                continue
            keep[b, j] = True
            j += 1
    return keep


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
    # Per row, not one reshape: logits[:, :-1] is a view with a gap between
    # batches, so reshaping it to (-1, 260) copies every logit. Each row's
    # slice is contiguous, and cross-entropy is independent per row with
    # reduction="none", so this is bit-identical to the flattened call while
    # allocating no full copy.
    got = torch.stack([
        F.cross_entropy(logits[b, :-1].float(), ids[b, 1:], reduction="none")
        for b in range(ids.shape[0])])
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
        aux = ptr_aux_term(model)
        # The reconstruction column is a step's number, not a chunk's. The forward
        # resets its accumulator on every call, so keeping only what the last chunk
        # left would report one chunk's joins as the whole step's evidence - and the
        # last chunk of a window is the one holding the fewest evicted positions. The
        # term still joins each chunk's own backward above; this only collects the
        # values the column is read from.
        parts.extend(p.detach() for p in
                     (getattr(model, "recon_parts", None) or []))
        sizes.extend(getattr(model, "recon_sizes", None) or [])
        _loss = share
        if term is not None:
            _loss = _loss + term
        if aux is not None:
            _loss = _loss + aux
        _loss.backward()
        total = total + share.detach()
    model.recon_parts = parts
    model.recon_sizes = sizes
    return total




def record_run(a, record):
    """Append one record to the log, or nothing at all when the log is switched off."""
    ledger.append(record, a.runlog)


def _stacked_long(long_rows, want_aux):
    """The long pool as three tensors, built once instead of per step.

    The step used to rebuild each chosen row from Python int lists and copy it
    into the batch, mask and aux tensors one row at a time. The values are the
    same; only the allocation moves out of the loop. Mask is uint8 and aux int32
    because they are 0/1 and source positions: keeping them as int64 would spend
    eight bytes where one and four are enough, which is the same waste the aux
    skip in intent_build removes.
    """
    if not long_rows:
        return None, None, None
    ids = torch.tensor([row[0] for row in long_rows], dtype=torch.long)
    mask = torch.tensor([row[1] for row in long_rows], dtype=torch.uint8)
    aux = None
    if want_aux:
        if any(row[2] is None for row in long_rows):
            raise ValueError(
                "pointer aux was requested but the long pool was built "
                "without it: build it with want_aux=True")
        aux = torch.tensor([row[2] for row in long_rows], dtype=torch.int32)
    return ids, mask, aux


class BatchSource:
    """A step's batch, drawn from tensors that are stacked once.

    Holds the packed short streams and the long pool as tensors plus the two
    reusable buffers (mask, aux). `draw` indexes the streams and copies only the
    long rows the step actually picked, so a step allocates one small batch
    tensor and no seq-length Python list. The buffers are refilled in place;
    every consumer (masked_loss, chunked_loss, the model) only reads them.
    """

    def __init__(self, streams, long_rows, batch, seq, dev, want_aux=False,
                 short_masks=None, short_aux=None):
        self.streams = torch.tensor(streams, dtype=torch.long)
        self.n = int(self.streams.shape[0])
        self.short_mask = (torch.tensor(short_masks, dtype=torch.float32)
                           if short_masks is not None else None)
        self.short_aux = (torch.tensor(short_aux, dtype=torch.long)
                          if short_aux is not None else None)
        self.long_ids, self.long_mask, self.long_aux = _stacked_long(
            long_rows, want_aux)
        self.batch = int(batch)
        self.seq = int(seq)
        self.dev = dev
        self.mask = torch.ones((self.batch, self.seq - 1), device=dev)
        self.aux = (torch.full((self.batch, self.seq), -1, device=dev,
                              dtype=torch.long) if want_aux else None)

    def draw(self, indices, long_picks=()):
        batch = self.streams.index_select(0, indices).to(self.dev)
        if self.short_mask is not None:
            self.mask.copy_(self.short_mask.index_select(0, indices).to(self.dev))
        else:
            self.mask.fill_(1)
        if self.aux is not None:
            if self.short_aux is not None:
                self.aux.copy_(self.short_aux.index_select(0, indices).to(self.dev))
            else:
                self.aux.fill_(-1)
        for slot, row in long_picks:
            batch[slot].copy_(self.long_ids[row])
            self.mask[slot].copy_(self.long_mask[row])
            if self.aux is not None:
                self.aux[slot].copy_(self.long_aux[row])
        return batch, self.mask, self.aux


def draw_step(source, order, ptr, pick, long_share):
    """One step's draw, with the loop's RNG order kept exactly.

    `order` is reshuffled at the same point the old list was, and `pick` is
    consumed once per slot whenever a long pool exists - including when
    long_share is 0, where the old loop still drew and rejected. That is what
    makes a run's batch sequence reproducible from its seed.
    """
    if ptr + source.batch > len(order):
        order = torch.randperm(source.n)
        ptr = 0
    indices = order[ptr:ptr + source.batch]
    long_picks = []
    if source.long_ids is not None and len(source.long_ids):
        for slot in range(source.batch):
            if pick.random() < long_share:
                long_picks.append(
                    (slot, pick.randrange(len(source.long_ids))))
    batch, mask, aux = source.draw(indices, long_picks)
    return batch, mask, aux, order, ptr + source.batch


def _parse_args():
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
    ap.add_argument("--allow-regauge", action="store_true",
                    dest="allow_regauge",
                    help="narrow or widen the reach of a warm checkpoint on "
                         "purpose; without it a --window/--carry that disagrees "
                         "with the checkpoint's own geometry is refused")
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
    ap.add_argument("--summary-rates", type=_summary_rates_arg, default=None,
                    dest="summary_rates",
                    help="comma-separated compression ratios sampled per step "
                         "(item 26d, after Activation Beacon), e.g. 2,4,8. One conv "
                         "per rate is built before the optimizer, and a single-rate "
                         "checkpoint's compressor migrates onto its own rate. Unset "
                         "is the fixed --summary-rate, exactly as before")
    ap.add_argument("--pointer-head", action="store_true", dest="pointer_head",
                    help="learned pointer over source positions (pointer-"
                         "generator style): content matching trained directly "
                         "by the value-byte loss. Chunked training carries "
                         "detached key history across chunk boundaries in "
                         "state, so matches reach back across chunks")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="per-block gradient checkpointing (recompute in "
                         "backward): trades ~30% step time for activation "
                         "memory - required for chunk=0 joint training "
                         "at seq8192 on an 8GB card (OOM-measured)")
    ap.add_argument("--ptr-only-steps", type=int, default=0,
                    dest="ptr_only_steps",
                    help="freeze every non-pointer parameter for the first "
                         "N steps (the head calibrates against the warm "
                         "trunk's representations before joint training "
                         "reshapes them). Full-graph (chunk=0) short-seq "
                         "runs use this to form matching before the "
                         "chunked long phase; diagnosis Round 103")
    ap.add_argument("--ptr-aux-weight", type=float, default=0.0,
                    dest="ptr_aux_weight",
                    help="weight on the direct pointer CE at known value "
                         "source positions (0 = mixture gradient only)")
    ap.add_argument("--ptr-prompt-mask", action="store_true",
                    dest="ptr_prompt_mask",
                    help="restrict pointer source keys to prompt bytes, "
                         "excluding the target region the model itself "
                         "generates (matches greedy decode, where the "
                         "pointer attending its own bytes feeds repetition)")
    ap.add_argument("--ptr-variant", default="", dest="ptr_variant",
                    help="comma-free string of composed pointer priors: "
                         "'rel' (log-distance bias ptr_rel_bias), 'state' "
                         "(copy-state cursor kernel ptr_state_kernel), or "
                         "both joined by '+'. Empty is the shipped head")
    ap.add_argument("--ptr-rel-init", type=float, default=None,
                    dest="ptr_rel_init",
                    help="initialize ptr_rel_bias to slope*[0..7] (bucket b "
                         "is distance 2**b; 0.5 is the hand-set distant-match "
                         "prior that measured 9/16 copied). Learnable after")
    ap.add_argument("--ptr-cursor-init", type=float, default=None,
                    dest="ptr_cursor_init",
                    help="initialize ptr_state_kernel to w*[0,.5,1,.5,0] "
                         "(triangular cursor prior; 2.0 measured 14/16 copied "
                         "at inference). Learnable after")
    ap.add_argument("--ptr-lr", type=float, default=0.0, dest="ptr_lr",
                    help="learning rate for the pointer head's own parameters "
                         "(ptr_q/ptr_k/ptr_gate), cosine-decayed to 0.1x over "
                         "the run while the trunk keeps --lr. 0 (the default "
                         "when --pointer-head is on) is 1e-3, the rate the "
                         "MQAR-QA probe proved on this head: at the trunk's "
                         "fine-tune rate the head's gradient is three orders "
                         "below the trunk's and 2,400 steps leave it at init "
                         "(s2p8k, measured on its checkpoints)")
    ap.add_argument("--kl-anchor", default="",
                    help="checkpoint to hold the distribution against: a "
                         "frozen copy of the arm this run started from, added "
                         "as --kl-weight * KL(arm || anchor) on the scored "
                         "positions. The reported loss stays cross-entropy, "
                         "the way it does for the reconstruction term")
    ap.add_argument("--kl-weight", type=float, default=0.0,
                    help="weight of the anchor KL term; 0 (default) adds "
                         "nothing and is bit-identical to a run without it")
    ap.add_argument("--copy-beta-init", type=float, default=None,
                    dest="copy_beta_init",
                    help="initial strength of the hardwired copy bonus (the "
                         "learned copy_beta starts at 30 when unset). The "
                         "bonus is a hard logit add, so 30 forces the copied "
                         "byte wherever an n-gram match exists: fine for an "
                         "OOV-copy arm and hostile to ordinary repeats. "
                         "Recorded in the weights, applied before the "
                         "optimizer is built")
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
    ap.add_argument("--value-only-short", action="store_true",
                    dest="value_only_short",
                    help="apply the value-only mask to packed short intent "
                         "streams too: score slot-value bytes plus [10,EOT], not "
                         "the prompt or the template known to the stage")
    ap.add_argument("--target-only-short", action="store_true",
                    dest="target_only_short",
                    help="score the whole canonical target body (template plus "
                         "slot value) and its terminators on packed short intent "
                         "streams, not the paraphrased prompt: a targeted loss "
                         "for exactness when the template, not the anchor, is "
                         "what the model gets wrong")
    ap.add_argument("--oov-data", default="",
                    help="directory holding train_oov.jsonl; defaults to "
                         "--data when --oov-share is positive")
    ap.add_argument("--oov-share", type=float, default=0.0,
                    help="target fraction of training streams drawn from the "
                         "OOV pool (0 disables; e.g. 0.2 oversamples OOV rows to "
                         "20%% of stream draws). Legacy runs (new mix flags off) "
                         "follow --value-only-short; with --replay-share or "
                         "--oov-full-share set, this is the OOV value-only pool "
                         "and --oov-full-share selects whole-target OOV streams")
    ap.add_argument("--replay-share", type=float, default=0.0,
                    help="fraction of the final short-stream mix drawn from a "
                         "clean full-target replay pool (all bytes scored, "
                         "prompt included); 0 disables")
    ap.add_argument("--replay-data", default="",
                    help="directory holding the clean replay train.jsonl; "
                         "defaults to --data")
    ap.add_argument("--oov-full-share", type=float, default=0.0,
                    dest="oov_full_share",
                    help="fraction of the final short-stream mix drawn from OOV "
                         "rows supervised on the whole target body (prompt "
                         "unscored); 0 disables")
    ap.add_argument("--no-val", action="store_true",
                    help="skip the validation passes; for a gate that compares "
                         "arithmetic rather than accuracy")
    ap.add_argument("--save-every", type=int, default=0, metavar="N",
                    required=True,
                    help="mandatory at launch and must satisfy "
                         "0 < N < --steps: save a step-numbered checkpoint "
                         "every N steps, so an interruption hours in still "
                         "leaves a checkpoint behind")
    ap.add_argument("--resume", default="",
                    help="resume a checkpoint saved with optimizer and loop "
                         "state (a pause checkpoint or a step checkpoint) at "
                         "its recorded step")
    ap.add_argument("--pause-file", default="",
                    help="where SIGTERM/SIGINT writes a resumable checkpoint; "
                         "default <out>.resume.pt")
    ap.add_argument("--val-every", type=int, default=400,
                    help="steps between validation passes (the stage table in "
                         "the plan asks for 100)")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl",
                    help="append one JSON record per run, so the plan's status "
                         "can be read from what the runs said rather than from "
                         "what a report remembered")
    ap.add_argument("--tag", default="",
                    help="free-text label for the run record, e.g. s1-gate")
    ap.add_argument("--think-mode", default="off", dest="think_mode",
                    choices=["off", "naive", "damped", "damped_layer", "loop"],
                    help="inference-time thinking to train for (model/v6.py "
                         "_tile_blocks): off is bit-identical to every "
                         "existing run. damped/damped_layer are the "
                         "sub-stepped refinements of Chen et al. "
                         "arXiv:2605.23872; naive is plain reapplication; "
                         "loop is fixed-K recurrent passes with zero-init "
                         "residual and input-injection gates")
    ap.add_argument("--think-steps", type=int, default=1, dest="think_steps",
                    help="sub-steps K at serving; with --think-random this "
                         "is the maximum sampled per step (Huginn-style: "
                         "random r per sequence so the checkpoint serves "
                         "every K it trained at, Geiping et al. NeurIPS'25)")
    ap.add_argument("--think-anchor", type=float, default=0.0,
                    dest="think_anchor",
                    help="beta in beta*g(x0)+(1-beta)*x_K (Alg.3 eq.16); "
                         "0 is pure damped Euler, 1 is the plain pass")
    ap.add_argument("--think-lo", type=int, default=-1, dest="think_lo",
                    help="first layer of the damped_layer window; -1 keeps "
                         "the model's quarter-depth default")
    ap.add_argument("--think-hi", type=int, default=-1, dest="think_hi",
                    help="last layer of the damped_layer window; -1 keeps "
                         "the model's half-depth default")
    ap.add_argument("--think-random", action="store_true", dest="think_random",
                    help="sample K per step from 1..--think-steps with "
                         "weights favouring small K (1 is the identity "
                         "path, so pre-think behaviour is trained too)")
    ap.add_argument("--freeze-trunk", action="store_true", dest="freeze_trunk",
                    help="train only loop_ parameters; keep every base weight "
                         "frozen so K=1 behaviour is preserved")
    a = ap.parse_args()
    if not 0 < a.save_every < a.steps:
        ap.error("--save-every must be > 0 and < --steps (%d), got %d: 0 saves "
                 "only at the end and >= steps saves nothing mid-run"
                 % (a.steps, a.save_every))
    if a.think_steps < 1:
        ap.error("--think-steps must be >= 1, got %d: naive thinking runs the "
                 "stack that many times (0 is no pass at all) and --think-random "
                 "samples from 1..--think-steps (an empty range)"
                 % a.think_steps)
    if a.think_mode == "loop" and a.think_random:
        ap.error("--think-random is not supported with --think-mode loop: "
                 "the clean recurrence experiment uses one fixed K")
    if not 0.0 <= a.think_anchor <= 1.0:
        ap.error("--think-anchor must be in [0, 1], got %r: it is the beta in "
                 "beta*g(x0)+(1-beta)*x_K" % a.think_anchor)
    if a.think_lo >= 0 and a.think_hi >= 0 and a.think_lo > a.think_hi:
        ap.error("--think-lo %d is above --think-hi %d: the damped window is "
                 "empty" % (a.think_lo, a.think_hi))
    if a.kl_weight < 0.0:
        ap.error("--kl-weight must be >= 0, got %r" % a.kl_weight)
    if a.kl_weight and not a.kl_anchor:
        ap.error("--kl-weight %.3f needs --kl-anchor: the term is a distance "
                 "to a checkpoint, and there is no default arm to hold"
                 % a.kl_weight)
    if a.kl_weight and a.chunk:
        ap.error("--kl-weight is read from one full forward and --chunk splits "
                 "the forward into graph boundaries; run at --chunk 0 or drop "
                 "the anchor")
    carry = a.carry or a.window
    return a, ap, carry


def checkpoint_arm(a, model, kw, data=None):
    """The arm a checkpoint records, built from the live model.

    The geometry is the live one, not the base's: a run that widens the window and
    then writes back the kwargs it loaded produces a checkpoint claiming 128, and
    the checkpoint is what serving loads. The mechanisms that change how a decode
    runs - thinking, summarised carry, the sink - are recorded beside it because a
    loader that cannot read them serves a different model than the one trained:
    the think window and the summary geometry were saved nowhere, so a serving
    loader reconstructed defaults instead of the recipe.
    """
    arm = dict(kw)
    arm["window"] = model.window
    arm["carry"] = getattr(model, "carry", model.win_kv)
    arm["win_kv"] = model.win_kv
    arm["tile"] = model.tile
    arm["detach_carry"] = bool(getattr(model, "detach_carry", False))
    # Trace-format targets ("derivation >> command") change serving:
    # the grammar constraint must stay off until the marker, and the
    # rust backend cannot carry the hand-off. Record the format on
    # the arm so the loader applies it without an env var.
    _tf = _os.path.join(a.data if data is None else data, "train.jsonl")
    try:
        with open(_tf, encoding="utf-8") as _fh:
            _sample = [_fh.readline() for _ in range(200)]
        if any(" >> " in ln for ln in _sample):
            arm["trace_format"] = 1
    except OSError as _e:
        sys.stderr.write("rebar: could not inspect %s for trace format: %s\n"
                         % (_tf, _e))
    if getattr(a, "think_mode", "off") != "off":
        # The trained serving config, recorded on the arm so a loader
        # can apply it without an env var nobody remembers setting.
        think = {"mode": a.think_mode, "steps": a.think_steps,
                 "anchor": a.think_anchor,
                 "random": bool(a.think_random)}
        if a.think_lo >= 0:
            think["lo"] = int(getattr(model, "think_lo", a.think_lo))
        if a.think_hi >= 0:
            think["hi"] = int(getattr(model, "think_hi", a.think_hi))
        arm["think"] = think
    if getattr(model, "summary_tiles", 0):
        arm["summary_tiles"] = int(model.summary_tiles)
        arm["summary_rate"] = int(getattr(model, "summary_rate", 2) or 2)
        _rates = sorted(int(r) for r in
                        (getattr(model, "summary_rates", None) or []))
        if _rates:
            arm["summary_rates"] = _rates
    if getattr(model, "sink_tiles", 0):
        arm["sink_tiles"] = int(model.sink_tiles)
    if getattr(model, "ptr_variant", ""):
        arm["ptr_variant"] = model.ptr_variant
    return arm


def _prepare(a, ap, carry):
    why = check_reach(a.window, carry, a.summary_tiles,
                      min(a.summary_rates) if a.summary_rates else a.summary_rate)
    if why:
        return ("error", why)
    resume_state = None
    if getattr(a, "resume", ""):
        if not _os.path.exists(a.resume):
            return ("error", "--resume %s: file not found" % a.resume)
        try:
            resume_state = torch.load(a.resume, map_location="cpu",
                                      weights_only=False)
        except Exception as exc:
            return ("error", "--resume %s: %s" % (a.resume, exc))
        if not isinstance(resume_state, dict) \
                or not isinstance(resume_state.get("model"), dict):
            return ("error", "--resume %s: not a training checkpoint" % a.resume)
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

    # Build grafts BEFORE the state load so warm checkpoints keep their
    # trained graft weights. Loading without them (the old call) made
    # set_geometry attach fresh modules and the load report them as
    # "unexpected, dropped" - every warm restart silently retrained
    # the pointer/compressor from init (found 11/12/26 on s2r8k4 ph2).
    load_path = a.resume if resume_state is not None else a.ckpt
    saved_kw = {}
    if _os.path.exists(load_path):
        try:
            _head = torch.load(load_path, map_location="cpu", weights_only=True)
            if isinstance(_head, dict):
                saved_kw = _head.get("arm_kw") or {}
        except Exception:
            saved_kw = {}
    if not getattr(a, "allow_regauge", False):
        why = geometry_mismatch(a.window, carry, saved_kw)
        if why:
            return ("error", why)
    model, ck, kw, pidx = load_model(
        load_path, dev, use_index=a.use_index,
        summary=int(a.summary_tiles or 0), rate=a.summary_rate,
        rates=a.summary_rates, copy_ngram=a.copy_ngram,
        pointer_head=1 if a.pointer_head else 0,
        loop=(a.think_mode == "loop"),
        weights_only=(resume_state is None))
    set_geometry(model, a.window, carry, a.tile, a.detach_carry, a.sink,
                 a.summary_tiles, a.summary_rate, a.recon_weight, a.summary_ramp,
                 rates=a.summary_rates, copy=a.copy_ngram or None,
                 pointer=1 if a.pointer_head else None)
    aligned_chunk(a.chunk, getattr(model, "tile", 0))
    # The copy bonus is a hard logit add, so its strength is the difference
    # between a helpful induction prior and a model that repeats whenever an
    # n-gram does. Set it before the optimizer exists so the value the run
    # records is the value it trained from.
    if getattr(a, "copy_beta_init", None) is not None:
        if not hasattr(model, "copy_beta"):
            ap.error("--copy-beta-init asks for a copy table and this arm has "
                     "none: pass --copy-ngram as well")
        with torch.no_grad():
            model.copy_beta.fill_(float(a.copy_beta_init))
        print("copy beta starts at %.3f" % float(model.copy_beta))
    # The aux target is only read by the pointer head, so a weight with no
    # head would build a seq-length target per row and train nothing with it.
    # Refuse before the data is loaded instead of accepting a flag that does
    # nothing (the recon weight and the summary rates are refused the same way).
    ptr_w = float(getattr(a, "ptr_aux_weight", 0.0) or 0.0)
    if ptr_w and not int(getattr(model, "pointer_head", 0) or 0):
        ap.error("--ptr-aux-weight %.4f asks for pointer supervision and this "
                 "model has no pointer head: pass --pointer-head as well"
                 % ptr_w)
    want_aux = bool(ptr_w) and int(getattr(model, "pointer_head", 0) or 0) > 0
    model.ptr_variant = str(getattr(a, "ptr_variant", "") or "")
    if int(getattr(model, "pointer_head", 0) or 0):
        _pdev = next(model.parameters()).device
        with torch.no_grad():
            if getattr(a, "ptr_rel_init", None) is not None:
                model.ptr_rel_bias.copy_(
                    float(a.ptr_rel_init)
                    * torch.arange(8, device=_pdev, dtype=torch.float32))
            if getattr(a, "ptr_cursor_init", None) is not None:
                model.ptr_state_kernel.copy_(
                    float(a.ptr_cursor_init)
                    * torch.tensor([0.0, 0.5, 1.0, 0.5, 0.0], device=_pdev))
    if a.grad_ckpt:
        model.grad_ckpt = True
    if a.think_mode != "off":
        model.think_mode = a.think_mode
        model.think_steps = a.think_steps
        model.think_anchor = a.think_anchor
        if a.think_mode == "naive":
            model.n_passes = a.think_steps
        if a.think_lo >= 0:
            model.think_lo = a.think_lo
        if a.think_hi >= 0:
            model.think_hi = a.think_hi
        print("think: mode %s steps %d anchor %.2f random %s"
              % (a.think_mode, a.think_steps, a.think_anchor, a.think_random))
        if a.think_mode == "damped_layer":
            nblk = len(model.blocks)
            lo = a.think_lo if a.think_lo >= 0 else nblk // 4
            hi = (a.think_hi if a.think_hi >= 0
                  else lo + max(1, nblk // 2) - 1)
            if not (0 <= lo <= hi < nblk):
                ap.error("--think-lo/--think-hi window [%d,%d] is outside the "
                         "model's %d blocks" % (lo, hi, nblk))
    if a.window != 128 or carry != 128:
        print("window: reach %d bytes, carry %d keys (default 128/128)"
              % (a.window, carry))
    cadence = cadence_warning(a.steps, a.save_every)
    if cadence:
        print("note: " + cadence)
    model.train()
    if getattr(a, "freeze_trunk", False):
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("loop_"))
        n_loop = sum(1 for p in model.parameters() if p.requires_grad)
        if not n_loop:
            ap.error("--freeze-trunk needs loop parameters; use "
                     "--think-mode loop with a loop-capable model")
        print("freeze: trunk frozen, %d loop tensors trainable" % n_loop)
    _ptr = [p for n, p in model.named_parameters() if n.startswith("ptr_")]
    if _ptr and int(getattr(model, "pointer_head", 0) or 0):
        # A cold head on a warm trunk needs its own rate: measured on s2p8k,
        # the pointer's gradient at the trunk rate is ~0.001-0.007 against
        # the trunk's ~1.0, and Adam at 3e-5 for 2,400 steps moved it by
        # 0.1% of its norm (init). The probe that reached 99.6% trained this
        # head at 1e-3 with a cosine schedule; that is the default here.
        model.ptr_lr = float(a.ptr_lr or 1e-3)
        model.ptr_aux_weight = float(getattr(a, "ptr_aux_weight", 0.0) or 0.0)
        _trunk = [p for n, p in model.named_parameters()
                  if not n.startswith("ptr_")]
        opt = torch.optim.AdamW(
            [{"params": _trunk, "lr": a.lr},
             {"params": _ptr, "lr": model.ptr_lr, "weight_decay": 0.0}],
            lr=a.lr)
        opt_sched = torch.optim.lr_scheduler.LambdaLR(opt, [
            lambda _s: 1.0,
            lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(
                math.pi * min(s, a.steps) / max(1, a.steps)))])
    else:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=a.lr)
        opt_sched = None
    # The anchor is a frozen copy of the arm this run started from, hung on the
    # model so the step can reach it without threading another parameter through
    # the loop's already long signature. It is never in the optimizer:
    # requires_grad is off for every tensor.
    #
    # Kept in a plain dict rather than as an attribute, because assigning an
    # nn.Module to a Module attribute registers it as a submodule: the anchor
    # would then appear in every saved state dict (12 MB of it) and in the
    # weight hash that names the arm.
    model._kl = None
    _kl_weight = float(getattr(a, "kl_weight", 0.0) or 0.0)
    if _kl_weight > 0.0:
        anchor, _ack, _akw, _apid = load_model(a.kl_anchor, dev,
                                              weights_only=True)
        _arec = _ack.get("arm_kw") or {}
        _aw = int(_arec.get("window") or a.window)
        set_geometry(anchor, _aw, int(_arec.get("carry") or 0) or _aw)
        anchor.eval()
        for _p in anchor.parameters():
            _p.requires_grad_(False)
        model._kl = {"anchor": anchor, "weight": _kl_weight}
        print("anchor: %s at window %d, KL weight %.3f"
              % (_os.path.basename(a.kl_anchor), _aw, _kl_weight))
    if resume_state is not None:
        saved_opt = resume_state.get("optimizer")
        if isinstance(saved_opt, dict):
            try:
                opt.load_state_dict(saved_opt)
            except Exception as exc:
                return ("error", "--resume optimizer state: %s" % exc)
        saved_sched = resume_state.get("scheduler")
        if opt_sched is not None and isinstance(saved_sched, dict):
            try:
                opt_sched.load_state_dict(saved_sched)
            except Exception:
                pass
        a._resume_state = resume_state
        a._resume_step = int(resume_state.get("step") or 0)
        print("resume: %s at step %d/%d"
              % (a.resume, a._resume_step, a.steps), flush=True)
    else:
        a._resume_state = None
        a._resume_step = 0

    _skipped = []
    _short_value_only = bool(getattr(a, "value_only_short", False))
    _target_only_short = bool(getattr(a, "target_only_short", False))
    if _short_value_only and _target_only_short:
        ap.error("--value-only-short and --target-only-short are exclusive")
    _oov_share = float(getattr(a, "oov_share", 0.0) or 0.0)
    _replay_share = float(getattr(a, "replay_share", 0.0) or 0.0)
    _oov_full_share = float(getattr(a, "oov_full_share", 0.0) or 0.0)
    if not (0.0 <= _oov_share < 1.0):
        ap.error("--oov-share must be in [0, 1), got %r" % _oov_share)
    for _name, _val in (("--replay-share", _replay_share),
                        ("--oov-full-share", _oov_full_share)):
        if not (0.0 <= _val < 1.0):
            ap.error("%s must be in [0, 1), got %r" % (_name, _val))
    _new_mix = bool(_replay_share or _oov_full_share)
    if _new_mix and _oov_share + _replay_share + _oov_full_share >= 1.0:
        ap.error("--oov-share + --replay-share + --oov-full-share must be "
                 "< 1.0, got %.4f"
                 % (_oov_share + _replay_share + _oov_full_share))

    def _build_short_streams(path, mask_policy=None):
        if mask_policy is not None:
            _kwargs = dict(value_only=(mask_policy == "value"),
                           want_masks=True, mask_policy=mask_policy)
            if want_aux:
                streams, _, masks, aux = build_streams(
                    path, a.seq, None, skipped=_skipped, want_aux=True,
                    **_kwargs)
                return streams, masks, aux
            streams, _, masks = build_streams(
                path, a.seq, None, skipped=_skipped, **_kwargs)
            return streams, masks, None
        if _short_value_only and want_aux:
            streams, _, masks, aux = build_streams(
                path, a.seq, None, skipped=_skipped,
                value_only=True, want_masks=True, want_aux=True)
            return streams, masks, aux
        if _short_value_only:
            streams, _, masks = build_streams(
                path, a.seq, None, skipped=_skipped,
                value_only=True, want_masks=True)
            return streams, masks, None
        if _target_only_short:
            # Targeted loss: score the canonical target body (template plus
            # slot value) and its terminators, not the paraphrased prompt the
            # model can already copy. The template is what the frozen-trunk
            # Combo A run failed to write on rewrite rows.
            if want_aux:
                streams, _, masks, aux = build_streams(
                    path, a.seq, None, skipped=_skipped,
                    mask_policy="target", want_masks=True, want_aux=True)
                return streams, masks, aux
            streams, _, masks = build_streams(
                path, a.seq, None, skipped=_skipped,
                mask_policy="target", want_masks=True)
            return streams, masks, None
        if want_aux:
            streams, _, aux = build_streams(
                path, a.seq, None, skipped=_skipped, want_aux=True)
            return streams, None, aux
        streams, _ = build_streams(path, a.seq, None, skipped=_skipped)
        return streams, None, None

    if _new_mix:
        _short_pools = {}

        def _add_pool(name, path, policy):
            if not _os.path.exists(path):
                ap.error("%s: missing %s" % (name, path))
            streams, masks, aux = _build_short_streams(
                path, mask_policy=policy)
            if not streams:
                ap.error("%s %s produced no training streams at seq %d"
                         % (name, path, a.seq))
            _short_pools[name] = (streams, masks, aux)

        _base_policy = ("value" if _short_value_only else
                        "target" if _target_only_short else "full")
        _add_pool("base", _os.path.join(a.data, "train.jsonl"),
                  _base_policy)
        _shares = {}
        if _replay_share > 0:
            _replay_dir = getattr(a, "replay_data", "") or a.data
            _add_pool("replay",
                      _os.path.join(_replay_dir, "train.jsonl"), "full")
            _shares["replay"] = _replay_share
        if _oov_share > 0 or _oov_full_share > 0:
            _oov_dir = getattr(a, "oov_data", "") or a.data
            _oov_path = _os.path.join(_oov_dir, "train_oov.jsonl")
            if _oov_share > 0:
                _add_pool("oov_value", _oov_path, "value")
                _shares["oov_value"] = _oov_share
            if _oov_full_share > 0:
                _add_pool("oov_full", _oov_path, "target")
                _shares["oov_full"] = _oov_full_share
        _order, _counts = intent_mix.mix_pools(
            {name: pool[0] for name, pool in _short_pools.items()},
            _shares, a.seed + 3)
        tr_streams = [_short_pools[name][0][index]
                      for name, index in _order]
        tr_masks = [_short_pools[name][1][index]
                    for name, index in _order]
        tr_aux = ([_short_pools[name][2][index]
                   for name, index in _order] if want_aux else None)
        print("short mix: base %d, %s (total %d)"
              % (len(_short_pools["base"][0]),
                 ", ".join("%s %d" % (name, _counts.get(name, 0))
                           for name in sorted(_shares)),
                 len(tr_streams)))
    else:
        tr_streams, tr_masks, tr_aux = _build_short_streams(
            a.data + "/train.jsonl")
    if _skipped:
        print("train streams: skipped %d example(s) longer than %d bytes"
              % (len(_skipped), a.seq))
    if not tr_streams:
        ap.error("--data %s produced no training streams at seq %d: every "
                 "example is empty or longer than the sequence"
                 % (a.data, a.seq))
    if not _new_mix and _oov_share > 0:
        _oov_dir = getattr(a, "oov_data", "") or a.data
        _oov_path = _os.path.join(_oov_dir, "train_oov.jsonl")
        if not _os.path.exists(_oov_path):
            ap.error("--oov-share %.2f requested but %s does not exist"
                     % (_oov_share, _oov_path))
        _oov_streams, _oov_masks, _oov_aux = _build_short_streams(_oov_path)
        if not _oov_streams:
            ap.error("--oov-data %s produced no training streams at seq %d"
                     % (_oov_dir, a.seq))
        _n_oov = max(1, int(round(
            _oov_share * len(tr_streams) / max(1e-9, 1.0 - _oov_share))))
        _pick_oov = random.Random(a.seed + 3)
        if _n_oov <= len(_oov_streams):
            _chosen_oov = _pick_oov.sample(range(len(_oov_streams)), _n_oov)
        else:
            _chosen_oov = [_pick_oov.randrange(len(_oov_streams))
                           for _ in range(_n_oov)]
        tr_streams.extend(_oov_streams[i] for i in _chosen_oov)
        if tr_masks is not None:
            tr_masks.extend(_oov_masks[i] for i in _chosen_oov)
        if tr_aux is not None:
            tr_aux.extend(_oov_aux[i] for i in _chosen_oov)
        print("oov mix: +%d streams from %s (%.1f%% of %d streams)"
              % (_n_oov, _oov_path,
                 100.0 * _n_oov / max(1, len(tr_streams)), len(tr_streams)))
    va_rows = [json.loads(l_) for l_ in open(a.data + "/val.jsonl")]
    print("train streams: %d (%d bytes), val rows: %d"
          % (len(tr_streams), len(tr_streams) * a.seq, len(va_rows)))
    long_rows, va_long = [], []
    if a.long:
        long_rows, n_long, n_skip = long_pool(a.long + "/train.jsonl", a.seq,
                                              random.Random(a.seed),
                                              window=a.window,
                                              value_only=a.value_only,
                                              want_aux=want_aux)
        va_long = long_pool(a.long + "/val.jsonl", a.seq,
                            random.Random(a.seed + 1), window=a.window,
                            value_only=a.value_only, want_aux=False)[0]
        print("long pool: %d examples from %d rows (%d did not fit %d bytes), "
              "val %d, share %.2f, loss %s"
              % (len(long_rows), n_long, n_skip, a.seq, len(va_long),
                 a.long_share, "value only" if a.value_only else "whole target"))
        if not long_rows:
            ap.error("--long %s produced no examples that fit %d bytes"
                     % (a.long, a.seq))
    if _short_value_only:
        print("short loss: value only (slot-value and terminator bytes)")
    source = BatchSource(tr_streams, long_rows, a.batch, a.seq, dev,
                         want_aux=want_aux, short_masks=tr_masks,
                         short_aux=tr_aux)

    def val_pass():
        """Val CE over packed single-example rows + exact-decode on a small
        sample. Full decode accuracy is measured once by eval_intent.py after
        training - the per-byte re-prefill decode is too slow to run over the
        whole val set on every checkpoint."""
        model.eval()
        # The prompt key mask belongs to a training batch; validation runs
        # other shapes through chunked_logits, so it is cleared here and put
        # back after (the next training step sets its own anyway).
        _saved_kmask = getattr(model, "ptr_key_mask", None)
        model.ptr_key_mask = None
        _saved_think = getattr(model, "think_steps", None)
        if getattr(a, "think_mode", "off") != "off":
            # Val at the serving K, not at whatever K the last training
            # step sampled: a val number that moves with the sampler
            # cannot be compared across steps.
            model.think_steps = a.think_steps
            if a.think_mode == "naive":
                model.n_passes = a.think_steps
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
                for ids, mask, _aux in va_long[:40]:
                    t = torch.tensor([ids], device=dev, dtype=torch.long)
                    logits = fwd(t)
                    m = torch.tensor(mask, device=dev, dtype=torch.bool)
                    lces.append(float(F.cross_entropy(
                        logits[0, :-1][m].float(), t[0, 1:][m])))
                long_ce = sum(lces) / len(lces)
        if _saved_think is not None:
            model.think_steps = _saved_think
            if a.think_mode == "naive":
                model.n_passes = _saved_think
        model.ptr_key_mask = _saved_kmask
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

    def checkpoint(step, path, extra=None):
        """Write what a resume needs, and say where it went.

        A smoke can afford one save at the end; an eight-hour run cannot, because
        one failure then costs the whole night and afterwards the recipe looks like
        it simply did not work - which is the failure mode this repository keeps
        paying for. What is written is the weights, the arm's kwargs, the step, and
        a digest another run can be held against.
        """
        # The live geometry, not the base's: see checkpoint_arm.
        arm = checkpoint_arm(a, model, kw)
        state = {"model": model.state_dict(), "arm_kw": arm, "steps": a.steps,
                 "base": a.ckpt, "step": step}
        if a.use_index:
            state["index_state"] = index_state_dict(pidx)
        if extra:
            state.update(extra)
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
    # The packed lists are not returned: BatchSource already holds their
    # tensor form, and keeping both alive would double the data the prestack
    # was meant to stop rebuilding. The record only needs the long pool's
    # length and whether it is non-empty, which a range carries.
    return (model, dev, opt, len(long_rows), val_pass,
            report, checkpoint, (ce0, ex0), pidx, step_path, val_on,
            opt_sched, source)


def _train_loop(a, model, opt, source, pidx,
                val_pass, report, checkpoint, dev, opt_sched, step_path,
                val_on, start_step=0, resume_state=None, pause_path=""):
    t0 = time.time()
    ce = ex = float("nan")
    last = 0.0
    order = torch.randperm(source.n)
    ptr = 0
    pick = random.Random(a.seed + 2)
    if resume_state is not None:
        loop = resume_state.get("loop") or {}
        if isinstance(loop, dict):
            if isinstance(loop.get("order"), (list, tuple)):
                order = torch.tensor(loop["order"], dtype=torch.long)
            ptr = int(loop.get("ptr", 0) or 0)
            pick_state = loop.get("pick")
            if isinstance(pick_state, (list, tuple)):
                try:
                    pick.setstate(tuple(pick_state))
                except Exception:
                    pass
            torch_rng = loop.get("torch_rng")
            if torch_rng is not None:
                try:
                    torch.set_rng_state(torch_rng)
                except Exception:
                    pass
            random_state = loop.get("random_state")
            if isinstance(random_state, (list, tuple)):
                try:
                    random.setstate(tuple(random_state))
                except Exception:
                    pass
            if dev == "cuda" and loop.get("cuda_rng") is not None:
                try:
                    torch.cuda.set_rng_state(loop["cuda_rng"])
                except Exception:
                    pass
        print("resume: loop state restored at step %d" % start_step, flush=True)

    def _resume_extra(step, order, ptr, pick):
        loop_state = {
            "step": int(step),
            "order": (order.tolist() if hasattr(order, "tolist")
                      else list(order)),
            "ptr": int(ptr),
            "pick": pick.getstate(),
            "torch_rng": torch.get_rng_state(),
            "random_state": random.getstate(),
        }
        if dev == "cuda":
            loop_state["cuda_rng"] = torch.cuda.get_rng_state()
        extra = {"optimizer": opt.state_dict(), "loop": loop_state}
        if opt_sched is not None:
            extra["scheduler"] = opt_sched.state_dict()
        return extra

    _ptr_frozen = False
    if a.ptr_only_steps and int(getattr(model, "pointer_head", 0) or 0) \
            and start_step < a.ptr_only_steps:
        for _n, _p in model.named_parameters():
            _p.requires_grad_(_n.startswith("ptr_"))
        model._ptr_detach_h = True
        _ptr_frozen = True
    for step in range(start_step + 1, a.steps + 1):
        if _STOP_REQUESTED:
            if pause_path and step - 1 >= start_step:
                checkpoint(step - 1, pause_path,
                           extra=_resume_extra(step - 1, order, ptr, pick))
                print("PAUSED at step %d; resume checkpoint %s"
                      % (step - 1, pause_path), flush=True)
            return last, ce, ex, time.time() - t0, True
        if _ptr_frozen and step > a.ptr_only_steps:
            for _p in model.parameters():
                _p.requires_grad_(True)
            model._ptr_detach_h = False
            _ptr_frozen = False
            print("pointer warmup done at step %d: trunk unfrozen" % step,
                  flush=True)
        # A short stream is a run of replayed pairs and every byte after the first
        # is scored, as it always was. A long example is a document window scored
        # on its target bytes alone, and the two mix by replacing samples rather
        # than by a second loop: with no --long the mask is all ones, so the
        # arithmetic is the recipe that produced every earlier rung.
        batch, mask, aux_batch, order, ptr = draw_step(
            source, order, ptr, pick, a.long_share)
        if aux_batch is not None:
            model.ptr_aux_full = aux_batch
        if getattr(a, "ptr_prompt_mask", False) and int(
                getattr(model, "pointer_head", 0) or 0):
            model.ptr_key_mask = prompt_key_mask(batch)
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
        if getattr(a, "think_random", False):
            # Huginn-style random recurrence count per step: weights
            # favour small K, K=1 is the identity path the frozen arm
            # already serves, so thinking is installed without
            # un-training the plain pass.
            mx = int(a.think_steps)
            ks = list(range(1, mx + 1))
            model.think_steps = int(pick.choices(
                ks, weights=[mx + 1 - k for k in ks])[0])
            if a.think_mode == "naive":
                model.n_passes = model.think_steps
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
            aux = ptr_aux_term(model)
            _loss = loss
            if term is not None:
                _loss = _loss + term
            if aux is not None:
                _loss = _loss + aux
            # The anchor forward is a second model on the same batch, under
            # no_grad: it costs one more forward and contributes no graph.
            _kl = getattr(model, "_kl", None)
            if _kl is not None:
                with torch.no_grad():
                    anchor_logits, _ = _kl["anchor"](batch,
                                                     ids_cpu=batch.cpu())
                _loss = _loss + anchor_kl(logits, anchor_logits, mask,
                                         _kl["weight"])
            _loss.backward()
        opt.step()
        if opt_sched is not None:
            opt_sched.step()
        last = float(loss.detach())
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
            checkpoint(step, step_path(a.out, step),
                       extra=_resume_extra(step, order, ptr, pick))
        if val_on and (step % a.val_every == 0 or step == a.steps):
            ce, ex, long_ce = val_pass()
            report(step, ce, ex, long_ce)
    return last, ce, ex, time.time() - t0, False



def main():
    global _STOP_REQUESTED
    a, ap, carry = _parse_args()
    prep = _prepare(a, ap, carry)
    if prep[0] == "error":
        ap.error(prep[1])
    (model, dev, opt, long_count, val_pass, report,
     checkpoint, _base, pidx, step_path, val_on, opt_sched, source) = prep
    ce0, ex0 = _base
    _STOP_REQUESTED = False
    pause_path = getattr(a, "pause_file", "") or (a.out + ".resume.pt")
    resume_state = getattr(a, "_resume_state", None)
    start_step = int(getattr(a, "_resume_step", 0) or 0)

    def _request_stop(signum, _frame):
        global _STOP_REQUESTED
        _STOP_REQUESTED = True
        print("signal %d: pausing at the next step boundary" % signum,
              flush=True)

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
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
    record_run(a, run_record(a, model, carry, dev, range(long_count), "start",
                             base=(ce0, ex0)))
    last_loss, ce, ex, elapsed, paused = _train_loop(
        a, model, opt, source, pidx, val_pass, report,
        checkpoint, dev, opt_sched, step_path, val_on,
        start_step=start_step, resume_state=resume_state,
        pause_path=pause_path)
    if paused:
        return
    digest = checkpoint(a.steps, a.out)
    try:
        if _os.path.exists(pause_path):
            _os.remove(pause_path)
    except OSError:
        pass
    record_run(a, run_record(a, model, carry, dev, range(long_count), "end",
                             base=(ce0, ex0),
                             measured={
                                 "peak_gb": (round(torch.cuda.max_memory_allocated()
                                                   / 1e9, 2)
                                             if dev == "cuda" else None),
                                 "seconds": round(elapsed, 1),
                                 "last_loss": round(last_loss, 6),
                                 "val_ce": (None if a.no_val
                                            else round(float(ce), 4)),
                                 "val_exact": (None if a.no_val
                                               else round(float(ex), 4)),
                                 "weights_sha256": digest,
                             }))


if __name__ == "__main__":
    main()
