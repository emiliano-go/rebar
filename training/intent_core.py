"""Model, index, geometry and decode helpers for intent training."""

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
               copy_ngram=0, pointer_head=0, loop=False, weights_only=True,
               d=None, layers=None, heads=None):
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
    # d/layers/heads are opt-in: None keeps the shipped 128x8x4 exactly, and a
    # caller that passes them is running a shape sweep against a checkpoint
    # built at that shape (a warm arm, or a random init written for the sweep).
    m = Rebar6(d=int(d or 128), layers=int(layers or 8),
               heads=int(heads or 4), loop=loop, **kw).to(dev)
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
        pidx = PersistentIndex(table_bits=18, d=m.d, device=dev)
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
