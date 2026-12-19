"""Run preparation, the training loop and the entry point."""
import intent_core  # noqa: F401  (bootstrap: path/import setup)
from intent_core import anchor_kl, cadence_warning, check_reach, decode_once, geometry_mismatch, index_state_dict, load_model, prompt_key_mask, ptr_aux_term, set_geometry, summary_schedule, weights_sha256
from intent_loss import BatchSource, aligned_chunk, chunked_logits, chunked_loss, draw_step, masked_loss, record_run
from intent_cli import _parse_args
import torch.nn.functional as F
import os as _os
from intent_build import build_streams, enc, long_budget, long_example, long_slice, long_pool, value_mask
import intent_mix
import json
import math
import random
from v6 import Rebar6, PersistentIndex, SummaryConv, recon_term
from run_record import rows_digest, run_record
import signal
import sys
import time
import torch



_STOP_REQUESTED = False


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
    # The shape is part of the arm record: a checkpoint written at a swept
    # width/depth is unreadable to a loader that reconstructs the shipped
    # 128x8x4. Only non-default values are written so the shipped record is
    # unchanged.
    for _k, _default in (("d", 128), ("layers", 8), ("heads", 4)):
        _v = int(getattr(model, _k, _default) or _default)
        if _v != _default:
            arm[_k] = _v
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


def _want_aux(a, model):
    """Whether pointer-aux targets are trained: a weight needs a head."""
    return (bool(float(getattr(a, "ptr_aux_weight", 0.0) or 0.0))
            and int(getattr(model, "pointer_head", 0) or 0) > 0)


def _prepare_model(a, ap, carry, resume_state):
    """Load the arm, install the grafts and geometry, build the optimizer."""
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
        weights_only=(resume_state is None),
        d=getattr(a, "d", None), layers=getattr(a, "layers", None),
        heads=getattr(a, "heads", None))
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
    want_aux = _want_aux(a, model)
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

    return model, dev, opt, opt_sched, pidx, kw


def _prepare_data(a, ap, dev, want_aux):
    """Build the short/long training streams and their batch source."""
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
    return source, va_rows, va_long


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
    model, dev, opt, opt_sched, pidx, kw = _prepare_model(
        a, ap, carry, resume_state)
    source, va_rows, va_long = _prepare_data(a, ap, dev, _want_aux(a, model))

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
    # The long pool's count is a record field; the pool itself lives in the
    # BatchSource, so read it from there instead of a local that only
    # _prepare_data has.
    long_count = (int(source.long_ids.shape[0])
                  if source.long_ids is not None else 0)
    return (model, dev, opt, long_count, val_pass,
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
