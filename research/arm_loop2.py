"""Identity-initialised recurrence over the final two REBAR blocks.

The first pass is the untouched base model. Each extra pass learns one linear
delta from the pass-1 state; both the delta weight and embedding injection
start at zero, so two passes are initially bit-identical to one pass while the
gradient into both controls remains nonzero.
"""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


NAME = "loop2"
INFER_PASSES = 2


class _LoopControl2(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pass_w = nn.Parameter(torch.zeros(()))
        self.emb_w = nn.Parameter(torch.zeros(()))
        self.halt_head = nn.Linear(d, 1)
        self.register_buffer("halt_correct_total", torch.zeros(()))
        self.register_buffer("halt_count_total", torch.zeros(()))
        self.register_buffer("halt_positive_total", torch.zeros(()))


def build(model) -> int:
    if getattr(model, "_loop2_arm_built", False):
        return 0
    if len(model.blocks) < 2:
        raise ValueError("loop2 arm needs at least two blocks")

    control = _LoopControl2(model.d).to(
        device=model.emb.weight.device, dtype=model.emb.weight.dtype)
    model.add_module("loop_control", control)
    model._loop2_arm_built = True
    if not hasattr(model, "n_passes"):
        model.n_passes = 1

    state = {"emb": None, "tile_fresh": True, "loop_fresh": True,
             "pass": 0, "first": {}, "h": [], "pass1_final": None,
             "extra_base": None}
    model._loop2_arm_state = state

    def capture_embedding(_module, _inputs, output):
        state["emb"] = output
        state["tile_fresh"] = True
        state["loop_fresh"] = True
        state["pass"] = 0
        state["first"].clear()
        state["h"].clear()
        state["pass1_final"] = None
        state["extra_base"] = None

    state["handles"] = [model.emb.register_forward_hook(capture_embedding)]
    originals = [block.forward for block in model.blocks]
    loop_start = len(model.blocks) - 2

    for li in range(loop_start):
        original = originals[li]

        def single_pass(x, pos, wk_buf, wv_buf, *args, _li=li,
                        _original=original, **kwargs):
            if state["tile_fresh"]:
                y, k, v = _original(x, pos, wk_buf, wv_buf, *args, **kwargs)
                state["first"][_li] = (y, k, v)
                if _li == loop_start - 1:
                    state["tile_fresh"] = False
                return y, k, v
            _, k, v = state["first"][_li]
            return state["pass1_final"], k, v

        model.blocks[li].forward = single_pass

    original = originals[loop_start]

    def loop_input(x, pos, wk_buf, wv_buf, *args, _original=original, **kwargs):
        if state["loop_fresh"]:
            state["loop_fresh"] = False
            state["pass"] = 0
        else:
            state["pass"] += 1
            x = x + control.emb_w * state["emb"]
            state["extra_base"] = x
        return _original(x, pos, wk_buf, wv_buf, *args, **kwargs)

    model.blocks[loop_start].forward = loop_input
    original = originals[-1]

    def loop_output(x, pos, wk_buf, wv_buf, *args, **kwargs):
        y, k, v = original(x, pos, wk_buf, wv_buf, *args, **kwargs)
        if state["pass"] == 0:
            state["pass1_final"] = y
        else:
            base = state["extra_base"]
            y = base + control.pass_w * (y - base)
        state["h"].append(y)
        return y, k, v

    model.blocks[-1].forward = loop_output
    return sum(p.numel() for p in control.parameters())


def _sample_passes(ctx):
    if int(ctx.get("step", 0)) < 2400:
        return 1
    return 2 if float(ctx["rng"].random()) < 0.5 else 1


def step(model, ids, opt, ctx) -> dict:
    opt.zero_grad(set_to_none=True)
    previous_passes = getattr(model, "n_passes", 1)
    passes = _sample_passes(ctx)
    model.n_passes = passes
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if ids.is_cuda else nullcontext())

    with amp:
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=ctx["pidx"])
        logits, bank_reads = out if isinstance(out, tuple) else (out, [])
        targets = ids[:, 1:].reshape(-1)
        per_position = F.cross_entropy(
            logits[:, :-1].reshape(-1, ctx["vocab"]).float(), targets,
            reduction="none").view(ids.shape[0], ids.shape[1] - 1)
        ce = per_position.mean()
        loss = ce
        if bank_reads:
            loss = loss + ctx["pc_weight"] * model.predictive_coding_loss(bank_reads)

        rec = {"k": float(passes), "ce": float(ce.detach())}
        if passes == 2:
            states = model._loop2_arm_state["h"]
            if len(states) < 2:
                raise RuntimeError("two-pass forward did not capture two states")
            h1 = torch.cat(states[0::2], dim=1)
            logits1 = F.linear(model.norm(h1), model.emb.weight)
            ce1 = F.cross_entropy(
                logits1[:, :-1].reshape(-1, ctx["vocab"]).float(), targets,
                reduction="none").view_as(per_position)
            improved = (per_position < ce1).float()
            halt_logits = model.loop_control.halt_head(h1[:, :-1]).squeeze(-1).float()
            halt_loss = F.binary_cross_entropy_with_logits(halt_logits, improved)
            loss = loss + 0.05 * halt_loss

            correct = ((halt_logits > 0).bool() == improved.bool()).sum()
            count = improved.numel()
            positives = improved.sum()
            with torch.no_grad():
                model.loop_control.halt_correct_total.add_(correct.float())
                model.loop_control.halt_count_total.add_(count)
                model.loop_control.halt_positive_total.add_(positives)
            rec.update({
                "halt_loss": float(halt_loss.detach()),
                "halt_correct": float(correct),
                "halt_count": float(count),
                "halt_positives": float(positives),
                "halt_acc": float(correct) / count,
                "pass1_ce": float(ce1.mean().detach()),
                "loop_gain": float((ce1.mean() - ce).detach()),
                "improved_frac": float(positives) / count,
            })

        rec["loss"] = float(loss.detach())

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    model.n_passes = previous_passes
    return rec
