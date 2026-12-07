"""Plain next-byte CE: the control every thinking arm is judged against.

Why it exists: with --arms "" the skeleton never calls the optimiser, so a
"base" run only re-measures the checkpoint. Any arm then looks good, because
its delta silently includes 600 steps of ordinary training on ts-train. This
arm is that ordinary training, and nothing else, so an arm's delta_vs_init can
be split into "more of the same" and "the mechanism".

It is also the shape a combined run should start from: mtp,loop,grpo each add
their own term, and this one supplies the trunk CE they are all allowed to
assume.
"""
import torch
import torch.nn.functional as F

NAME = "ce"
INFER_PASSES = 1


def build(model):
    return 0


def step(model, ids, opt, ctx):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=ctx["pidx"])
        lg, bank_reads = out if isinstance(out, tuple) else (out, [])
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, ctx["vocab"]).float(),
                             ids[:, 1:].reshape(-1))
        loss = ce
        if bank_reads:
            try:
                loss = loss + ctx["pc_weight"] * model.predictive_coding_loss(bank_reads)
            except Exception:
                pass
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return {"ce": float(ce.detach())}
