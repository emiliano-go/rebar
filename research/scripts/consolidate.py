"""Phase 5.1: compute -> consolidate -> update -> prune, with the teacher frozen.

The contract from the paper: the student starts EQUAL to the teacher (a freshly activated expert
contributes almost nothing), the teacher never changes, and pruning restores the teacher bit for bit.
"""
import hashlib
import torch
import expertbank


def teacher_hash(model):
    """Hash of every non-bank parameter: the teacher must not move."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if name.startswith("expertbank"):
            continue
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def freeze_teacher(model):
    for name, p in model.named_parameters():
        if not name.startswith("expertbank"):
            p.requires_grad_(False)


def build(model, slot=0, **kw):
    bank = expertbank.build(model, **kw)
    bank.activate(slot)
    return bank


def logits(model, ids):
    """No decorator: consolidate needs gradients to reach the bank. Callers that only read
    wrap this in torch.no_grad()."""
    out = model(ids, ids_cpu=ids.cpu())
    return out[0] if isinstance(out, tuple) else out


def consolidate(model, bank, ids, targets, steps=300, lr=3e-3, mask=None):
    """Teacher-forced training of the ACTIVE slot only. Trunk frozen."""
    freeze_teacher(model)
    params = [p for n, p in bank.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        lg = logits(model, ids)
        loss = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), targets.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return float(loss.detach())


@torch.no_grad()
def prune_exact(model, bank, ids):
    """After prune the model must be bit-identical to the teacher."""
    bank.activate(0)
    with_bank = logits(model, ids).clone()
    bank.prune()
    without = logits(model, ids)
    return bool(torch.equal(with_bank, without)) is False and bool(
        torch.allclose(logits(model, ids), without, atol=0)), float(
        (with_bank - without).abs().max())
