"""Phase 5.2: ReSTEM, sample, verify exactly, and train only on what passed.

Distillation trains on every example equally. Imitation trains on the ones the student can check, so
the gradient is spent on reachable targets. The acceptance is that it beats distillation on the same
number of steps and the same examples.
"""
import torch
import consolidate as C


@torch.no_grad()
def exact_reward(model, ids, targets, prompt_len, idx=None):
    """1.0 if every target byte after the prompt is the argmax, else 0.0."""
    lg = C.logits(model, ids)[:, prompt_len - 1:-1]
    pred = lg.argmax(-1)
    want = targets[:, prompt_len:]
    ok = (pred == want).all(dim=1).float()
    return ok if idx is None else ok[idx]


def sample_batch(pool, rng, n):
    idx = rng.integers(0, len(pool["ids"]), n)
    return idx


def train(model, bank, pool, steps=200, lr=3e-3, batch=8, rng=None):
    """ReSTEM loop: score the batch, keep the passes, step on those only."""
    rng = rng or __import__("numpy").random.default_rng(0)
    C.freeze_teacher(model)
    params = [p for n, p in bank.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    kept_hist = []
    for _ in range(steps):
        idx = sample_batch(pool, rng, batch)
        ids = pool["ids"][idx]
        tg = pool["targets"][idx]
        r = exact_reward(model, ids, tg, pool["prompt_len"])
        keep = r > 0.5
        kept_hist.append(int(keep.sum()))
        if keep.sum() == 0:
            continue
        lg = C.logits(model, ids[keep])
        loss = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), tg[keep].reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return kept_hist


def train_distill(model, bank, pool, steps=200, lr=3e-3, batch=8, rng=None):
    """The control: every example, no verification."""
    rng = rng or __import__("numpy").random.default_rng(0)
    C.freeze_teacher(model)
    params = [p for n, p in bank.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        idx = sample_batch(pool, rng, batch)
        lg = C.logits(model, pool["ids"][idx])
        loss = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), pool["targets"][idx].reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad()
