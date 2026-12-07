"""One-step GRPO reduction: REINFORCE with a group-relative baseline.

The reward is the longest exact byte-prefix match against the real continuation.
There is no critic, importance ratio, or clipping: every sampled sequence is
replayed once at the policy that produced it, so the ratio is exactly one.
"""
import torch
import torch.nn.functional as F

NAME = "grpo"
INFER_PASSES = 1

GROUP = 4
HORIZON = 8
CE_WEIGHT = 0.5
MICRO_BATCH = 4
EPS = 1e-6


def build(model):
    return 0


def _forward(model, ids, pidx):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def _sample_group(model, prefix, pidx):
    current = prefix
    sampled = []
    for _ in range(HORIZON):
        logits = _forward(model, current, pidx)[:, -1].float()
        token = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)
        sampled.append(token)
        current = torch.cat((current, token[:, None]), dim=1)
    return torch.stack(sampled, dim=1)


def _rewards(samples, target):
    matches = samples.eq(target[None])
    lengths = matches.long().cumprod(dim=-1).sum(dim=-1)
    return lengths.float() / HORIZON, lengths


def _advantages(rewards):
    mean = rewards.mean(dim=0, keepdim=True)
    std = rewards.std(dim=0, keepdim=True, unbiased=True)
    return (rewards - mean) / (std + EPS)


def step(model, ids, opt, ctx):
    if ids.shape[1] <= HORIZON:
        raise ValueError("GRPO needs a prefix longer than its 8-byte horizon")
    prefix, target = ids[:, :-HORIZON], ids[:, -HORIZON:]
    batch = ids.shape[0]
    pidx = ctx["pidx"]
    was_training = model.training
    prev_passes = getattr(model, "n_passes", 1)
    prev_read_only = getattr(pidx, "read_only", False)

    opt.zero_grad(set_to_none=True)
    model.n_passes = 1
    model.eval()
    pidx.read_only = True
    try:
        samples = torch.empty(GROUP, batch, HORIZON, dtype=torch.long, device=ids.device)
        for start in range(0, batch, MICRO_BATCH):
            stop = min(start + MICRO_BATCH, batch)
            for group in range(GROUP):
                samples[group, start:stop] = _sample_group(model, prefix[start:stop], pidx)

        rewards, lengths = _rewards(samples, target)
        advantages = _advantages(rewards)
        model.train(was_training)
        rl_loss = torch.zeros((), device=ids.device)
        for start in range(0, batch, MICRO_BATCH):
            stop = min(start + MICRO_BATCH, batch)
            weight = (stop - start) / batch
            for group in range(GROUP):
                with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16,
                                    enabled=ids.is_cuda):
                    seq = torch.cat((prefix[start:stop], samples[group, start:stop]), dim=1)
                    logits = _forward(model, seq, pidx)[:, prefix.shape[1] - 1:].float()
                    logp = F.log_softmax(logits, dim=-1)
                    selected = logp.gather(-1, samples[group, start:stop, :, None]).squeeze(-1)
                    surrogate = -(advantages[group, start:stop, None] * selected).mean()
                scaled = surrogate * (weight / GROUP)
                scaled.backward()
                rl_loss = rl_loss + surrogate.detach() * weight

        # Rollouts and their replay see one fixed index. Only the trunk CE may
        # update it, matching the ordinary CE arm without cross-sample leakage.
        pidx.read_only = prev_read_only
        ce_loss = torch.zeros((), device=ids.device)
        for start in range(0, batch, MICRO_BATCH):
            stop = min(start + MICRO_BATCH, batch)
            weight = (stop - start) / batch
            with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16,
                                enabled=ids.is_cuda):
                logits = _forward(model, ids[start:stop], pidx)[:, :-1].float()
                ce = F.cross_entropy(logits.reshape(-1, ctx["vocab"]),
                                     ids[start:stop, 1:].reshape(-1))
            (CE_WEIGHT * weight * ce).backward()
            ce_loss = ce_loss + ce.detach() * weight

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    finally:
        pidx.read_only = prev_read_only
        model.n_passes = prev_passes
        model.train(was_training)

    return {
        "grpo_loss": float(rl_loss),
        "ce": float(ce_loss),
        "ce_weighted": float(CE_WEIGHT * ce_loss),
        "loss": float(rl_loss + CE_WEIGHT * ce_loss),
        "reward": float(rewards.mean()),
        "prefix_match": float(rewards.mean()),
        "exact8": float((lengths == HORIZON).float().mean()),
        "grpo_active": float((rewards.std(dim=0, unbiased=True) > 0).float().mean()),
        "adv_abs": float(advantages.abs().mean()),
    }
