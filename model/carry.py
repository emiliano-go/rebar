"""Compressed carry for the byte model: pooling, conv summaries, recon loss.

Split out of v6.py so the model file stays under the size cap; v6
imports these names back, so `v6.SummaryConv` and friends (the paths
train_intent reads) are unchanged.
"""
import math

import torch
import torch.nn as nn


def keep_keys(wk, wv, wlim, sink=0):
    """The keys and values that survive a tile join.

    Truncating to the most recent `wlim` keys is window attention without its
    sink, which is the configuration StreamingLLM shows collapsing once the text
    passes the cache size: the model has to put its attention somewhere, so it
    dumps it on the first tokens it ever saw, and deleting those leaves the softmax
    denominator short and the distribution wrong. Keeping the first `sink` keys
    beside the recent ones restores that anchor.

    `sink=0` is the old arithmetic exactly, bit for bit, because a model that never
    sets it must be identical to every run before this existed - the same rule
    `win_kv` inherited. The sink is clamped to `wlim - 1` so a sink larger than the
    window still leaves one recent key, rather than silently showing the model a
    past that ends before the text it is reading.
    """
    if wk.shape[2] <= wlim:
        return wk, wv
    sink = max(0, min(int(sink or 0), int(wlim) - 1))
    if sink <= 0:
        return wk[:, :, -wlim:], wv[:, :, -wlim:]
    recent = int(wlim) - sink
    return (torch.cat([wk[:, :, :sink], wk[:, :, -recent:]], dim=2),
            torch.cat([wv[:, :, :sink], wv[:, :, -recent:]], dim=2))



def _pool_groups(t, rate):
    """Mean-pool the key axis in consecutive groups of `rate`.

    The last group may be shorter than `rate`, and it is averaged over the
    positions it actually has. Padding it with zeros would drag the summary
    toward the origin, and a summary is something a later read attends over: a
    zero vector is not a neutral stand-in for no bytes here, it is evidence that
    every byte here was zero.
    """
    rate = int(rate)
    if rate <= 1:
        return t
    L = t.shape[2]
    n = (L + rate - 1) // rate
    if n * rate == L:
        return t.reshape(t.shape[0], t.shape[1], n, rate, t.shape[3]).mean(3)
    cut = (n - 1) * rate
    head = t[:, :, :cut].reshape(t.shape[0], t.shape[1], n - 1, rate,
                                 t.shape[3]).mean(3)
    tail = t[:, :, cut:].mean(dim=2, keepdim=True)
    return torch.cat([head, tail], dim=2)



def compress_carry(wk, wv, wlim, sink=0, slots=0, rate=2,
                    conv=None, evicted=None):
    """The keys and values that survive a tile join, with the evicted middle kept
    as a summary rather than deleted.

    `keep_keys` keeps the sink and the recent window and deletes everything
    between them, and that deletion is the whole of the reach problem: a byte
    that scrolled out of the window did not become less relevant, it became
    unreachable, and beyond one window the deleted region is most of the
    document. Compressive Transformer's answer is to carry a summarised copy of
    what leaves the window instead of nothing, which is what this does. The bank
    a caller then attends over is [sink][summaries][recent], in that temporal
    order, so a mask that treats every carried key as a real byte of the stream
    stays correct and the attention needs no change.

    `slots=0` returns `keep_keys` unchanged, bit for bit, because a model that
    never sets it must be identical to every run before this existed - the same
    rule `win_kv` and `sink` inherited, and the reason the default can be added
    without touching a published number.

    What this does not do is train the summaries. This is the join, which
    decides what exists; the attention-reconstruction loss that makes a summary
    worth reading belongs in the block, and until it is there these slots are
    carried but not taught. `summary_tiles` is exposed for that reason only once the
    loss exists to justify it.
    """
    if wk.shape[2] <= wlim:
        return wk, wv
    sink = max(0, min(int(sink or 0), int(wlim) - 1))
    slots = max(0, int(slots or 0))
    if slots <= 0:
        return keep_keys(wk, wv, wlim, sink)
    recent = int(wlim) - sink
    end = wk.shape[2] - recent
    pieces_k, pieces_v = [], []
    if sink:
        pieces_k.append(wk[:, :, :sink])
        pieces_v.append(wv[:, :, :sink])
    if end > sink:
        body_k = wk[:, :, sink:end]
        body_v = wv[:, :, sink:end]
        if evicted is not None:
            # What the join discarded, handed back rather than re-derived. The rule
            # for which bytes leave the window lives here and nowhere else, so a
            # caller that needs them for a loss must not compute its own copy: two
            # copies of that rule is how a reconstruction loss starts training
            # against a region the join did not actually throw away.
            evicted.append((body_k, body_v))
        if conv is not None:
            # A learned summary replaces the fixed one. The conv is given the
            # evicted region and nothing else, so what a summary can know is
            # bounded by what was evicted - never by the question.
            pieces_k.append(conv(body_k)[:, :, -slots:])
            pieces_v.append(conv(body_v)[:, :, -slots:])
        else:
            pieces_k.append(_pool_groups(body_k, rate)[:, :, -slots:])
            pieces_v.append(_pool_groups(body_v, rate)[:, :, -slots:])
    pieces_k.append(wk[:, :, -recent:])
    pieces_v.append(wv[:, :, -recent:])
    return torch.cat(pieces_k, dim=2), torch.cat(pieces_v, dim=2)



def copy_candidates(ids, n):
    """The byte that followed the last previous occurrence of each n-gram.

    The hardwired half of an induction head: no attention has to learn to find
    the match, because the match is computed exactly on the ids. For each
    position, take the n-gram ending there, find its most recent previous
    occurrence, and name the byte that followed it. Positions with no previous
    occurrence get candidate -1 (no bonus anywhere). Sorted rather than a
    pairwise matrix, so a 16k window costs a sort, not a 16k-by-16k boolean.

    Returns (candidate (B, T) long with -1 for none).
    """
    n = int(n)
    if n < 1 or n > 8:
        raise ValueError("copy n-gram must be 1..8, got %r" % (n,))
    B, T = ids.shape
    codes = torch.zeros(B, T, dtype=torch.int64, device=ids.device)
    for k in range(n):
        shifted = torch.full_like(ids, -1)
        if k == 0:
            shifted = ids
        elif T > k:
            shifted[:, k:] = ids[:, :T - k]
        codes = codes * 261 + (shifted + 1)
    if T > n - 1:
        # Partial n-grams at the head get unique codes so they never match.
        codes[:, :n - 1] = -(torch.arange(1, n, device=ids.device).unsqueeze(0) + 1)
    order = torch.argsort(codes, dim=1, stable=True)
    sc = torch.gather(codes, 1, order)
    same = sc[:, 1:] == sc[:, :-1]
    prev_sorted = torch.where(same, order[:, :-1],
                              torch.full_like(order[:, :-1], -1))
    prev_idx = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
    prev_idx.scatter_(1, order[:, 1:], prev_sorted)
    cand = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
    valid = prev_idx >= 0
    if bool(valid.any()):
        nxt = (prev_idx.clamp(min=0) + 1).clamp(max=T - 1)
        got = torch.gather(ids, 1, nxt)
        cand = torch.where(valid, got, cand)
    return cand



class SummaryConv(nn.Module):
    """The learned compressor: a group of evicted keys becomes one summary.

    Mean pooling is a fixed summary, which is why it is the control and not the
    mechanism. There is no parameter for a loss to move, so a reconstruction loss
    over pooled summaries trains nothing - and it would read as a null result for
    the idea rather than for the implementation. Compressive Transformer's answer
    is a 1D convolution whose kernel and stride both equal the rate, and that is
    the cheapest parameterised form mapping a group of positions to one. It is
    also the only form whose summary can be wrong in a way a loss can fix.

    The tail is dropped rather than padded. A group shorter than the kernel has no
    conv output, and inventing one by repeating the last key would be a claim about
    the document that the document did not make. The mean path keeps its short tail
    because a mean over what is there is still an honest summary of it; a conv over
    what is not there is not.
    """

    def __init__(self, d, rate, rates=None):
        super().__init__()
        self.rate = max(1, int(rate))
        # One conv per deployed rate (Activation Beacon randomises the ratio per
        # step, so one checkpoint has to serve several). The construction rate's
        # conv is also registered as `conv`, the name every existing checkpoint
        # carries, so a single-rate file loads into a multi-rate module through
        # that alias rather than dropping the compressor as unexpected keys.
        self.rates = sorted({max(1, int(r)) for r in (rates or [self.rate])}
                            | {self.rate})
        self.convs = nn.ModuleDict({
            str(r): nn.Conv1d(int(d), int(d), kernel_size=r, stride=r)
            for r in self.rates})
        self.conv = self.convs[str(self.rate)]

    def forward(self, t, rate=None):
        """(B, H, T, D) -> (B, H, T // rate, D), with the tail dropped.

        `rate` defaults to the rate the join last selected, which is how the
        trainer's per-step randomisation reaches this module without changing
        the call sites `compress_carry` and the reconstruction term share.
        """
        r = max(1, int(rate or self.rate))
        if str(r) not in self.convs:
            raise ValueError(
                "no compressor conv built for rate %d (built: %s); the "
                "construction-rate conv cannot stand in - its kernel is "
                "the rate, so the grouping would come out wrong-shaped "
                "rather than merely inaccurate"
                % (r, ", ".join(self.rates)))
        c = self.convs[str(r)]
        B, H, T, D = t.shape
        n = T // r
        if n == 0:
            return t[:, :, :0]
        head = t[:, :, : n * r]
        y = c(head.reshape(B * H, D, n * r))
        return y.reshape(B, H, n, D)



def recon_loss(ev_k, ev_v, s_k, s_v, probes=64, sample=256):
    """What attention over the evicted keys would have produced, from the summaries.

    A summary is useless if reading it does not recover what reading the evicted
    region would have given. So this asks that directly: take positions from the
    evicted region, let each attend over the evicted region, and compare that output
    with what the same position gets by attending over the summaries instead. The
    target is what the model would have seen; the prediction is what it can see now.

    Both sides are computed from what was evicted, so no query from the live text
    enters and a summary cannot be tuned to a question it has not been asked yet.

    The evicted tensors are detached inside this function because Compressive
    Transformer found that letting the compression loss gradient into the main
    network prevents learning. The caller must additionally pass summaries computed
    from a detached copy, since a summary is normally differentiable back through
    its own input; the two halves are gated separately, and the second is the one
    that leaks silently.

    Sampled rather than exhaustive: the evicted region is the document minus a
    window, and a dense attention over it would cost more than the run it is meant
    to improve. Sampling makes this a noisy estimate of the same quantity, which is
    what a stochastic training step wants anyway.
    """
    if ev_k.shape[2] == 0 or s_k.shape[2] == 0:
        return ev_k.sum() * 0.0
    ev_k, ev_v = ev_k.detach(), ev_v.detach()
    L = ev_k.shape[2]
    if L > int(sample):
        idx = torch.randperm(L, device=ev_k.device)[: int(sample)]
        ev_k, ev_v = ev_k[:, :, idx], ev_v[:, :, idx]
    q = ev_k
    if q.shape[2] > int(probes):
        pidx = torch.randperm(q.shape[2], device=q.device)[: int(probes)]
        q = q[:, :, pidx]
    scale = 1.0 / math.sqrt(ev_k.shape[-1])
    want = torch.softmax(q @ ev_k.transpose(-1, -2) * scale, -1) @ ev_v
    got = torch.softmax(q @ s_k.transpose(-1, -2) * scale, -1) @ s_v
    return (want - got).pow(2).mean()



def recon_term(weight, parts):
    """The step's reconstruction term, or None when nothing asked for one.

    None and not zero, because that is the difference between a feature that is off
    and a feature that is on and doing nothing: a zero enters the backward as a
    zero-gradient leaf, and the run reports a null result for a mechanism that was
    never connected. The trainer decides the weight once, in set_geometry, and this
    refuses to invent one.
    """
    if not weight or not parts:
        return None
    return float(weight) * torch.stack(list(parts)).mean()



