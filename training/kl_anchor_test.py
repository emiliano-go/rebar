"""The anchor KL term's arithmetic, on tensors small enough to check by hand.

Why this is a separate suite: the term is a loss, and a loss with the wrong
direction or the wrong reduction trains silently. Every gate below is a
property the recipe depends on:

  * identical logits are zero distance, so a run whose anchor is its own
    starting arm starts at exactly zero and any later value is movement;
  * the direction is KL(arm || anchor), not the reverse - the two differ, and
    only one of them punishes the arm for mass the anchor does not have;
  * the mask selects positions, so the term scores what the cross-entropy
    scores and nothing else;
  * the weight scales it linearly (weight 0 means the term does not exist);
  * per-sample means are averaged, so one long example cannot outvote a
    short one - the same rule masked_loss follows.

It needs torch and no checkpoint.
"""
import os
import sys

try:
    import torch
except Exception:
    print("KL-ANCHOR-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_intent as T  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def main():
    torch.manual_seed(0)
    B, Tseq, V = 2, 6, 5
    logits = torch.randn(B, Tseq, V)
    mask = torch.ones(B, Tseq - 1)
    same = T.anchor_kl(logits, logits.clone(), mask, 1.0)
    gate("identical logits are zero distance", abs(same) < 1e-6, same)

    other = torch.randn(B, Tseq, V)
    fwd = T.anchor_kl(logits, other, mask, 1.0)
    rev = T.anchor_kl(other, logits, mask, 1.0)
    gate("a different arm is a positive distance", fwd > 0, fwd)
    gate("the direction is arm||anchor, not the reverse", abs(fwd - rev) > 1e-6,
         (fwd, rev))

    half = mask.clone()
    half[:, 2:] = 0
    part = T.anchor_kl(logits, other, half, 1.0)
    # kl_div(input=q, target=p) is KL(p||q): the arm is p, the anchor is q.
    # Divided by the scored positions as well as the rows, because the term
    # averages each sample's own mean rather than the flattened mean.
    manual = torch.nn.functional.kl_div(
        torch.log_softmax(other[:, :2].float(), -1),
        torch.log_softmax(logits[:, :2].float(), -1),
        log_target=True, reduction="sum") / (B * 2)
    gate("the mask selects which positions are scored",
         abs(part - float(manual)) < 1e-4, (part, float(manual)))

    gate("the weight scales the term linearly",
         abs(T.anchor_kl(logits, other, mask, 0.5) - 0.5 * fwd) < 1e-5)
    gate("weight 0 contributes exactly nothing",
         T.anchor_kl(logits, other, mask, 0.0) == 0.0)

    # Per-sample mean, not the mean over all scored positions: one row scored
    # on six positions and one on one position would otherwise weight 6:1.
    skew_mask = torch.zeros(B, Tseq - 1)
    skew_mask[0] = 1.0
    skew_mask[1, 0] = 1.0
    got = T.anchor_kl(logits, other, skew_mask, 1.0)
    kl = (torch.log_softmax(logits[:, :-1].float(), -1).exp()
          * (torch.log_softmax(logits[:, :-1].float(), -1)
             - torch.log_softmax(other[:, :-1].float(), -1))).sum(-1)
    manual = 0.5 * (kl[0].mean() + kl[1, 0])
    gate("samples are averaged, each counted once", abs(got - float(manual)) < 1e-5,
         (got, float(manual)))

    print("KL-ANCHOR-OK" if not FAILS else "KL-ANCHOR-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
