"""Expert-activation addressing probe for finding 16.

A zero-training memory read from the pool would have to work like a Hebbian
write: store a fact by outer-producting the expert's input activation a_f with
the value you want back, then at query time read it through a_q . a_f.  The
retrieval quality of that scheme is exactly the alignment between the fact and
query activation vectors, so this measures it:

  - 20-way nearest-neighbour accuracy matching each query to its fact from
    expert activations alone, per layer and expert;
  - how often the router even selects that expert at the query's final token;
  - the matched vs mismatched cosine margin.

Also reports the same match on the pool input (the residual stream) as a
positive control: if the residual retrieves and the expert activations do not,
the pool is where the address is lost.

CPU only, no training, no weight edits.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "model"))

import dormant_bank_probe as P  # noqa: E402
from loader import load_arm  # noqa: E402


def name_positions(texts, names):
    """Index of the last byte of each name inside its prompt (the content
    token both the fact and the query share)."""
    return [text.rindex(n) + len(n) - 1
            for text, n in zip(texts, names)]


def final_states(model, texts, positions):
    """Expert input activations, pool-input hidden states and router
    probabilities at a chosen token position of each prompt."""
    ids, mask = P.pad_batch(texts)
    last = torch.tensor(positions)
    rows = torch.arange(len(texts))
    record = {l: {} for l in range(model.layers)}
    hidden = {l: [] for l in range(model.layers)}
    router = {l: [] for l in range(model.layers)}
    handles = [r.register_forward_hook(
        lambda mod, inp, out, l=l: router[l].append(out.detach()))
        for l, r in enumerate(model.pool.routers)]
    with P.PoolPatch(model) as patch:
        patch.record = record
        fwd0 = model.pool.forward

        def fwd(x, layer):
            hidden[layer].append(x.detach())
            return fwd0(x, layer)
        model.pool.forward = fwd
        try:
            P.logits_of(model, ids, mask)
        finally:
            for h in handles:
                h.remove()
    acts = {l: torch.stack(
        [torch.cat([r["act"] for r in record[l][e]], dim=1)[rows, last]
         for e in range(model.pool.e)])
        for l in range(model.layers)}              # (E, B, hidden)
    hs = {l: torch.cat(hidden[l], 1)[rows, last] for l in range(model.layers)}
    probs = {l: torch.softmax(torch.cat(router[l], 1).float(), -1)[rows, last]
             for l in range(model.layers)}
    return acts, hs, probs


def main():
    ckpt = os.environ.get("REBAR_INTENT_CKPT", "")
    if not ckpt:
        sys.exit("set REBAR_INTENT_CKPT")
    torch.set_num_threads(int(os.environ.get("REBAR_THREADS", "8")))
    model, _ = load_arm(ckpt)

    fact_acts, fact_h, fact_p = final_states(
        model, P.FACTS, name_positions(P.FACTS, P.NAMES))
    query_acts, query_h, query_p = final_states(
        model, P.QUERIES, name_positions(P.QUERIES, P.NAMES))
    ctx_acts, ctx_h, ctx_p = final_states(
        model, P.QUERIES_CTX, name_positions(P.QUERIES_CTX, P.NAMES))

    out = {"n_facts": len(P.FACTS), "chance": 1 / len(P.FACTS), "layers": {}}
    for l in range(model.layers):
        row = {"experts": {}}
        for e in range(model.pool.e):
            acc, rank, sim = P._nn_accuracy(fact_acts[l][e], query_acts[l][e])
            acc_ctx, rank_ctx, _ = P._nn_accuracy(fact_acts[l][e], ctx_acts[l][e])
            selected = ((query_p[l].topk(2, dim=-1).indices == e).any(-1)
                        ).float().mean().item()
            eye = torch.arange(len(sim))
            matched = sim[eye, eye]
            mismatched = sim.sum(-1).sub(matched) / (len(sim) - 1)
            row["experts"][e] = {
                "nn_acc_query": acc, "nn_rank_query": rank,
                "nn_acc_ctx": acc_ctx, "nn_rank_ctx": rank_ctx,
                "router_selects_e": selected,
                "cos_matched": float(matched.mean()),
                "cos_mismatched": float(mismatched.mean()),
            }
        acc_h, rank_h, _ = P._nn_accuracy(fact_h[l], query_h[l])
        acc_hc, rank_hc, _ = P._nn_accuracy(fact_h[l], ctx_h[l])
        row["hidden_control"] = {"nn_acc_query": acc_h, "nn_rank_query": rank_h,
                                 "nn_acc_ctx": acc_hc, "nn_rank_ctx": rank_hc}
        acc_p, rank_p, _ = P._nn_accuracy(fact_p[l], query_p[l])
        row["router_control"] = {"nn_acc_query": acc_p, "nn_rank_query": rank_p}
        out["layers"][l] = row

    path = os.path.join(HERE, "expert-address.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
