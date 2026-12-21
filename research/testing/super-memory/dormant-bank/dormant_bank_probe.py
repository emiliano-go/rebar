"""Independent verification of super-memory finding 16 (dormant capacity bank).

Question: on the shipped 3.08M Rebar intent arm, is the 790.5k shared expert
pool a zero-training memory organ?  Finding 16 says no, from a five-prompt
routing-entropy probe.  This script re-tests the claim with larger prompt sets
and three measurements the finding did not report:

  1. routing entropy and expert usage, ordinary vs memory-style vs a
     numeric-prose control (so a change caused by digits is not read as a
     change caused by memory),
  2. expert-off KL / CE delta per layer and expert (the finding's own
     "what would change the verdict" threshold is expert-off KL > 0.1),
  3. redundancy of the pool (weight and functional similarity, effective
     rank, usage participation ratio),
  4. a zero-training addressing probe: can a fact's routing signature be
     retrieved by its query, and does the residual stream do better?

CPU only.  No training, no weight edits: every measurement is a forward pass
or an ablation of an existing expert.
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "model"))

from loader import load_arm  # noqa: E402

# --------------------------------------------------------------------------
# Prompt sets.  20 per condition, byte-length matched by construction: the
# memory and numeric-control sets are short fact/number clauses, the ordinary
# set is short prose of the same length.
# --------------------------------------------------------------------------
ORDINARY = [
    "The build finished cleanly and the tests passed on the first run.",
    "Please summarize the attached report in three short bullet points.",
    "Our deploy script restarts the server whenever the config file changes.",
    "She walked into the room, looked around, and asked who had called.",
    "The function returns a list of tuples sorted by the second field.",
    "Rain is expected tomorrow, so bring a jacket and an umbrella.",
    "Click the settings icon, then choose notifications from the menu.",
    "The committee will review the proposal at its next meeting.",
    "He fixed the bug by clearing the cache before the second request.",
    "Use a wide aperture for portraits and a narrow one for landscapes.",
    "The train to the airport leaves every fifteen minutes after six.",
    "We measured the latency twice and the second number was lower.",
    "Add two cups of flour, then stir until the dough stops sticking.",
    "The library keeps old newspapers on microfilm in the basement.",
    "If the checksum does not match, discard the download and try again.",
    "Her talk covered the history of the project and the lessons learned.",
    "The parser rejects trailing commas inside the argument list.",
    "Store the keys in the environment, never in the repository.",
    "The garden needs water only when the top inch of soil is dry.",
    "A short delay is fine, but a dropped message is not.",
]

MEMORY = [
    "Mira has 3 apples. Tom has 5 apples. How many apples do they have together?",
    "The office is in Lisbon. The office moved to Porto. Where is the office now?",
    "Ana scored 12 points. Bo scored 9 points. What is the total score?",
    "The meeting was on Monday. The meeting was moved to Thursday. When is it?",
    "Ken has 4 red cars. Ken has 6 blue cars. How many cars does Ken have?",
    "The password was alpha. The password is now beta. What is the password?",
    "Lee read 7 pages. Sam read 8 pages. How many pages in all?",
    "The server was in Berlin. The server is now in Dublin. Where is it?",
    "Nia saved 15 coins. Nia spent 5 coins. How many coins are left?",
    "The old plan was weekly. The new plan is daily. How often does it run?",
    "Ravi has 2 sisters and 3 brothers. How many siblings does Ravi have?",
    "The price was 40 euros. The price fell to 25 euros. What is the price?",
    "Jill planted 9 seeds. 4 seeds sprouted. How many did not sprout?",
    "The venue was the hall. The venue changed to the park. Where is it?",
    "Omar answered 11 questions. Lea answered 13 questions. How many in total?",
    "The version was 2.1. The version is now 2.4. Which version is current?",
    "A box holds 6 jars. There are 3 boxes. How many jars are there?",
    "The file was named draft. It was renamed final. What is it called?",
    "Tess ran 5 km. Uri ran 4 km. How far did they run altogether?",
    "The owner was Pat. The owner is now Quinn. Who owns it now?",
]

# Numeric prose: same surface statistics (digits, short clauses, units) but no
# fact to track and no question about a remembered value.
NUMERIC = [
    "The recipe needs 3 cups of flour, 5 eggs and 12 minutes in the oven.",
    "The train has 4 cars and carries 250 people at 80 km per hour.",
    "We ran 7 trials; the median latency was 42 ms and the worst was 91 ms.",
    "The 2024 report lists 18 offices in 6 countries and 3 time zones.",
    "Add 2 tablespoons of oil, wait 5 minutes, then lower the heat to 180.",
    "The budget is 40 thousand euros, split over 8 months and 4 teams.",
    "She biked 15 km on Monday and 22 km on Wednesday, at about 18 km/h.",
    "The library holds 120 thousand books, 300 journals and 12 rooms.",
    "Version 2.4 ships 7 fixes, 2 new flags and no changes to the API.",
    "The room seats 60 people and the stage is 8 meters wide by 5 deep.",
    "Prices rose 3 percent in May, 4 percent in June and fell 1 percent in July.",
    "The kernel has 16 queues, each with 32 slots and a 4 ms timeout.",
    "He scored 9 points in the first half and 14 in the second.",
    "The map covers 500 hectares, with 7 trails and 3 entrances.",
    "The battery lasts 11 hours, charges in 90 minutes and weighs 320 g.",
    "There are 6 sensors, 2 controllers and 48 meters of cable in the rig.",
    "The contract runs 24 months, costs 18 thousand and renews once.",
    "At 9 am the queue was 14 deep; by noon it was down to 3.",
    "The model has 8 layers, 4 heads and 128 channels per layer.",
    "The shipment of 36 crates arrived in 3 trucks after 5 days.",
]

CONDITIONS = {"ordinary": ORDINARY, "memory": MEMORY, "numeric": NUMERIC}


# --------------------------------------------------------------------------
# Model plumbing
# --------------------------------------------------------------------------
def encode(text):
    return torch.tensor([b for b in text.encode()], dtype=torch.long)


def pad_batch(texts):
    rows = [encode(t) for t in texts]
    T = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), T, dtype=torch.long)
    mask = torch.zeros(len(rows), T, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = r
        mask[i, : len(r)] = True
    return ids, mask


def pool_forward(pool, x, layer, ablate_e=None, record=None):
    """SharedPool.forward, reproduced with an optional expert ablation.

    ablate_e=None is the shipped computation (verified against the original
    in check_pool_equivalence).  ablate_e=e drops expert e's contribution
    without renormalising the other weights, i.e. an off switch, not a
    redistribution.
    """
    B, T, d = x.shape
    xf = x.float()
    probs = torch.softmax(pool.routers[layer](xf), dim=-1)
    topv, topi = probs.topk(pool.k, dim=-1)
    topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
    out = torch.zeros_like(x)
    for e in range(pool.e):
        w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
        hh = x @ pool.w1[e]
        half = hh.shape[-1] // 2
        act = F.silu(hh[..., :half]) * hh[..., half:]
        contrib = act @ pool.w2[e]
        if record is not None:
            # the pool runs once per tile, so each expert's record is a list
            # of per-tile chunks, concatenated by the caller
            record.setdefault(e, []).append(
                {"w_e": w_e.detach(), "act": act.detach(),
                 "out": contrib.detach()})
        if e == ablate_e:
            continue
        out = out + w_e * contrib
    return out


class PoolPatch:
    """Swap the pool's forward for the probe version, with a global ablation
    switch and per-layer record buffers.  Restores the original on exit."""

    def __init__(self, model):
        self.model = model
        self.orig = model.pool.forward
        self.ablate = (None, None)     # (layer, expert)
        self.record = None            # layer -> {expert: {...}}

    def __enter__(self):
        def fwd(x, layer):
            rec = self.record.get(layer) if self.record is not None else None
            ab = self.ablate[1] if self.ablate[0] == layer else None
            return pool_forward(self.model.pool, x, layer, ablate_e=ab,
                                record=rec)
        self.model.pool.forward = fwd
        return self

    def __exit__(self, *exc):
        self.model.pool.forward = self.orig


def logits_of(model, ids, mask=None):
    with torch.no_grad():
        out = model(ids, valid=mask) if mask is not None else model(ids)
    return out[0]


def masked_ce(logits, ids, mask):
    """Per-position CE over the valid next-byte targets, and the mask of those
    positions (B, T-1)."""
    tgt = ids[:, 1:]
    valid = mask[:, 1:]
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                        tgt.reshape(-1), reduction="none").view(tgt.shape)
    return ce, valid


def masked_kl(logits_a, logits_b, mask):
    """Mean KL(a || b) over valid next-byte positions."""
    la = F.log_softmax(logits_a[:, :-1].float(), dim=-1)
    lb = F.log_softmax(logits_b[:, :-1].float(), dim=-1)
    kl = (la.exp() * (la - lb)).sum(-1)
    valid = mask[:, 1:]
    return float((kl * valid).sum() / valid.sum())


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sem(xs):
    xs = list(xs)
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def perm_p(a, b, n=4000, seed=0):
    """Two-sided permutation p-value for a difference of means."""
    import random
    observed = abs(mean(a) - mean(b))
    pool = list(a) + list(b)
    na = len(a)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(mean(pool[:na]) - mean(pool[na:])) >= observed:
            hits += 1
    return (hits + 1) / (n + 1)


# --------------------------------------------------------------------------
# 1. Routing entropy and expert usage
# --------------------------------------------------------------------------
def routing_stats(model, texts):
    """Per-prompt mean routing entropy (full 4-way softmax and top-2
    renormalised), expert usage, and the final-token entropy."""
    B = len(texts)
    ids, mask = pad_batch(texts)
    store = {l: [] for l in range(model.layers)}
    handles = [r.register_forward_hook(
        lambda mod, inp, out, l=l: store[l].append(out.detach()))
        for l, r in enumerate(model.pool.routers)]
    try:
        logits_of(model, ids, mask)
    finally:
        for h in handles:
            h.remove()

    last = mask.sum(1) - 1                       # final real token per row
    out = {}
    for l in range(model.layers):
        logit_l = torch.cat(store[l], dim=1)     # (B, T, 4), one entry per tile
        p = torch.softmax(logit_l.float(), dim=-1)
        H4 = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
        top2 = p.topk(2, dim=-1).values
        q = top2 / top2.sum(-1, keepdim=True)
        H2 = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
        topi = p.argmax(-1)
        m = mask.float()
        per_prompt_H4 = (H4 * m).sum(1) / m.sum(1)
        per_prompt_H2 = (H2 * m).sum(1) / m.sum(1)
        final_H4 = H4[torch.arange(B), last]
        final_H2 = H2[torch.arange(B), last]
        counts = [int(((topi == e) & mask).sum()) for e in range(model.pool.e)]
        mass = [float((p[..., e] * m).sum() / m.sum()) for e in range(model.pool.e)]
        out[l] = {
            "H4": [float(v) for v in per_prompt_H4],
            "H2": [float(v) for v in per_prompt_H2],
            "final_H4": [float(v) for v in final_H4],
            "final_H2": [float(v) for v in final_H2],
            "top1_counts": counts,
            "prob_mass": mass,
        }
    return out, ids, mask


# --------------------------------------------------------------------------
# 2. Expert-off KL and CE
# --------------------------------------------------------------------------
def ablation_stats(model, texts, full_logits, ids, mask):
    ce_full, valid = masked_ce(full_logits, ids, mask)
    ce_full_mean = float((ce_full * valid).sum() / valid.sum())
    rows = []
    with PoolPatch(model) as patch:
        for l in range(model.layers):
            for e in range(model.pool.e):
                patch.ablate = (l, e)
                abl = logits_of(model, ids, mask)
                kl = masked_kl(full_logits, abl, mask)
                ce, _ = masked_ce(abl, ids, mask)
                d_ce = float(((ce - ce_full) * valid).sum() / valid.sum())
                rows.append({"layer": l, "expert": e, "kl": kl,
                             "delta_ce": d_ce})
            patch.ablate = (None, None)
    return {"ce_full": ce_full_mean, "rows": rows}


# --------------------------------------------------------------------------
# 3. Redundancy of the pool
# --------------------------------------------------------------------------
def effective_rank(mat):
    """Participation ratio of squared singular values: (sum s^2)^2 / sum s^4,
    in [1, min(shape)]."""
    s = torch.linalg.svdvals(mat.float())
    s2 = s ** 2
    return float((s2.sum() ** 2) / (s2 ** 2).sum())


def redundancy_stats(model, texts):
    pool = model.pool
    # weight geometry (shared across layers)
    w = {}
    for name, tensor in (("w1", pool.w1), ("w2", pool.w2)):
        flat = tensor.reshape(pool.e, -1).float()
        flat = flat / flat.norm(dim=1, keepdim=True)
        w[name] = {
            "pairwise_cosine": [[float(flat[i] @ flat[j])
                                 for j in range(pool.e)]
                                for i in range(pool.e)],
            "effective_rank": [effective_rank(tensor[e]) for e in range(pool.e)],
        }
    router_sv = [torch.linalg.svdvals(r.weight.float()).tolist()
                 for r in pool.routers]

    # functional geometry: expert output vectors on real tokens
    ids, mask = pad_batch(texts)
    record = {l: {} for l in range(model.layers)}
    with PoolPatch(model) as patch:
        patch.record = record
        logits_of(model, ids, mask)
    func = {}
    for l in range(model.layers):
        outs = torch.stack([torch.cat([r["out"] for r in record[l][e]], dim=1)
                            for e in range(pool.e)], 0)
        outs = outs[:, mask]                      # (E, N, d)
        outs = outs / outs.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        cos = torch.einsum("ind,jnd->nij", outs, outs).mean(0)
        func[l] = [[float(cos[i, j]) for j in range(pool.e)]
                   for i in range(pool.e)]
    return {"weights": w, "router_singular_values": router_sv,
            "functional_cosine": func}


# --------------------------------------------------------------------------
# 4. Zero-training addressing probe
# --------------------------------------------------------------------------
NAMES = [f"zorb{i:02d}" for i in range(20)]
VALUES = [str((i * 7 + 3) % 10) for i in range(20)]
FACTS = [f"The {n} code is {v}." for n, v in zip(NAMES, VALUES)]
QUERIES = [f"What is the {n} code?" for n in NAMES]
QUERIES_CTX = [f"{f} {q}" for f, q in zip(FACTS, QUERIES)]


def _final_state(model, texts):
    """Router probability vector and pool-input hidden state at each layer,
    for the final real token of every prompt."""
    ids, mask = pad_batch(texts)
    last = mask.sum(1) - 1
    store = {l: [] for l in range(model.layers)}
    hidden = {l: [] for l in range(model.layers)}
    handles = [r.register_forward_hook(
        lambda mod, inp, out, l=l: store[l].append(out.detach()))
        for l, r in enumerate(model.pool.routers)]
    with PoolPatch(model) as patch:
        patch.record = None
        # capture the pool input by wrapping the patched forward
        fwd0 = model.pool.forward

        def fwd(x, layer):
            hidden[layer].append(x.detach())
            return fwd0(x, layer)
        model.pool.forward = fwd
        try:
            logits_of(model, ids, mask)
        finally:
            for h in handles:
                h.remove()
    probs = {l: torch.softmax(torch.cat(store[l], 1).float(), -1)[
        torch.arange(len(texts)), last] for l in range(model.layers)}
    hs = {l: torch.cat(hidden[l], 1)[torch.arange(len(texts)), last]
          for l in range(model.layers)}
    return probs, hs


def _nn_accuracy(keys_store, keys_query):
    """Top-1 identity accuracy under cosine nearest neighbour."""
    ks = F.normalize(keys_store.float(), dim=-1)
    kq = F.normalize(keys_query.float(), dim=-1)
    sim = kq @ ks.T
    pred = sim.argmax(-1)
    correct = int((pred == torch.arange(len(pred))).sum())
    ranks = (sim > sim[torch.arange(len(sim)), torch.arange(len(sim))][:, None]
             ).sum(-1) + 1
    return correct / len(pred), float(ranks.float().mean()), sim


def addressing_probe(model):
    store_p, store_h = _final_state(model, FACTS)
    query_p, query_h = _final_state(model, QUERIES)
    ctx_p, ctx_h = _final_state(model, QUERIES_CTX)
    out = {}
    for l in range(model.layers):
        acc_r, rank_r, _ = _nn_accuracy(store_p[l], query_p[l])
        acc_h, rank_h, _ = _nn_accuracy(store_h[l], query_h[l])
        acc_cr, rank_cr, _ = _nn_accuracy(store_p[l], ctx_p[l])
        acc_ch, rank_ch, _ = _nn_accuracy(store_h[l], ctx_h[l])
        # how much does putting the fact in context move the final-token
        # distribution the router sees?  Jensen-Shannon, per layer.
        p = query_p[l].clamp_min(1e-12)
        q = ctx_p[l].clamp_min(1e-12)
        m = 0.5 * (p + q)
        js = float((0.5 * (p * (p / m).log()).sum(-1)
                    + 0.5 * (q * (q / m).log()).sum(-1)).mean())
        out[l] = {
            "routing_acc_query": acc_r, "routing_rank_query": rank_r,
            "hidden_acc_query": acc_h, "hidden_rank_query": rank_h,
            "routing_acc_ctx": acc_cr, "routing_rank_ctx": rank_cr,
            "hidden_acc_ctx": acc_ch, "hidden_rank_ctx": rank_ch,
            "routing_js_fact_in_context": js,
        }
    return out


# --------------------------------------------------------------------------
# Sanity: the probe's pool reimplementation equals the shipped one
# --------------------------------------------------------------------------
def check_pool_equivalence(model, texts):
    ids, _ = pad_batch(texts)
    a = logits_of(model, ids)
    with PoolPatch(model):
        b = logits_of(model, ids)
    return float((a - b).abs().max())


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("REBAR_INTENT_CKPT", ""))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()
    if not args.ckpt:
        sys.exit("pass --ckpt or set REBAR_INTENT_CKPT")
    torch.set_num_threads(int(os.environ.get("REBAR_THREADS", "8")))
    model, ck = load_arm(args.ckpt)
    assert model.pool is not None

    prior = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                prior = json.load(f)
        except Exception:
            prior = {}
    res = {
        "checkpoint": args.ckpt,
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_pool": sum(p.numel() for p in model.pool.parameters()),
        "gates": {n: float(model.gates.value(n)) for n in model.gates.names},
        "prompt_lengths": {k: [len(t.encode()) for t in v]
                           for k, v in CONDITIONS.items()},
        "pool_equivalence_max_abs_logit_diff": check_pool_equivalence(
            model, ORDINARY[:4]),
    }

    routing = {}
    for cond, val in (prior.get("routing") or {}).items():
        # JSON round-trips int layer keys as strings; the summary indexes by int
        val["routing"] = {int(k): v for k, v in val["routing"].items()}
        routing[cond] = val
    for cond, texts in CONDITIONS.items():
        if cond in routing:
            print(f"[{cond}] already in {args.out}, skipped", flush=True)
            continue
        stats, ids, mask = routing_stats(model, texts)
        full = logits_of(model, ids, mask)
        abl = ablation_stats(model, texts, full, ids, mask)
        routing[cond] = {"routing": stats, "ablation": abl,
                         "n_tokens": int(mask.sum())}
        res["routing"] = routing
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{cond}] tokens={int(mask.sum())} "
              f"ce={abl['ce_full']:.4f} done", flush=True)
    res["routing"] = routing
    if "redundancy" not in res:
        res["redundancy"] = redundancy_stats(model, ORDINARY)
    if "addressing" not in res:
        res["addressing"] = addressing_probe(model)

    # summary contrasts, per layer
    summary = {}
    for l in range(model.layers):
        row = {}
        for metric in ("H4", "H2", "final_H4", "final_H2"):
            a = routing["ordinary"]["routing"][l][metric]
            b = routing["memory"]["routing"][l][metric]
            c = routing["numeric"]["routing"][l][metric]
            row[metric] = {
                "ordinary": mean(a), "memory": mean(b), "numeric": mean(c),
                "delta_mem_ord": mean(b) - mean(a),
                "p_mem_ord": perm_p(a, b),
                "delta_mem_num": mean(b) - mean(c),
                "p_mem_num": perm_p(b, c),
            }
        for metric in ("kl", "delta_ce"):
            for cond in CONDITIONS:
                vals = [r[metric] for r in routing[cond]["ablation"]["rows"]
                        if r["layer"] == l]
                row[f"off_{metric}_{cond}"] = {
                    "max": max(vals), "mean": mean(vals),
                    "per_expert": vals}
        summary[l] = row
    res["summary"] = summary

    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
