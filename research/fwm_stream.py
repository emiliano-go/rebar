"""Streaming recall training for the fast-weight memory.

Four fixes, each addressing a measured failure:

1. STATE IS NEVER RESET MID-STREAM. The earlier trainer reset `st` every batch, so the
   memory never saw a write at t read at t + 3000 and no gradient could reward one.
2. LONG WINDOWS (--seq 4096). A 512-byte window cannot contain a long-range dependency.
3. RANK 128 (512 associations across 4 heads). Rank bounds how many independent
   associations a fixed state can hold; 16 per head is 64 in total.
4. A MIXED RECALL OBJECTIVE. Half the steps are recall episodes built by `recall_ep.build`
   (verified by `verify_s131.py`): the fact is planted early, the question sits at the end
   and its answer follows it. Zoology (2312.04927) attributes 82 percent of the
   attention-vs-state gap to associative recall, and it has to be trained.
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q          # noqa: E402
import fwm                    # noqa: E402
import recall_ep              # noqa: E402
from rebarloop_fast import load_model   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--window", type=int, default=64)
ap.add_argument("--rank", type=int, default=128)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--chunk", type=int, default=64)
ap.add_argument("--seq", type=int, default=4096)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--recall_frac", type=float, default=0.5)
ap.add_argument("--haystack_frac", type=float, default=0.0,
                help="fraction of steps using many facts and one question, the "
                     "distractor regime from 2609.16183")
ap.add_argument("--haystack_facts", type=int, default=8)
ap.add_argument("--ctx_reweight", type=float, default=0.0,
                help="upweight LM loss on positions whose preceding 4-gram already "
                     "occurred, i.e. the tokens that can only be predicted by "
                     "copying from context (2611.32969)")
ap.add_argument("--repeat_frac", type=float, default=0.0,
                help="in-context sentence repetition (2611.32969): a span appears "
                     "early and must be reproduced at the end")
ap.add_argument("--reset_every", type=int, default=40)
ap.add_argument("--kind", default="linear",
                choices=["linear", "multiscale", "table"])
ap.add_argument("--cap", type=int, default=2048)
ap.add_argument("--distant_bias", type=float, default=0.0,
                help="subtract a recency bonus from table scores so a far match "
                     "wins ties against a near one")
ap.add_argument("--mem_init", default=None,
                help="warm-start the memory from an existing checkpoint. Training "
                     "only the copy head on a FRESH memory is meaningless: the read "
                     "carries nothing, so the head has nothing to map")
ap.add_argument("--token_value", type=int, default=0,
                help="store the embedding of the next N tokens instead of a hidden "
                     "state; exact and context-invariant, unlike a hidden state")
ap.add_argument("--only_copy_head", type=int, default=0,
                help="train ONLY the copy head, at a high lr. A linear probe on "
                     "the read reaches 1.000, so a linear head trained the same way "
                     "should reach similar accuracy; if it does, the trunk was the "
                     "only thing standing between the read and an exact answer")
ap.add_argument("--copy_head", type=int, default=0,
                help="project the read straight to vocabulary logits. A probe on "
                     "the read reaches 1.000 while emitted exact is 0.000, so the "
                     "trunk cannot decode the answer even though it is there")
ap.add_argument("--byte_key_width", type=int, default=0,
                help="key the memory on the last N raw bytes instead of a hidden "
                     "state, so the same cue matches itself across occurrences")
ap.add_argument("--code_digits", type=int, default=6,
                help="length of the random answer code; prove the mechanism on a "
                     "short code before extending it")
ap.add_argument("--lookahead", type=int, default=1,
                help="value lookahead: v(t) = f(x[t..t+k-1]) so the cue binds to "
                     "what FOLLOWS it. Without this the memory binds the cue to its "
                     "own hidden state and recall can only ever be a prior")
ap.add_argument("--mem_blocks", default="all",
                help="which blocks receive the read: \"all\", \"last\", \"last1\" "
                     "or a comma list like 0,4,7. Injecting at every block lets later "
                     "layers overwrite a binding the memory just supplied")
ap.add_argument("--gate", type=int, default=0,
                help="query-dependent gate on the read (Titan-Llama 2610.19210): per-token sigmoid, init 0.5 so the organ starts half-open")
ap.add_argument("--read_norm", type=int, default=0,
                help="LayerNorm the read before the readout, so `scale` becomes a "
                     "real gain control instead of a magnitude multiplier")
ap.add_argument("--out_init", default="zero", choices=["zero", "randn", "identity"],
                help="readout initialisation. 'zero' means the organ starts silent AND "
                     "scale receives no gradient (scale multiplies out(read)); "
                     "'randn'/'identity' make the read audible from step 1")
ap.add_argument("--scale_init", type=float, default=0.1,
                help="initial read scale. The learned value stayed at 0.079, so at "
                     "W=8 the read was a nudge rather than a signal; a larger init "
                     "tests whether the read simply needs to dominate")
ap.add_argument("--whiten", type=int, default=0,
                help="ZCA the keys before the delta write; measured mean |cos| "
                     "0.965 -> 0.094 on real text")
ap.add_argument("--unfreeze_n", type=int, default=0,
                help="train the last N blocks (plus the final norm). Titan-Llama "
                     "replaces and TRAINS the layers that consume memory; one block "
                     "left the recall loss stuck near 2.2")
ap.add_argument("--unfreeze_last", type=int, default=0,
                help="also train the last block: a frozen trunk may be unable to USE "
                     "the read even when the memory carries the fact")
ap.add_argument("--out", default="/data/ornith-byte/runs/mem_stream.pt")
a = ap.parse_args()

dev = torch.device("cuda")
torch.manual_seed(0)
model = load_model(a.ckpt)
for blk in model.blocks:
    blk.window = a.window
model.to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
_nun = max(int(a.unfreeze_n), 1 if a.unfreeze_last else 0)
if _nun:
    for blk in model.blocks[-_nun:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for p in model.norm.parameters():
        p.requires_grad_(True)
    print(json.dumps({"stage": "unfrozen", "blocks": _nun}), flush=True)

corpus = Q.corpus(1 << 20)
HALF = len(corpus) // 2
mem = fwm.build(model, rank=a.rank, heads=a.heads, chunk=a.chunk, delta=True,
                whiten=bool(a.whiten),
                read_norm=bool(a.read_norm), gate=bool(a.gate),
                lookahead=a.lookahead, byte_key_width=a.byte_key_width,
                copy_head=bool(a.copy_head), token_value=a.token_value,
                cap=a.cap, kind=a.kind, distant_bias=a.distant_bias)
for m in mem:
    m.activate()
    with torch.no_grad():
        m.scale.fill_(a.scale_init)
        if a.out_init == "randn":
            m.out.weight.normal_(0.0, 0.02)
        elif a.out_init == "identity":
            m.out.weight.copy_(torch.eye(m.out.weight.shape[0],
                                         m.out.weight.shape[1]))

# Placement must come AFTER activation, or the activate loop undoes the selection.
_keep = a.mem_blocks.strip()
if _keep not in ("all", ""):
    nblk = len(mem)
    if _keep == "last":
        sel = {nblk - 1}
    elif _keep == "last2":
        sel = {nblk - 2, nblk - 1}
    elif _keep == "first":
        sel = {0}
    else:
        sel = {int(x) for x in _keep.split(",")}
    for i, m in enumerate(mem):
        if i not in sel:
            m.deactivate()
    print(json.dumps({"stage": "blocks", "active": sorted(sel)}), flush=True)

if a.mem_init:
    _init = torch.load(a.mem_init, map_location="cpu", weights_only=False)
    for m_, sd in zip(mem, _init["mem"]):
        m_.load_state_dict(sd, strict=False)
    print(json.dumps({"stage": "mem_warmstart", "from": a.mem_init}), flush=True)

trainable = [p for m in mem for p in m.parameters() if p.requires_grad]
if a.only_copy_head:
    trainable = [p for m in mem if getattr(m, "copy_head", None) is not None
                 for p in m.copy_head.parameters()]
    for m_ in mem:
        if getattr(m_, "copy_head", None) is not None:
            with torch.no_grad():
                m_.copy_head.weight.normal_(0.0, 0.02)
                m_.copy_head.bias.zero_()
    a.lr = max(a.lr, 1e-2)
    print(json.dumps({"stage": "only_copy_head", "params":
                      sum(p.numel() for p in trainable), "lr": a.lr}), flush=True)
if _nun:
    trainable += [p for p in model.parameters() if p.requires_grad]
trainable = list({id(p): p for p in trainable}.values())
opt = torch.optim.Adam(trainable, lr=a.lr)


def context_weight(ids, n=4, boost=4.0):
    """Weight 1.0 normally, 1+boost where the preceding n-gram already occurred.

    A token whose context has appeared before can only be got right by copying, so these
    are the positions a memory organ is supposed to earn its keep on. Vectorised: fold each
    n-gram to an integer, then compare against all earlier ones with one triangular mask.
    The first version looped over positions in Python and would have taken minutes per batch.
    """
    B, T = ids.shape
    M = T - n
    if M <= 0:
        return torch.ones(B, T - 1, device=ids.device, dtype=torch.float32)
    acc = torch.zeros(B, M, dtype=torch.long, device=ids.device)
    for j in range(n):
        acc = acc * 251 + ids[:, j:j + M]
    seen = acc[:, :, None] == acc[:, None, :]                  # (B,M,M) true where equal
    earlier = torch.tril(seen, diagonal=-1).any(dim=-1)        # (B,M) appeared before
    w = torch.ones(B, T - 1, device=ids.device, dtype=torch.float32)
    # n-gram s predicts token s+n, i.e. weight index s+n-1
    w[:, n - 1:n - 1 + M] = 1.0 + boost * earlier.to(torch.float32)
    return w


def copy_loss(lg, ids, first, n):
    """Cross-entropy on a span the model must reproduce.

    Logits at position i predict byte i+1, so the n target bytes at `first` are predicted by
    logits [first-1, first-1+n). One implementation for recall, sentence repetition and the
    distractor haystack: the same off-by-one was written three times independently before this.
    """
    tail = lg[:, first - 1: first - 1 + n]
    tgt = ids[:, first: first + n]
    return torch.nn.functional.cross_entropy(
        tail.reshape(-1, tail.shape[-1]).float(), tgt.reshape(-1))


def lm_batch():
    p0 = int(torch.randint(0, HALF - a.seq - 2, (1,)))
    seg = corpus[p0:p0 + a.seq]
    return torch.tensor([[b if b < 260 else 32 for b in seg]],
                        dtype=torch.long, device=dev)


def recall_batch():
    """Built by recall_ep.build, which verify_s131.py pins."""
    i = int(torch.randint(0, 900, (1,)))
    p0 = int(torch.randint(0, HALF - a.seq - 2, (1,)))
    # A RANDOM code, independent of the cue index: with the deterministic code_for(i) a
    # model can predict the code arithmetically and a bench cannot tell that from retrieval.
    _nd = int(a.code_digits)
    code = b"%0*d" % (_nd, int(torch.randint(0, 10 ** _nd, (1,))))
    body, first = recall_ep.build(corpus[p0:], i, a.seq, code=code)
    assert first == a.seq - len(code), "builder and trainer disagree about the target index"
    ids = torch.tensor([[b if b < 260 else 32 for b in body]],
                       dtype=torch.long, device=dev)
    tgt = torch.tensor([[b if b < 260 else 32 for b in code]],
                       dtype=torch.long, device=dev)
    return ids, tgt, first


st = {}
t0 = time.perf_counter()
for step in range(1, a.steps + 1):
    if step % a.reset_every == 0:
        st = {}
    u = torch.rand(1).item()
    if a.haystack_frac > 0 and a.recall_frac <= u < a.recall_frac + a.haystack_frac:
        p0 = int(torch.randint(0, HALF - a.seq - 2, (1,)))
        hcodes = [b"%06d" % int(torch.randint(0, 1000000, (1,)))
                  for _ in range(a.haystack_facts)]
        body, first = recall_ep.build_haystack(corpus[p0:], a.haystack_facts, a.seq,
                                               codes=hcodes)
        ids = torch.tensor([[b if b < 260 else 32 for b in body]],
                           dtype=torch.long, device=dev)
        # Derive the target from the episode, not from haystack_facts: build_haystack
        # drops facts when the window is too small, so the last code is not necessarily
        # code_for(haystack_facts - 1) and a guessed target would supervise the wrong bytes.
        lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        loss = copy_loss(lg, ids, first, 6)
    elif a.repeat_frac > 0 and a.recall_frac <= u < a.recall_frac + a.repeat_frac:
        p0 = int(torch.randint(0, HALF - a.seq - 2, (1,)))
        span_len = int(torch.randint(40, 160, (1,)))
        s0 = int(torch.randint(0, HALF - span_len - 2, (1,)))
        span = corpus[s0:s0 + span_len]
        body, first = recall_ep.build_repeat(corpus[p0:], span, a.seq)
        ids = torch.tensor([[b if b < 260 else 32 for b in body]],
                           dtype=torch.long, device=dev)
        lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        loss = copy_loss(lg, ids, first, len(span))
    elif u < a.recall_frac:
        ids, tgt_codes, first = recall_batch()
        lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        loss = copy_loss(lg, ids, first, tgt_codes.shape[1])
    else:
        ids = lm_batch()
        # feed the FULL window (4096): cropping to 4095 breaks tile alignment and the
        # carried state refuses the next step. Shift only the targets.
        lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        if a.ctx_reweight > 0:
            w = context_weight(ids, boost=a.ctx_reweight)
            sl = lg[:, :-1].reshape(-1, lg.shape[-1]).float()
            tg = ids[:, 1:].reshape(-1)
            nll = torch.nn.functional.cross_entropy(sl, tg, reduction="none")
            loss = (nll * w.reshape(-1)).sum() / w.sum().clamp(min=1.0)
        else:
            loss = torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]).float(), ids[:, 1:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    if step % 100 == 0:
        print(json.dumps({"step": step, "loss": round(float(loss), 4),
                          "s": round(time.perf_counter() - t0, 1)}), flush=True)

torch.save({"mem": [m.state_dict() for m in mem], "window": a.window,
            "rank": a.rank, "chunk": a.chunk, "delta": 1, "heads": a.heads,
            "whiten": bool(a.whiten), "kind": a.kind, "cap": a.cap, "read_norm": bool(a.read_norm), "gate": bool(a.gate), "mem_blocks": a.mem_blocks, "lookahead": a.lookahead, "byte_key_width": a.byte_key_width, "copy_head": bool(a.copy_head), "token_value": a.token_value,
            "trunk": {k: v for k, v in model.state_dict().items()
                      if k.startswith("blocks.%d." % (len(model.blocks) - 1))
                      or k.startswith("norm.")} if a.unfreeze_last else {}},
           a.out)
print(json.dumps({"stage": "saved", "out": a.out, "unfrozen": bool(a.unfreeze_last)}),
      flush=True)
