"""Shared pieces for the BlockRefine test: data, masks, head, refine loop.

Candidate 16 of pass 3: train only a refinement head on the frozen 3.08M arm,
so measured BlockDiffuse forward amortization (one B=16 call = 1.64x a
1-byte call; 2.4x bytes/s at B=16, R=2) can be turned into AR-level
committed-byte accuracy.

Everything here is CPU, one torch thread, no model servers. The arm is
frozen (eval mode, no grad); only `RefineHead` trains.
"""
import copy
import glob
import os
import random
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(HERE))))
for _p in (WORKTREE,
           os.path.join(WORKTREE, "model"), os.path.join(WORKTREE, "organ"),
           os.path.join(WORKTREE, "research", "testing", "super-transformers",
                        "blockdiffuse")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from loader import load_arm                                    # noqa: E402
from blockdiff import (BlockRefine, snapshot, restore, byte_ids,  # noqa: E402
                       median)

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
TEXT_DIR = os.path.join(WORKTREE, "research", "prototypes",
                        "super-transformers", "data", "text")
RESULTS = os.path.join(HERE, "results")
PREFIX = 128        # carried context before a block, as in the BlockDiffuse test
BLOCK = 16          # B
FILL = 0            # mask fill id (the shipped arm has no mask symbol)
VOCAB = 260        # the shipped arm: 256 byte ids plus 4 special slots


# ------------------------------------------------------------------ data ----
def text_files():
    return sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt")))


def split_files(val_n=4):
    files = text_files()
    return files[:-val_n], files[-val_n:]


def sample_windows(files, n, seed, prefix=PREFIX, block=BLOCK):
    """(n, prefix+block+1) byte windows: prefix, block inputs, one lookahead."""
    rng = random.Random(seed)
    raws = [open(f, "rb").read() for f in files]
    need = prefix + block + 1
    out = []
    for _ in range(n):
        raw = raws[rng.randrange(len(raws))]
        off = rng.randrange(0, max(1, len(raw) - need))
        out.append(torch.tensor(list(raw[off:off + need]), dtype=torch.long))
    return torch.stack(out)


def fixed_windows(files, n, prefix=PREFIX, cont=64):
    """Deterministic (n, prefix+cont+1) windows spread over the files."""
    raws = [open(f, "rb").read() for f in files]
    out = []
    for i in range(n):
        raw = raws[i % len(raws)]
        off = 512 + (i // len(raws)) * 4096
        if off + prefix + cont + 1 > len(raw):
            off = 0
        out.append(torch.tensor(
            list(raw[off:off + prefix + cont + 1]), dtype=torch.long))
    return torch.stack(out)


# ----------------------------------------------------------- block masks ----
def block_bidi_mask(orig, block_start, block_len, total_len):
    """`orig` visibility plus bidirectional attention inside one block.

    Only rows and columns of the block are added; every window/anchor bound
    the original mask enforces outside the block is kept. The block must lie
    inside one 64-byte band (the caller guarantees B<=64 at a band anchor).
    The full forward calls a block's mask once per sub-tile with that
    sub-tile's length only, so the wrapper tracks the absolute offset itself;
    each wrapper belongs to one block of one forward.
    """
    state = {"off": 0}

    def mask(T, K, dev):
        off = state["off"]
        state["off"] = (off + T) % total_len
        base = orig(T, K, dev)
        if base.dim() == 2:
            base = base[None, None]
        m = base.clone()
        lo = max(block_start, off)
        hi = min(block_start + block_len, off + T)
        if lo < hi:
            idx = torch.arange(T, device=dev)
            rows = (idx >= lo - off) & (idx < hi - off)
            add = rows[:, None] & rows[None, :]
            koff = K - T
            m[..., koff:koff + T] |= add[None, None]
        return m
    return mask


class _MaskedModel:
    """Temporarily install a block-bidi mask on every block of the arm."""

    def __init__(self, model, block_start, block_len, total_len):
        self.model, self.start, self.len = model, block_start, block_len
        self.model_total = total_len

    def __enter__(self):
        self.saved = [(blk, blk._attn_mask) for blk in self.model.blocks]
        for blk, orig in self.saved:
            blk._attn_mask = block_bidi_mask(orig, self.start, self.len,
                                             self.model_total)
        return self.model

    def __exit__(self, *exc):
        for blk, orig in self.saved:
            blk._attn_mask = orig
        return False


def model_logits(model, ids):
    out = model(ids)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def forward_block(model, ids, block_start, block_len, bidi):
    """Full forward over ids (n, prefix+block); returns the block rows' logits."""
    if bidi:
        with _MaskedModel(model, block_start, block_len, ids.shape[1]):
            lg = model_logits(model, ids)
    else:
        lg = model_logits(model, ids)
    return lg[:, block_start:block_start + block_len]


# -------------------------------------------------------------- the head ----
class RefineHead(torch.nn.Module):
    """Confidence + byte logits for one block-diffusion row.

    Input is the frozen arm's next-byte logits at that row (256) plus four
    scalars: the row's position in the block, the committed fraction of the
    block, whether the row's own input byte is committed, and the arm's max
    probability. The byte head is a residual correction of the arm's logits;
    the confidence head is trained against the AR target probability of the
    byte it picks.
    """

    NFEAT = 4

    def __init__(self, vocab=VOCAB, d=128, feat=NFEAT):
        super().__init__()
        self.f = torch.nn.Linear(vocab + feat, d)
        self.o = torch.nn.Linear(d, vocab)
        self.cf = torch.nn.Linear(vocab + feat, 64)
        self.co = torch.nn.Linear(64, 1)

    def forward(self, logits, feats):
        x = torch.cat([logits, feats], dim=-1)
        z = F.gelu(self.f(x))
        return logits + self.o(z), self.co(F.gelu(self.cf(x))).squeeze(-1)


def head_features(known_inputs, rows, logits, block_len):
    """(len(rows), 4) features for the rows we are about to read.

    known_inputs[j] says whether input j of the block is a committed byte
    (row 0 always is: it is the last prefix byte).  logits is (len(rows),
    vocab) for those rows.  The fourth feature is the arm's own max
    probability at the row, which the head can recalibrate.
    """
    frac = float(known_inputs[1:].float().mean()) if block_len > 1 else 0.0
    probs = F.softmax(logits.float(), dim=-1)
    maxp = probs.max(-1).values
    out = [[j / block_len, frac,
            1.0 if bool(known_inputs[j]) else 0.0, float(maxp[oi])]
           for oi, j in enumerate(rows)]
    return torch.tensor(out, dtype=torch.float32)


# --------------------------------------------------------- the refine loop --
def refine_head(s, head, B, R, first_input, fill=FILL, per_pass=None,
                grammar=None, repair=False):
    """Commit B bytes with R passes, head-scored, on a BlockRefine stepper.

    Row j reads guess[j] and predicts output j = guess[j+1]; a row is read only
    while guess[j+1] is still uncommitted, so the answer slot is never visible
    in the block (no circular commit). The last leftovers are committed from
    the final pass's logits and counted as fallback.
    """
    if B > s.band_end() - s.t:
        raise ValueError(f"block {B} crosses the band edge at {s.band_end()}")
    if per_pass is None:
        per_pass = max(1, -(-B // R))
    snap = snapshot(s)
    guess = torch.full((1, B + 1), fill, dtype=torch.long)
    guess[0, 0] = int(first_input)
    committed = torch.zeros(B, dtype=torch.bool)
    commit_pass = torch.full((B,), -1, dtype=torch.long)
    commit_conf = torch.zeros(B)
    commit_logits = torch.zeros(B, VOCAB)
    passes, fallback = 0, 0
    refined_by_row = {}
    while passes < R and not bool(committed.all()):
        restore(s, snap)
        with s.masked(bidi=True):
            logits = s.byte(guess[:, :B].clone())
        passes += 1
        rows = [j for j in range(B) if not committed[j]]
        known = torch.cat([torch.ones(1, dtype=torch.bool), committed[:B - 1]])
        feats = head_features(known, rows, logits[0, rows], B)
        refined, conf = head(logits[0, rows], feats)
        n = min(per_pass, len(rows))
        order = conf.argsort(descending=True)[:n]
        for oi in order.tolist():
            j = rows[oi]
            guess[0, j + 1] = refined[oi].argmax()
            committed[j] = True
            commit_pass[j] = passes - 1
            commit_conf[j] = float(torch.sigmoid(conf[oi]).detach())
            commit_logits[j] = refined[oi]
            refined_by_row[j] = refined[oi]
    if not bool(committed.all()):
        for j in range(B):
            if committed[j]:
                continue
            r = refined_by_row.get(j)
            guess[0, j + 1] = r.argmax() if r is not None else logits[0, j].argmax()
            commit_logits[j] = (r if r is not None else logits[0, j])
            committed[j] = True
            commit_pass[j] = passes - 1
            fallback += 1
    restore(s, snap)
    s.byte(guess[:, :B])
    return {"outputs": guess[0, 1:B + 1].clone(),
            "next_input": int(guess[0, B]),
            "bytes": guess[:, :B].clone(), "passes": passes,
            "forwards": passes + 1, "fallback": fallback,
            "commit_pass": commit_pass, "commit_conf": commit_conf,
            "commit_logits": commit_logits}


def refine_head_grammar(s, head, B, R, first_input, grammar, fill=FILL):
    """Commit B bytes with R passes, FSM-constrained from the frontier.

    `grammar` must already have consumed `first_input` (the last committed
    byte), i.e. its state is the state after the block's input row 0.  Rows
    are committed strictly left to right, so the byte prefix a row's
    prediction extends is always known and the FSM can mask it exactly.
    Rows past the first uncommitted row wait for a later pass (their prefix
    is not known yet).  With per_pass = ceil(B/R) every row is committed
    under the FSM unless the FSM dies first; leftovers are then committed
    unconstrained and counted as fallback.
    """
    if B > s.band_end() - s.t:
        raise ValueError(f"block {B} crosses the band edge at {s.band_end()}")
    per_pass = max(1, -(-B // R))
    g = copy.copy(grammar)
    g.state = set(grammar.state)
    snap = snapshot(s)
    guess = torch.full((1, B + 1), fill, dtype=torch.long)
    guess[0, 0] = int(first_input)
    committed = torch.zeros(B, dtype=torch.bool)
    commit_pass = torch.full((B,), -1, dtype=torch.long)
    commit_conf = torch.zeros(B)
    commit_logits = torch.zeros(B, VOCAB)
    commit_constrained = torch.zeros(B, dtype=torch.bool)
    passes, fallback, dead, terminated = 0, 0, False, False
    refined_by_row = {}
    while passes < R and not bool(committed.all()):
        restore(s, snap)
        with s.masked(bidi=True):
            logits = s.byte(guess[:, :B].clone())
        passes += 1
        rows = [j for j in range(B) if not committed[j]]
        known = torch.cat([torch.ones(1, dtype=torch.bool), committed[:B - 1]])
        feats = head_features(known, rows, logits[0, rows], B)
        refined, conf = head(logits[0, rows], feats)
        oi = {j: k for k, j in enumerate(rows)}
        frontier = 0
        while frontier < B and committed[frontier]:
            frontier += 1
        budget = per_pass
        while budget > 0 and frontier < B and not dead:
            k = oi[frontier]
            allowed, _term = g.allowed()
            if not allowed:
                if g.state:
                    terminated = True    # grammar complete, nothing extends it
                else:
                    dead = True
                break
            a = torch.tensor(sorted(allowed), dtype=torch.long)
            b = int(a[refined[k, a].argmax()])
            guess[0, frontier + 1] = b
            committed[frontier] = True
            commit_pass[frontier] = passes - 1
            commit_conf[frontier] = float(torch.sigmoid(conf[k]).detach())
            commit_logits[frontier] = refined[k]
            commit_constrained[frontier] = True
            refined_by_row[frontier] = refined[k]
            if not g.step(b):
                dead = True
            frontier += 1
            budget -= 1
    if not bool(committed.all()):
        for j in range(B):
            if committed[j]:
                continue
            r = refined_by_row.get(j)
            guess[0, j + 1] = r.argmax() if r is not None else logits[0, j].argmax()
            commit_logits[j] = (r if r is not None else logits[0, j])
            committed[j] = True
            commit_pass[j] = passes - 1
            fallback += 1
    restore(s, snap)
    s.byte(guess[:, :B])
    return {"outputs": guess[0, 1:B + 1].clone(),
            "next_input": int(guess[0, B]),
            "bytes": guess[:, :B].clone(), "passes": passes,
            "forwards": passes + 1, "fallback": fallback,
            "commit_pass": commit_pass, "commit_conf": commit_conf,
            "commit_logits": commit_logits,
            "commit_constrained": commit_constrained, "dead": dead,
            "terminated": terminated}


# ------------------------------------------------------------- baselines ----
def ar_greedy(s, n, first_input):
    """n free-running AR bytes from a stepper positioned after the prefix."""
    out, b = [], torch.tensor([[int(first_input)]])
    for _ in range(n):
        lg = s.byte(b)[0, 0]
        b = lg.argmax().reshape(1, 1)
        out.append(int(b[0, 0]))
    return out


def ce_at(logits, target):
    lp = F.log_softmax(logits.float(), dim=-1)
    return float(-lp[target].item()), int(logits.argmax(-1).item() == int(target))


def load_model():
    model, _ck = load_arm(CKPT)
    return model
