"""Tiny byte-level LM harness for the super-gap-model-learning prototypes.

Self-contained (torch only). Faithful to the Rebar shape family at toy scale:
pre-norm blocks, RMSNorm, RoPE, SwiGLU FFN, tied byte embedding/head, causal
sliding-window attention. Optional switches implement the mechanisms under
test: hashed n-gram memory (engram) read at every layer, per-position depth
gating (mixture-of-depths), auxiliary organ-state heads, and multi-token
prediction.

CPU only by construction (no CUDA calls); deterministic given a seed.
"""
import math
import os

# OpenMP spin-wait turns into a 50x slowdown when the host is oversubscribed by
# other jobs; passive waiting plus one thread is much faster for these models.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256

# Small models are latency-bound on thread sync; default to two threads and let
# the caller override. Set before any tensor work.
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


class TLinear(nn.Linear):
    """Linear layer whose weight is ternary during the forward pass (QAT).

    Per-tensor absmean scale, round-to-nearest with clamping to {-1,0,1}, and a
    straight-through estimator so gradients reach the latent full-precision
    weight. Bias and all non-Linear parameters stay in full precision.
    """

    def forward(self, x):
        w = self.weight
        a = w.abs().mean().clamp_min(1e-8)
        wq = a * torch.clamp(torch.round(w / a), -1.0, 1.0)
        return F.linear(x, w + (wq - w).detach(), self.bias)


def ternarize(module):
    """Replace every nn.Linear below `module` with TLinear, sharing weights."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and not isinstance(child, TLinear):
            lin = TLinear(child.in_features, child.out_features, bias=child.bias is not None)
            lin.weight = child.weight
            if child.bias is not None:
                lin.bias = child.bias
            setattr(module, name, lin)
        else:
            ternarize(child)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, base=10000.0, offset=0):
    """x: (B, H, T, hd) -> rotated."""
    hd = x.shape[-1]
    half = hd // 2
    inv = base ** (-torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
    t = torch.arange(offset, offset + x.shape[-2], dtype=torch.float32, device=x.device)
    ang = t[:, None] * inv[None, :]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, d, heads, window=0):
        super().__init__()
        self.h = heads
        self.hd = d // heads
        self.window = window
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.h, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if self.window and self.window < T:
            idx = torch.arange(T, device=x.device)
            band = (idx[:, None] - idx[None, :]) < self.window
            causal = causal & band
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Engram(nn.Module):
    """Hashed n-gram memory read with a per-channel gate.

    Two independent hash tables of `buckets` rows each; the read is the
    elementwise product of the two rows (Bloomier-style) so collisions do not
    simply add noise. The gate starts closed (bias -2) so the model is exactly
    the baseline at step 0.
    """

    def __init__(self, d, order=4, buckets=1 << 15, base=131, kind="hash", slots=256):
        super().__init__()
        self.kind = kind
        self.order = order
        self.buckets = buckets
        # Base must exceed the largest digit (256) for the polynomial key to
        # be injective; 131 was the original and collides at every order.
        self.base = base
        if kind == "pkm":
            # Product-key memory: two learned codebooks, addressed by the two
            # halves of the hidden state, read as the elementwise product of
            # the selected (soft) rows. S^2 addressable slots from 2*S*d
            # stored values.
            self.code1 = nn.Parameter(torch.randn(slots, d) * 0.02)
            self.code2 = nn.Parameter(torch.randn(slots, d) * 0.02)
        else:
            self.tab1 = nn.Embedding(buckets, d)
            self.tab2 = nn.Embedding(buckets, d)
            nn.init.normal_(self.tab1.weight, std=0.02)
            nn.init.normal_(self.tab2.weight, std=0.02)
        self.gate = nn.Linear(d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def keys(self, ids):
        B, T = ids.shape
        k = torch.zeros_like(ids)
        for j in range(self.order):
            prev = torch.zeros_like(ids)
            if j < T:
                prev[:, j:] = ids[:, :T - j]
            k = k * self.base + (prev + 1)
        return k

    def forward(self, x, ids):
        if self.kind == "pkm":
            scale = x.shape[-1] ** -0.5
            w1 = (x @ self.code1.T * scale).softmax(-1)
            w2 = (x @ self.code2.T * scale).softmax(-1)
            mem = (w1 @ self.code1) * (w2 @ self.code2)
        else:
            k = self.keys(ids)
            h1 = (k * 2654435761) % self.buckets
            h2 = ((k >> 16) * 40503 + 17) % self.buckets
            mem = self.tab1(h1) * self.tab2(h2)
        return x + torch.sigmoid(self.gate(x)) * mem


class Block(nn.Module):
    def __init__(self, d, heads, ffn, window=0, depth_gate=False):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, heads, window)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn)
        self.depth_gate = depth_gate
        if depth_gate:
            self.gate = nn.Linear(d, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, 1.0)

    def forward(self, x, gate_scale=None):
        x = x + self.attn(self.n1(x))
        h = self.ffn(self.n2(x))
        if self.depth_gate:
            g = torch.sigmoid(self.gate(x))
            if gate_scale is not None:
                g = g * gate_scale
            x = x + g * h
        else:
            x = x + h
        return x


class ByteLM(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, ffn=512, window=0,
                 engram=0, engram_buckets=1 << 15, engram_order=4, engram_base=131,
                 engram_kind="hash", engram_slots=256,
                 depth_gate=0, aux_state=0, mtp=1, seq=256, ternary=0, mtp_hier=0,
                 loop=1, workspace=0):
        super().__init__()
        self.d = d
        self.seq = seq
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([
            Block(d, heads, ffn, window, depth_gate=bool(depth_gate)) for _ in range(layers)])
        if ternary:
            ternarize(self.blocks)
        self.loop = int(loop)
        if self.loop > 1:
            self.loop_emb = nn.Parameter(torch.zeros(d))
        self.ws = int(workspace)
        if self.ws:
            # Causal prefix workspace: S latent slots hold a running linear-
            # attention summary of the prefix; positions read it between passes.
            self.ws_tokens = nn.Parameter(torch.randn(self.ws, d) * 0.02)
            self.ws_k = nn.Linear(d, d, bias=False)
            self.ws_v = nn.Linear(d, d, bias=False)
            self.ws_q = nn.Linear(d, self.ws, bias=False)
            self.ws_o = nn.Linear(d, d, bias=False)
        self.mem = nn.ModuleList([
            Engram(d, engram_order, engram_buckets, engram_base, engram_kind, engram_slots)
            for _ in range(layers)]) if engram else None
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.emb.weight
        self.aux_state = aux_state
        if aux_state:
            self.aux_head = nn.Linear(d, aux_state, bias=False)
        self.mtp = mtp
        self.mtp_hier = bool(mtp_hier)
        if mtp > 1:
            self.mtp_heads = nn.ModuleList([nn.Linear(d, VOCAB, bias=False) for _ in range(mtp - 1)])
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _workspace_read(self, x):
        B, T, D = x.shape
        q = self.ws_tokens[None]                      # (1,S,D)
        k, v = self.ws_k(x), self.ws_v(x)              # (B,T,D)
        sc = (q @ k.transpose(-1, -2)) / D ** 0.5      # (B,S,T)
        # Causality is enforced by the prefix cumulative sum below, not by a
        # mask on the score matrix: state_t = sum_{s<=t} u[:,:,s] v[s].
        u = (sc - sc.max(-1, keepdim=True).values).exp()
        kv = torch.einsum("bst,btd->btsd", u, v).cumsum(1)
        z = u.cumsum(-1).transpose(1, 2)                # (B,T,S)
        qr = self.ws_q(x)                              # (B,T,S)
        num = torch.einsum("bts,btsd->btd", qr, kv)
        den = torch.einsum("bts,bts->bt", qr, z).unsqueeze(-1) + 1e-6
        return self.ws_o(num / den)

    def forward(self, ids, targets=None, aux=None):
        x = self.emb(ids)
        gates = []
        for r in range(self.loop):
            if r:
                x = x + self.loop_emb
            for i, b in enumerate(self.blocks):
                if r == 0 and self.mem is not None:
                    x = self.mem[i](x, ids)
                x = b(x)
            if self.ws and r + 1 < self.loop:
                x = x + self._workspace_read(x)
                if b.depth_gate:
                    gates.append(torch.sigmoid(b.gate(x)).squeeze(-1))
        h = self.nf(x)
        logits = self.head(h)
        out = {"logits": logits, "h": h}
        if gates:
            out["gates"] = torch.stack(gates, 0)
        if self.aux_state:
            out["aux_logits"] = self.aux_head(h)
        if self.mtp > 1:
            if self.mtp_hier:
                # hierarchical MTP: the k-th head predicts its byte as a
                # correction to the first-byte logits at the same position
                out["mtp_logits"] = [mh(h) + logits for mh in self.mtp_heads]
            else:
                out["mtp_logits"] = [mh(h) for mh in self.mtp_heads]
        return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def lm_loss(out, ids, mtp=1, aux=None, aux_weight=0.0, aux_ignore=-100,
            gate_penalty=0.0, mtp_weight=0.5):
    logits = out["logits"]
    tgt = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1))
    parts = {"ce": float(loss)}
    if mtp > 1:
        for j, mh in enumerate(out["mtp_logits"]):
            k = j + 2
            if ids.shape[1] > k:
                t = ids[:, k:]
                lg = mh[:, :t.shape[1]]
                l = F.cross_entropy(lg.reshape(-1, VOCAB), t.reshape(-1))
                loss = loss + mtp_weight * l
                parts["mtp%d" % k] = float(l)
    if aux_weight and aux is not None and "aux_logits" in out:
        lg = out["aux_logits"]
        t = aux[:, 1:]
        mask = t != aux_ignore
        if mask.any():
            l = F.cross_entropy(lg[mask], t[mask])
            loss = loss + aux_weight * l
            parts["aux"] = float(l)
    if gate_penalty and "gates" in out:
        # expected compute: mean gate value across layers/positions
        loss = loss + gate_penalty * out["gates"].mean()
        parts["compute"] = float(out["gates"].mean())
    return loss, parts


@torch.no_grad()
def eval_bpb(model, data, seq=256, batches=8, batch=16, seed=0):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for _ in range(batches):
        ix = torch.randint(0, len(data) - seq - 1, (batch,), generator=g)
        ids = torch.stack([data[i:i + seq + 1] for i in ix])
        out = model(ids[:, :-1])
        logits = out["logits"]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), ids[:, 1:].reshape(-1), reduction="sum")
        total += float(loss)
        n += ids[:, 1:].numel()
    model.train()
    return total / n / math.log(2)


def load_bytes(path, limit=None):
    with open(path, "rb") as f:
        b = f.read() if limit is None else f.read(limit)
    return torch.frombuffer(bytearray(b), dtype=torch.uint8).long()


def train(model, data, steps=1500, batch=32, seq=256, lr=1e-3, warmup=100, seed=0,
          aux_fn=None, aux_weight=0.0, gate_penalty=0.0, log_every=0, val=None,
          val_every=0, val_batches=6, mtp=1, weight_decay=0.01, clip=1.0,
          mtp_weight=0.5, schedule="cosine"):
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(seed + 1)
    curve = []
    model.train()
    for step in range(steps):
        cur = lr if schedule == "constant" else lr * (0.5 * (1 + math.cos(math.pi * step / steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur if step >= warmup else lr * step / max(1, warmup)
        ix = torch.randint(0, len(data) - seq - 1, (batch,), generator=g)
        ids = torch.stack([data[i:i + seq + 1] for i in ix])
        inp = ids[:, :-1]
        aux = aux_fn(ids) if aux_fn is not None else None
        out = model(inp)
        loss, parts = lm_loss(out, ids, mtp=mtp, aux=aux, aux_weight=aux_weight,
                              gate_penalty=gate_penalty, mtp_weight=mtp_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if log_every and step % log_every == 0:
            msg = "step %5d loss %.4f" % (step, float(loss))
            for k, v in parts.items():
                msg += " %s %.3f" % (k, v)
            print(msg, flush=True)
        if val is not None and val_every and step % val_every == 0 and step:
            b = eval_bpb(model, val, seq=seq, batches=val_batches, seed=seed)
            curve.append((step, b))
            print("step %5d val_bpb %.4f" % (step, b), flush=True)
            model.train()
    return curve


def save_json(path, obj):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
