"""Item 4 (review 3) - full-system resource audit. One script, one table.

Everything is measured fresh on the same code paths the system ships:
  A. model resident VRAM fp32 (RTX 3070 laptop, 8 GB) + param count
  B. prefill (shipped full forward, T=256) and eager KV-cached decode; the graphed
     tiers (260 tok/s fp32, 423 tok/s fp16) stay cited from bench_kv_graph - graphs
     are per-tier work, re-measuring them here adds nothing
  C. power draw during decode (nvidia-smi power.draw, explicitly requested field)
     -> energy per byte
  D. retrieval graft, the consumer configuration (bm25, expand=True) on the external
     NFCorpus archive: index bytes per source byte, build time, search p50/p95/p99;
     plus the scripture configuration (tfidf) that rebar_system ships
  E. copy table bytes per source byte: the 32-bit splitmix64 arm of copytable_sweep
  F. peak extraction RAM: ru_maxrss of the consumer corpus subprocess (c4 eval)
"""
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))

ROWS = []


def row(label, value, note=""):
    ROWS.append((label, value, note))
    print("%-34s %s" % (label, value), flush=True)


# ============================== A/B/C: GPU ==============================
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from arch_rope import Net, HEADS, rope_tables, apply_rope  # noqa: E402

dev = "cuda"
D = os.path.join(HERE, "spike_weights")
sd = torch.load(os.path.join(D, "pretrain40_rope_mix.pt"), map_location=dev)
if isinstance(sd, dict) and "model" in sd:
    sd = sd["model"]
m = Net().to(dev)
m.load_state_dict(sd)
m.eval()
d = m.emb.weight.shape[1]
H = HEADS
dh = d // H
nparams = sum(p.numel() for p in m.parameters())
row("A model params", "%.1f M" % (nparams / 1e6), "looped: weights re-read %d x per forward" % m.passes)
row("A model weights fp32", "%.1f MB" % (nparams * 4 / 1e6))

torch.cuda.reset_peak_memory_stats()
row("A VRAM allocated after load", "%.1f MB" % (torch.cuda.memory_allocated() / 1e6))
row("A VRAM reserved after load", "%.1f MB" % (torch.cuda.memory_reserved() / 1e6))

# ---- B: prefill (shipped full forward shape) ----
raw = open(os.path.join(D, "stories.txt"), "rb").read()[:256]
ids = torch.tensor([list(raw)], device=dev)
with torch.no_grad():
    for _ in range(3):
        m(ids)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        m(ids)
    torch.cuda.synchronize()
pref_ms = (time.perf_counter() - t0) / 20 * 1e3
row("B prefill T=256 (shipped fwd)", "%.1f ms = %.0f KB/s" % (pref_ms, 256 / pref_ms * 1e3), "eager, 20-run mean")

# ---- B/C: eager KV-cached decode + power sampling ----
TILECAP = 255
cos_all, sin_all = rope_tables(TILECAP, dh, dev)
kbuf = [[torch.zeros(1, H, TILECAP, dh, device=dev) for _ in m.blocks] for _ in range(m.passes)]
vbuf = [[torch.zeros(1, H, TILECAP, dh, device=dev) for _ in m.blocks] for _ in range(m.passes)]


def forward_n(seq, np_):
    """Batched capture forward (spec_decode.forward_n): logits + per-(pass, block) K/V."""
    x = m.emb(torch.tensor([list(seq)], device=dev))
    Bs, Ts, _ = x.shape
    Ks = [[None] * len(m.blocks) for _ in range(np_)]
    Vs = [[None] * len(m.blocks) for _ in range(np_)]
    cos, sin = rope_tables(Ts, dh, dev)
    for p in range(np_):
        for b, block in enumerate(m.blocks):
            h = block.n1(x)
            q, k, v = block.qkv(h).chunk(3, -1)
            q, k, v = (t.view(Bs, Ts, H, dh).transpose(1, 2) for t in (q, k, v))
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            Ks[p][b], Vs[p][b] = k, v
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + block.o(a.transpose(1, 2).reshape(Bs, Ts, d))
            x = x + block.down(F.gelu(block.up(block.n2(x))))
    x = m.norm(x)
    return x[0] @ m.emb.weight.T, Ks, Vs


def step(tok, pos):
    """One eager cached decode step through all passes (spec_decode.draft_step, dp=passes)."""
    x = m.emb(torch.tensor([tok], device=dev))
    for p in range(m.passes):
        for b, block in enumerate(m.blocks):
            h = block.n1(x)
            q, k, v = block.qkv(h).chunk(3, -1)
            q, k, v = (t.view(1, 1, H, dh).transpose(1, 2) for t in (q, k, v))
            c, s = cos_all[pos:pos + 1], sin_all[pos:pos + 1]
            q, k = apply_rope(q, c, s), apply_rope(k, c, s)
            kbuf[p][b][:, :, pos] = k[0, :, 0]
            vbuf[p][b][:, :, pos] = v[0, :, 0]
            a = F.scaled_dot_product_attention(q, kbuf[p][b][:, :, :pos + 1], vbuf[p][b][:, :, :pos + 1])
            x = x + block.o(a.transpose(1, 2).reshape(1, 1, d))
            x = x + block.down(F.gelu(block.up(block.n2(x))))
    x = m.norm(x)
    return (x.view(1, d) @ m.emb.weight.T).view(-1)


def decode_round(prompt, n):
    with torch.no_grad():
        lg, Ks, Vs = forward_n(prompt, m.passes)
        L = len(prompt)
        for p in range(m.passes):
            for b in range(len(m.blocks)):
                kbuf[p][b][:, :, :L] = Ks[p][b][0, :, :L, :]
                vbuf[p][b][:, :, :L] = Vs[p][b][0, :, :L, :]
        tok, pos, out = int(lg[L - 1].argmax()), L, bytearray()
        for _ in range(n):
            tok = int(step(tok, pos).argmax())
            pos += 1
            out.append(tok)
        return bytes(out)


prompt = open(os.path.join(D, "stories.txt"), "rb").read()[:64]
decode_round(prompt, 8)          # warmup
torch.cuda.synchronize()

# clean decode timing: NO concurrent sampler (the first run measured 7.1 ms/tok with
# 150 nvidia-smi polls running alongside - polluted). Power is sampled separately.
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.perf_counter()
rounds = 8
for _ in range(rounds):
    decode_round(prompt, 191)
torch.cuda.synchronize()
dec_s = time.perf_counter() - t0
tok_s = rounds * 191 / dec_s
row("B decode eager KV-cached", "%.2f ms/tok = %.0f tok/s" % (1000 / tok_s, tok_s),
    "cited tiers: 260 graph fp32 / 423 fp16")
row("A VRAM peak during decode", "%.1f MB" % (torch.cuda.max_memory_allocated() / 1e6),
    "allocated, fp32, inference (no_grad)")

# power window: the field IS requested explicitly (power.draw). Timing above is the
# clean number; this burst only feeds the power samples.
sampler = subprocess.Popen(
    ["bash", "-c", "for i in $(seq 1 100); do nvidia-smi --query-gpu=power.draw "
     "--format=csv,noheader,nounits; sleep 0.1; done"],
    stdout=subprocess.PIPE, text=True)
time.sleep(0.5)
for _ in range(6):
    decode_round(prompt, 191)
torch.cuda.synchronize()
power = np.array([float(x) for x in sampler.communicate()[0].split() if x.strip()])
row("C power during decode", "%.1f W mean, %.1f W max (idle %.1f W)"
    % (power.mean(), power.max(), power.min()))
row("C energy per decoded byte", "%.3f J" % (power.mean() / tok_s))

# ============================== D: retrieval graft ==============================
from lexical_index import LexicalIndex  # noqa: E402

doc = open(os.path.join(HERE, "rust_bench", "doc.bin"), "rb").read()
queries = [q for q in open(os.path.join(HERE, "rust_bench", "queries.txt")).read().splitlines() if q]


def index_bytes(L_):
    """Sparse matrices + vocab dict + bm25 side structures (the shipped layout)."""
    b = 0
    for mat in (L_.mat, getattr(L_, "_counts", None), getattr(L_, "_csc", None)):
        if mat is not None:
            b += mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes
    v = L_.vec.vocabulary_
    b += sys.getsizeof(v) + sum(sys.getsizeof(k) + sys.getsizeof(x) for k, x in v.items())
    for a in ("_idf", "_dl"):
        x = getattr(L_, a, None)
        if x is not None:
            b += np.asarray(x).nbytes
    return b


# consumer configuration (consumer_extract.py:382)
Lc = LexicalIndex(1024, method="bm25", expand=True)
t0 = time.perf_counter()
Lc.build(doc)
build_s = time.perf_counter() - t0
Lc.search("warmup vitamin muscles", k=100)          # lazy bm25 build happens here
bc = index_bytes(Lc)
row("D archive (external NFCorpus)", "%.2f MB, %d tiles" % (len(doc) / 1e6, len(doc) // 1024))
row("D index build (consumer cfg)", "%.0f ms" % (build_s * 1e3), "bm25 lazy part on first search")
row("D index bytes (consumer cfg)", "%.2f MB = %.3fx source" % (bc / 1e6, bc / len(doc)),
    "bm25 + expand, CSR+CSC+vocab")

lat = []
for q in queries:
    best = []
    for _ in range(5):
        t0 = time.perf_counter()
        Lc.search(q, k=100)
        best.append(time.perf_counter() - t0)
    lat.append(sorted(best)[2])
lat = np.array(lat) * 1e3
row("D search latency", "p50 %.3f / p95 %.3f / p99 %.3f ms (n=%d)"
    % (np.percentile(lat, 50), np.percentile(lat, 95), np.percentile(lat, 99), len(queries)),
    "python graft; rust graft 0.114/0.430 recorded")

# scripture configuration (rebar_system.py:149 default tfidf)
Ls = LexicalIndex(1024).build(doc)
bs = index_bytes(Ls)
row("D index bytes (scripture cfg)", "%.2f MB = %.3fx source" % (bs / 1e6, bs / len(doc)), "tfidf only")

# ============================== E: copy table ==============================
from packed_table import build, W, _hash  # noqa: E402

kdoc = open(os.path.join(HERE, "_paper", "kjv.txt"), "rb").read()[:1 << 20]
keys64, vals = build(kdoc)
arr = np.frombuffer(kdoc, dtype=np.uint8)
M1 = np.uint64(0xbf58476d1ce4e5b9)
M2 = np.uint64(0x94d049bb133111eb)


def mix(h):
    h = h ^ (h >> np.uint64(30)); h = h * M1
    h = h ^ (h >> np.uint64(27)); h = h * M2
    return h ^ (h >> np.uint64(31))


mk = mix(keys64.copy())
order = np.argsort(mk, kind="stable")
mks, mvs = mk[order], vals[order]
last = np.r_[mks[1:] != mks[:-1], True]
keys_m, vals_m = mks[last], mvs[last]
kw = keys_m >> np.uint64(64 - 32)
lastw = np.r_[kw[1:] != kw[:-1], True]
k32 = kw[lastw].copy()
mb = k32.size * (32 / 8 + 1) / 1e6
row("E copy table (32-bit mixed)", "%.2f MB per MiB = %.2fx source" % (mb, mb / (arr.size / 1e6)),
    "%d distinct 16-byte windows" % k32.size)

# ============================== F: peak extraction RAM ==============================
# ru_maxrss(CHILDREN) of THIS process is polluted by the fork window: a child spawned
# from a torch-loaded parent briefly carries the parent's CoW image as its own RSS
# before exec (first run read 2429 MB this way). So the eval runs under a tiny
# intermediary (no torch) whose CHILDREN stat is the eval's true peak.
wrap = (
    "import subprocess, sys, resource\n"
    "r = subprocess.run([sys.executable, %r], capture_output=True, text=True)\n"
    "print('child_exit', r.returncode)\n"
    "print('child_rss_kb', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
    "print('tail', r.stdout.strip().splitlines()[-1] if r.stdout.strip() else '')\n"
) % os.path.join(HERE, "consumer_cross.py")
out = subprocess.run([sys.executable, "-c", wrap], capture_output=True, text=True).stdout
info = dict(l.split(" ", 1) for l in out.strip().splitlines() if " " in l)
if info.get("child_exit") != "0":
    print(out)
    sys.exit(1)
peak_kb = int(info["child_rss_kb"])
row("F consumer c4 eval subprocess", "exit 0", info.get("tail", ""))
row("F peak extraction RAM (ru_maxrss)", "%.1f MB" % (peak_kb / 1024.0),
    "whole controller incl. numpy+sklearn import baseline (~180 MB)")

print("\n%-34s %-38s %s" % ("AUDIT-ITEM", "MEASURED", "NOTE"))
for label, value, note in ROWS:
    print("%-34s %-38s %s" % (label, value, note))
print("AUDIT-DONE")
