#!/usr/bin/env python3
"""BAES: bandwidth-aware evidence scheduling cost model.

Extends super-decode's decode cost model
(research/prototypes/super-decode/decode-model/decode_model.py) from a pure
decoder step cost to a joint decode + memory-evidence budget:

    rows   = active sessions + verify tokens + evidence rows
    weight = W * ceil(rows / 8)                  band sweep
    kv     = kv_read * active sessions           real ring geometry
    ev     = evidence tokens * bytes/token       prefix pages
    t      = max((weight + kv + ev) / BW, flops(rows) / peak)

The memory trace is the LongMemEval oracle distribution (one case = one
request; its haystack sessions are the resident sequences; every token is a
byte because Rebar is byte-level).  The policy is a regime detector plus four
actions: pack rows, prefetch, reserve KV, speculate.

All constants that can be measured on the real decoder come from
measurements.json (see REPORT.md for the commands).  The step calibration
(22.9 ms per 128 rows, 68.9 GB/s effective, 35% of AVX2-FMA peak) is inherited
from the super-decode cost model unchanged.
"""
import json
import math

# ---- inherited calibration (super-decode decode_model.py) ------------------
P = 3.08e6                 # parameters of the 3.08M byte-level decoder
BW = 68.9e9                # effective bytes/s implied by 22.9 ms / 128 rows
PEAK = 8 * 8 * 2 * 2.5e9    # 8 cores * 8 f32 lanes * FMA * 2.5 GHz
EFF = 0.35                 # fraction of peak the real kernel reaches
DISPATCHES = 48
DISP_SPIN = 0.24e-6
BAND = 8                   # rows per band sweep (real rowblock: block8 best)
T_BASE = 22.9e-3

WEIGHT_BYTES = P * 4
COMPUTE_PER_ROW = 2 * P / (PEAK * EFF)   # seconds per row at 35% peak

# ---- measured decoder facts ------------------------------------------------
M = json.load(open("measurements.json"))
KV_READ = M["decoder_dump"]["kv_read_bytes_per_row_step"]     # 1 MiB / row / step
KV_RING = M["decoder_dump"]["kv_ring_bytes_per_row"]           # 2.06 MiB / row
PAGE_BYTES = M["prefixbench"]["page_bytes"]
KV_PER_TOKEN = M["prefixbench"]["kv_bytes_per_token_prefix"]  # 2328 B / token
L3 = M["host"]["l3_bytes"]
WEIGHTS_BYTES = M["decoder_dump"]["weights_bytes_f32"]

# Documented serving prefill: 49.5 ms for a 1024-token call is 20.7k tok/s.
PREFILL_MS_PER_TOKEN = 49.5 / 1024.0
# Restore is cheaper than prefill by the measured prefixbench ratio (median of
# the two runs, which are load-inflated but share the same process).
RESTORE_RATIO = ((13.020 / 4899.29) + (4.634 / 29592.13)) / 2
RESTORE_MS_PER_TOKEN = PREFILL_MS_PER_TOKEN * RESTORE_RATIO


def t_band(rows, kv_rows=0, k=1, packed=True):
    """Seconds for one step: `rows` rows, `kv_rows` sequences carrying KV, `k`
    tokens per row (verify).  `packed` puts rows into bands of 8."""
    bands = math.ceil(rows / BAND) if packed else rows
    traffic = (bands * WEIGHT_BYTES + kv_rows * KV_READ) / BW
    compute = rows * k * COMPUTE_PER_ROW
    return max(traffic, compute, DISPATCHES * DISP_SPIN)


def spec_speedup(rows, kv_rows, alpha=0.52, K=2):
    """Projected speedup of band-major verify: E[accepted] / cost ratio."""
    accepted = (1 - alpha ** (K + 1)) / (1 - alpha)
    t0 = t_band(rows, kv_rows, k=1)
    tk = t_band(rows, kv_rows, k=K + 1)
    return accepted / (tk / t0)


def regime(rows, kv_rows, ev_rows, prev=None, hysteresis=0.10):
    """Classify the bottleneck from the same terms the cost uses."""
    weight = math.ceil(rows / BAND) * WEIGHT_BYTES / BW
    kv = kv_rows * KV_READ / BW
    ev = ev_rows * KV_PER_TOKEN / BW
    compute = rows * COMPUTE_PER_ROW
    scores = {
        "weight-bound": weight + 1e-12,
        "compute-bound": compute,
        "kv-bound": kv + 1e-12,
        "evidence-bound": ev + 1e-12,
    }
    best = max(scores, key=scores.get)
    if prev and prev != best and scores[best] < scores[prev] * (1 + hysteresis):
        return prev
    return best


def l2_miss(rows, evidence_bytes):
    """Working-set proxy for the >5% L2-miss gate: weights + KV rings +
    evidence pages against L3.  Linear spill above L3, capped at 1."""
    working = WEIGHTS_BYTES + rows * KV_RING + evidence_bytes
    if working <= L3:
        return 0.0
    return min(1.0, (working - L3) / working)


def evidence_cost(tokens, reserve_rows, pool_bytes):
    """Seconds to admit `tokens` of evidence with `reserve_rows` KV rows held in
    the same pool.  Resident prefix pages restore; evicted ones re-prefill."""
    need = tokens * KV_PER_TOKEN
    free = max(0.0, pool_bytes - reserve_rows * KV_RING)
    miss = 1.0 if need <= 0 else max(0.0, 1.0 - free / need)
    restore = tokens * RESTORE_MS_PER_TOKEN
    refill = tokens * miss * PREFILL_MS_PER_TOKEN
    return (restore + refill) / 1e3, miss


# ---- policies --------------------------------------------------------------
class Policy:
    """Static stack vs BAES.  `static` reproduces the first-pass defaults:
    no joint packing, speculation always on, prefetch always on, KV reserved
    for the configured 128-row serving batch, evidence admitted serially."""

    def __init__(self, name, pack=False, spec_gate=False, kv_shrink=False,
                 prefetch_gate=False, overlap=False):
        self.name = name
        self.pack = pack
        self.spec_gate = spec_gate
        self.kv_shrink = kv_shrink
        self.prefetch_gate = prefetch_gate
        self.overlap = overlap

    def actions(self, rows, kv_rows, ev_rows, evidence_bytes, prev_regime=None,
                alpha=0.52):
        reg = regime(rows, kv_rows, ev_rows, prev_regime)
        spec = True
        if self.spec_gate:
            spec = reg == "weight-bound" and spec_speedup(rows, kv_rows, alpha) > 1.05
        prefetch = True
        if self.prefetch_gate:
            prefetch = reg == "weight-bound" and l2_miss(rows, evidence_bytes) > 0.05
        pack = True if self.pack else False
        return {"regime": reg, "spec": spec, "prefetch": prefetch, "pack": pack}


STATIC = Policy("static")
PACK = Policy("pack", pack=True)
SPEC_GATE = Policy("spec-gate", spec_gate=True)
KV_SHRINK = Policy("kv-shrink", kv_shrink=True)
KV_OVERLAP = Policy("kv+overlap", kv_shrink=True, overlap=True)
PACK_SPEC = Policy("pack+spec-gate", pack=True, spec_gate=True)
BAES = Policy("baes", pack=True, spec_gate=True, kv_shrink=True,
              prefetch_gate=True, overlap=True)


# ---- replay ----------------------------------------------------------------
OVERLAP_FRACTION = 0.5   # conservative: half of the fetch hides behind rows


def window_cost(cases, policy, pool_bytes=64 << 20, multi=True, reserve_static=128,
                answer_tokens=64, alpha=0.52, overlap_fraction=None):
    """Modeled seconds to serve one concurrent window of cases at fixed evidence
    (same depth, hence the same score, for every policy)."""
    sessions = [len(c["sessions"]) for c in cases]
    ev_tokens = sum(c["total_bytes"] for c in cases)
    rows = sum(sessions)
    acts = policy.actions(rows, rows, min(ev_tokens, BAND), ev_tokens, alpha=alpha)

    # finding 06: band-stream prefetch pays 3-8% only when the L2 miss is >5%;
    # prefetching a resident band is wasted traffic instead.
    l2 = l2_miss(rows, ev_tokens)
    pf = 1.0
    if acts["prefetch"]:
        # a prefetch only hides memory stalls when the step is memory-bound;
        # otherwise it is extra traffic.
        memory_bound = (math.ceil(rows / BAND) * WEIGHT_BYTES / BW
                        + rows * KV_READ / BW) > rows * COMPUTE_PER_ROW
        pf = 0.95 if (l2 > 0.05 and memory_bound) else 1.01

    # KV reservation: the static stack sizes the ring for the 128-row serving
    # batch; BAES reserves the rows actually in flight.
    reserve = rows if (policy.kv_shrink or not multi) else reserve_static
    ev_s, ev_miss = evidence_cost(ev_tokens, reserve, pool_bytes)

    # ---- rows and bands ----------------------------------------------------
    verify = 2 if acts["spec"] else 0
    accepted = (1 - alpha ** 3) / (1 - alpha) if acts["spec"] else 1.0
    steps = answer_tokens / accepted
    step_rows = rows + verify * len(cases)
    if acts["pack"]:
        decode_bands = max(1, math.ceil(step_rows / BAND))
    else:
        decode_bands = sum(math.ceil((s + verify) / BAND) for s in sessions)
    total_decode_bands = steps * decode_bands
    spare = steps * max(0, decode_bands * BAND - step_rows)
    ev_bands = math.ceil(ev_tokens / BAND)
    if acts["pack"]:
        ev_bands_extra = max(0, math.ceil((ev_tokens - spare) / BAND))
    else:
        ev_bands_extra = ev_bands
    weight = (total_decode_bands + ev_bands_extra) * WEIGHT_BYTES / BW
    kv = steps * rows * KV_READ / BW
    compute = (steps * step_rows + ev_tokens) * COMPUTE_PER_ROW
    work = max(weight + kv, compute, steps * DISPATCHES * DISP_SPIN)

    # evidence byte movement (restore or re-prefill) either overlaps decode or
    # is paid before it
    ovl = OVERLAP_FRACTION if overlap_fraction is None else overlap_fraction
    if policy.overlap:
        total = work + ev_s - ovl * min(work, ev_s)
    else:
        total = work + ev_s
    total *= pf
    return total, {"regime": acts["regime"], "spec": acts["spec"],
                   "prefetch": acts["prefetch"], "l2_miss": l2,
                   "evidence_miss": ev_miss, "reserve": reserve,
                   "step_ms": work / max(steps, 1) * 1e3}
