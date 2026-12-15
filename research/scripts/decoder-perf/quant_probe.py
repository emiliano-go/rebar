#!/usr/bin/env python3
"""Find the smallest weight format that keeps the decoder's decisions.

Reads the Rust weight dump, quantises every matrix that feeds a dot product,
writes a new dump with the dequantised values, and runs the real Rust decoder
(`decoder-rs/target/release/logits`) through a battery of prompts to measure
actual argmax flips and logit drift. Nothing in the decoder is modified.

    .venv/bin/python research/scripts/decoder-perf/quant_probe.py --all
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DUMP = os.path.join(REPO, "models", "rebar-intent-v3d.pt.rs.bin")
LOGITS = os.path.join(REPO, "decoder-rs", "target", "release", "logits")
TMP = os.path.join(HERE, "tmp")

VOCAB = 260
BATTERY = [
    "add milk to my shopping list",
    "put bread on the shopping list",
    "how much did i spend in total",
    "how many contacts do i have",
    "what is on my shopping list",
    "how much milk do i have",
    "remove milk from the shopping list",
    "i bought coffee for 4.50 yesterday",
    "add bananas",
    "delete the shopping list",
    "when did i last buy milk",
    "i have 3 litres of milk",
    "how much did i spend on coffee",
    "quanto gastei no total",
]

WIDE = [
    "add eggs to my shopping list",
    "put cheese on the shopping list",
    "how much did i spend on bread",
    "how many contacts do i have now",
    "what is on my shopping list today",
    "how much coffee do i have",
    "remove bread from the shopping list",
    "i bought milk for 2.30 yesterday",
    "delete the shopping list please",
    "when did i last buy eggs",
    "i have 5 litres of milk",
    "how much did i spend in total this week",
    "add apples",
    "i bought bread for 1.20 today",
    "what did i buy yesterday",
    "how much did i spend on milk",
    "add coffee to my shopping list",
    "remove coffee from the shopping list",
    "how many contacts do i have",
    "when did i last buy bread",
    "quanto gastei com leite",
    "adicione leite a minha lista",
    "qual e o total gasto",
    "quantos contatos eu tenho",
    "i have 2 litres of coffee",
    "i spent 7.80 on milk today",
    "add 3 boxes of bread",
    "delete bananas from the list",
    "what is the total",
    "how much do i have",
    "show my contacts",
    "list what i need",
    "remember that i bought milk",
    "forget the last purchase",
    "how much was the coffee",
    "put 2 litres of milk in the fridge",
    "did i buy bread this week",
    "what did i spend 4.50 on",
    "remove 1 item",
    "add 2 contacts",
    "find milk in my notes",
    "when was my last coffee",
    "total spending for coffee",
    "count my contacts",
    "is milk on my list",
    "add rice and beans",
    "i paid 12.00 for groceries",
    "delete the last entry",
    "what is left on my list",
    "i have 4 litres of milk at home",
]

# Deterministic random printable prompts, a stress set that is not natural language.
import random

_rng = random.Random(20261214)
_alphabet = "abcdefghijklmnopqrstuvwxyz 0123456789.-,:?/"
for _ in range(12):
    n = _rng.randint(12, 40)
    WIDE.append("".join(_rng.choice(_alphabet) for _ in range(n)))

WIDE = [s for s in WIDE if len(s) <= 200]


def parse_dump(path):
    raw = open(path, "rb").read()
    if raw[:4] != b"RBW1":
        raise SystemExit("not an RBW1 dump")
    off = 4
    (count,) = struct.unpack_from("<I", raw, off)
    off += 4
    tensors = []
    for _ in range(count):
        (n,) = struct.unpack_from("<I", raw, off)
        off += 4
        name = raw[off : off + n].decode()
        off += n
        (nd,) = struct.unpack_from("<I", raw, off)
        off += 4
        dims = list(struct.unpack_from("<%dI" % nd, raw, off))
        off += 4 * nd
        (cnt,) = struct.unpack_from("<I", raw, off)
        off += 4
        data = torch.frombuffer(
            bytearray(raw[off : off + 4 * cnt]), dtype=torch.float32
        ).clone()
        off += 4 * cnt
        tensors.append({"name": name, "dims": dims, "data": data})
    if off != len(raw):
        raise SystemExit("dump length mismatch")
    return tensors


def write_dump(path, tensors):
    parts = [b"RBW1", struct.pack("<I", len(tensors))]
    for t in tensors:
        nb = t["name"].encode()
        payload = t["data"].contiguous().to(torch.float32).numpy().astype("<f4").tobytes()
        parts.append(struct.pack("<I", len(nb)) + nb)
        parts.append(
            struct.pack("<I", len(t["dims"]))
            + struct.pack("<%dI" % len(t["dims"]), *t["dims"])
        )
        parts.append(struct.pack("<I", len(payload) // 4) + payload)
    with open(path, "wb") as fh:
        fh.write(b"".join(parts))


MATVEC_RE = re.compile(
    r"^(emb\.weight|blocks\.\d+\.(qkv|out|mlp\.w1|mlp\.w2|mlp\.w3|sq)\.weight"
    r"|slow\.(wq|wk|wv|read_proj|erase_g|write_g)\.weight"
    r"|pool\.routers\.\d+\.weight)$"
)


def logical_views(tensors):
    """Yield (name, get(M) -> R x C logical matrix, set(Mhat)).

    Logical layout is the one the dot product walks: rows are outputs, columns
    are the input the activation multiplies. The pool tensors are stored
    transposed relative to that, which is why they need the transpose.
    """
    for idx, t in enumerate(tensors):
        name = t["name"]
        dims = t["dims"]
        data = t["data"]
        if MATVEC_RE.match(name):
            R, C = dims[0], dims[1]
            yield idx, name, lambda d=data, R=R, C=C: d.reshape(R, C), (
                lambda m, d=data: d.copy_(m.reshape(-1))
            )
        elif name in ("pool.w1", "pool.w2"):
            E, A, B = dims
            yield idx, name, lambda d=data, E=E, A=A, B=B: torch.stack(
                [d[e].reshape(A, B).t() for e in range(E)]
            ), (lambda m, d=data, E=E, A=A, B=B: None)
            # handled separately below


def apply_format(tensors, fmt):
    """Quantise-dequantise every matvec matrix in place on a copy."""
    out = [{"name": t["name"], "dims": list(t["dims"]), "data": t["data"].clone()} for t in tensors]
    bits_tot = 0.0
    params_tot = 0
    stats = []  # (label, M, Mhat)
    for idx, t in enumerate(out):
        name = t["name"]
        dims = t["dims"]
        data = t["data"]
        if MATVEC_RE.match(name):
            R, C = dims[0], dims[1]
            M = data.reshape(R, C).clone()
            Mhat, bpe, extra = fmt(name, M)
            data.copy_(Mhat.reshape(-1))
            bits_tot += R * C * bpe
            params_tot += R * C
            stats.append((name, M, Mhat))
        elif name in ("pool.w1", "pool.w2"):
            E, A, B = dims
            view = data.reshape(E, A, B)
            for e in range(E):
                M = view[e].t().contiguous()
                Mhat, bpe, extra = fmt("%s[%d]" % (name, e), M)
                view[e].copy_(Mhat.t())
                bits_tot += A * B * bpe
                params_tot += A * B
                stats.append(("%s[%d]" % (name, e), M, Mhat))
    return out, bits_tot, params_tot, stats


# ---------------------------------------------------------------------------
# Formats. Each returns (dequantised matrix, bits per element, extra info dict).

def fmt_f16(M):
    return M.half().float(), 16.0, {}


def _sym_rows(M, qmax):
    amax = M.abs().amax(dim=1, keepdim=True)
    scale = (amax / qmax).clamp_min(1e-30)
    q = torch.round(M / scale).clamp(-qmax, qmax)
    scale16 = scale.half().float()
    return q * scale16


def _sym_groups(M, qmax, group):
    R, C = M.shape
    if C % group:
        raise ValueError("group does not divide columns")
    X = M.reshape(R, C // group, group)
    amax = X.abs().amax(dim=2, keepdim=True)
    scale = (amax / qmax).clamp_min(1e-30)
    q = torch.round(X / scale).clamp(-qmax, qmax)
    scale16 = scale.half().float()
    return (q * scale16).reshape(R, C)


def fmt_q_row(bits):
    qmax = (1 << (bits - 1)) - 1

    def f(M):
        return _sym_rows(M, qmax), bits + 16.0 / M.shape[1], {}

    return f


def fmt_q_group(bits, group=32):
    qmax = (1 << (bits - 1)) - 1

    def f(M):
        return _sym_groups(M, qmax, group), bits + 16.0 / group, {}

    return f


def fmt_q_center(bits, center="mid", group=None):
    qmax = (1 << (bits - 1)) - 1

    def f(M):
        if center == "mid":
            c = (M.amax(dim=1, keepdim=True) + M.amin(dim=1, keepdim=True)) / 2
        else:
            c = M.mean(dim=1, keepdim=True)
        R = M - c
        if group:
            deq = _sym_groups(R, qmax, group)
            bpe = bits + 16.0 / M.shape[1] + 16.0 / group
        else:
            deq = _sym_rows(R, qmax)
            bpe = bits + 32.0 / M.shape[1]
        return c.half().float() + deq, bpe, {}

    return f


def fmt_q_group_outlier(bits, group=32, threshold=4.0):
    qmax = (1 << (bits - 1)) - 1

    def f(M):
        deq = _sym_groups(M, qmax, group)
        rms = M.pow(2).mean(dim=1).sqrt()
        ratio = M.abs().amax(dim=1) / rms.clamp_min(1e-30)
        keep = ratio > threshold
        deq = torch.where(keep[:, None], M.half().float(), deq)
        frac = float(keep.float().mean())
        bpe = frac * 16.0 + (1.0 - frac) * (bits + 16.0 / group)
        return deq, bpe, {"kept_frac": frac}

    return f


def fmt_fp8(dtype, cname):
    if dtype == torch.float8_e4m3fn:
        fmax = 448.0
    elif dtype == torch.float8_e5m2:
        fmax = 57344.0
    else:
        raise ValueError(dtype)

    def f(M):
        amax = M.abs().amax(dim=1, keepdim=True)
        scale = (amax / fmax).clamp_min(1e-30)
        q = (M / scale).to(dtype).to(torch.float32)
        scale16 = scale.half().float()
        return q * scale16, 8.0 + 16.0 / M.shape[1], {}

    return f


class _Named:
    """Adapt a one-argument format to the (label, matrix) calling convention."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, label, M):
        return self.fn(M)


FORMATS = {
    "f16": fmt_f16,
    "q8_row": fmt_q_row(8),
    "q8_g32": fmt_q_group(8, 32),
    "q6_row": fmt_q_row(6),
    "q6_g32": fmt_q_group(6, 32),
    "q5_row": fmt_q_row(5),
    "q4_row": fmt_q_row(4),
    "q4_g32": fmt_q_group(4, 32),
    "q4_g32_out4": fmt_q_group_outlier(4, 32, 4.0),
    "q4_center_mid": fmt_q_center(4, "mid"),
    "q4_center_mean": fmt_q_center(4, "mean"),
    "q4_center_g32": fmt_q_center(4, "mid", 32),
    "fp8_e4m3_row": fmt_fp8(torch.float8_e4m3fn, "e4m3"),
    "fp8_e5m2_row": fmt_fp8(torch.float8_e5m2, "e5m2"),
}
def _shim(v):
    if isinstance(v, _Named) or v.__code__.co_argcount != 1:
        return v
    return _Named(v)


FORMATS = {k: _shim(v) for k, v in FORMATS.items()}


def fmt_f32(M):
    return M, 32.0, {}


def fmt_mixed(select, base, chosen):
    """Framt a subset with `chosen`, the rest with `base`.

    `select(label)` returns True for the matrices to quantise with `chosen`.
    """

    def f(label, M):
        if select(label):
            return chosen(label, M)
        return base(label, M)

    return f


def _pool(label):
    return label.startswith("pool.w1") or label.startswith("pool.w2")


def _blocks(label):
    return label.startswith("blocks.")


def _big(label):
    return _pool(label) or _blocks(label)


def _rust_f16(label):
    if label == "emb.weight":
        return True
    if label.startswith("pool.w1") or label.startswith("pool.w2"):
        return True
    if label.startswith("blocks.") and any(
        label.endswith(s) for s in (".qkv.weight", ".out.weight", ".mlp.w1.weight", ".mlp.w2.weight", ".mlp.w3.weight")
    ):
        return True
    if label.startswith("slow.") and any(
        label.endswith(s) for s in (".wq.weight", ".wk.weight", ".wv.weight", ".read_proj.weight")
    ):
        return True
    return False


_extra = {"f32": fmt_f32,
          "f16_rust": _shim(fmt_mixed(_rust_f16, _Named(fmt_f32), _Named(fmt_f16)))}
for base_name, base_fn in (("f16", FORMATS["f16"]),):
    for sel_name, sel in (("pool", _pool), ("blocks", _blocks), ("big", _big)):
        for q_name in ("q8_row", "q8_g32", "q4_g32"):
            qfn = FORMATS[q_name]
            _extra["%s_%s_%s" % (q_name, sel_name, "f16rest")] = fmt_mixed(sel, base_fn, qfn)
FORMATS.update({k: _shim(v) for k, v in _extra.items()})


def encode(tokens):
    return b"".join(struct.pack("<H", t) for t in tokens)


def run_logits(dump_path, text):
    env = dict(os.environ)
    env.pop("REBAR_RS_F16", None)
    r = subprocess.run(
        [LOGITS, dump_path, "1"], input=encode(text.encode()), capture_output=True, env=env
    )
    if r.returncode != 0:
        raise RuntimeError("logits failed: %s" % r.stderr.decode()[-300:])
    data = torch.frombuffer(bytearray(r.stdout), dtype=torch.float32)
    if data.numel() % VOCAB:
        raise RuntimeError("logits size not a multiple of vocab")
    return data.reshape(-1, VOCAB)


def error_stats(stats, f16_stats):
    """Global Frobenius ratio and per-matrix row-error ratios vs f16."""
    f16 = {label: (M, Mhat) for label, M, Mhat in f16_stats}
    num = 0.0
    den = 0.0
    per = {}
    for label, M, Mhat in stats:
        Mf = f16[label][1]
        ef = (M - Mf).pow(2).sum().sqrt().item()
        eq = (M - Mhat).pow(2).sum().sqrt().item()
        frow = (M - Mf).pow(2).sum(dim=1).sqrt()
        qrow = (M - Mhat).pow(2).sum(dim=1).sqrt()
        per[label] = {
            "f16_row_med": float(frow.median()),
            "row_med": float(qrow.median()),
            "row_max": float(qrow.max()),
            "ratio_frob": eq / ef if ef > 0 else float("inf"),
            "ratio_row_med": float((qrow / frow.clamp_min(1e-30)).median()),
        }
        num += eq * eq
        den += ef * ef
    return {
        "frob_ratio_vs_f16": (num ** 0.5) / (den ** 0.5) if den > 0 else float("inf"),
        "per_matrix": per,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", default="",
                    help="comma list, default all")
    ap.add_argument("--error-only", action="store_true")
    ap.add_argument("--prompts", default="battery", choices=["battery", "wide"])
    ap.add_argument("--out", default=os.path.join(HERE, "quant_results.json"))
    args = ap.parse_args()

    os.makedirs(TMP, exist_ok=True)
    tensors = parse_dump(DUMP)

    # f16 reference stats
    f16_tensors, f16_bits, f16_params, f16_stats = apply_format(tensors, FORMATS["f16"])
    total_params = sum(
        int(torch.tensor(t["dims"]).prod().item()) for t in tensors
    )
    f16_model_bytes = total_params * 2  # every tensor at 16 bits

    fmt_names = [n for n in FORMATS if not args.formats or n in args.formats.split(",")]
    if args.error_only:
        fmt_names = [n for n in fmt_names if n != "f16"]

    prompts = BATTERY if args.prompts == "battery" else BATTERY + WIDE
    results = {}
    baseline = None
    baseline_path = os.path.join(TMP, "baseline.bin")
    write_dump(baseline_path, tensors)
    if not args.error_only:
        baseline = [run_logits(baseline_path, p) for p in prompts]
        positions = sum(x.shape[0] for x in baseline)
        smallest_margin = float("inf")
        for b in baseline:
            s = b.sort(dim=1, descending=True).values
            margin = (s[:, 0] - s[:, 1]).min().item()
            smallest_margin = min(smallest_margin, margin)
        print("baseline: %d prompts, %d positions, smallest top1-top2 margin %.4f"
              % (len(prompts), positions, smallest_margin), flush=True)
        results["_baseline"] = {"prompts": len(prompts), "positions": positions,
                                "smallest_margin": smallest_margin}

    for name in fmt_names:
        fmt = FORMATS[name]
        qt, bits_tot, params_tot, mstats = apply_format(tensors, fmt)
        model_bytes = (total_params - params_tot) * 2 + bits_tot / 8.0
        err = error_stats(mstats, f16_stats)
        row = {
            "format": name,
            "model_mb": model_bytes / 1e6,
            "f16_model_mb": f16_model_bytes / 1e6,
            "ratio_to_f16": model_bytes / f16_model_bytes,
            "frob_ratio_vs_f16": err["frob_ratio_vs_f16"],
            "per_matrix": err["per_matrix"],
        }
        if not args.error_only:
            path = os.path.join(TMP, "q_%s.bin" % name)
            write_dump(path, qt)
            worst = 0.0
            perpos = []
            flips = 0
            first_flip = None
            for i, p in enumerate(prompts):
                out = run_logits(path, p)
                base = baseline[i]
                if out.shape != base.shape:
                    raise RuntimeError("shape mismatch")
                d = (out - base).abs()
                m = d.amax(dim=1)
                perpos.extend(m.tolist())
                worst = max(worst, float(m.max()))
                fa = base.argmax(dim=1)
                fb = out.argmax(dim=1)
                nf = int((fa != fb).sum())
                if nf and first_flip is None:
                    first_flip = {"prompt": p, "positions": int(nf)}
                flips += nf
            perpos.sort()
            typ = perpos[len(perpos) // 2] if perpos else 0.0
            row.update(
                worst_dlogit=worst,
                typical_dlogit=typ,
                argmax_flips=flips,
                positions=len(perpos),
                first_flip=first_flip,
                estimated_worst_dlogit=0.169 * err["frob_ratio_vs_f16"],
                estimated_typical_dlogit=0.027 * err["frob_ratio_vs_f16"],
            )
            os.remove(path)
        results[name] = row
        print(
            "%-15s %6.2f MB (%4.2fx f16)  err/f16 %8.2fx  %s"
            % (
                name,
                row["model_mb"],
                row["ratio_to_f16"],
                row["frob_ratio_vs_f16"],
                "" if args.error_only else
                "dlogit worst %.3f typ %.3f  flips %d/%d"
                % (row["worst_dlogit"], row["typical_dlogit"],
                   row["argmax_flips"], row["positions"]),
            ),
            flush=True,
        )
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
