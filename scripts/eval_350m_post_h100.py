"""Post-H100 evaluation launchpad for the 350M Graph-Bound Writer + Graph-JEPA Encoder.

Loads a finished 350M checkpoint (``latest.pt`` or ``writer_350m_cq3.rbcq`` + manifest),
measures CPU decode throughput (tok/s) and peak RAM (RSS MiB), runs grounded QA +
revert-masking + abstention checks, and runs a FastAPI ``CodeEngram`` coding test.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import resource
import struct
import sys
import time
from typing import Any

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from organ.graph.code_engram import CodeEngram
from organ.graph.jepa_writer import (
    ABSTAIN_ID,
    BOS_ID,
    EOS_ID,
    MODE_ANSWER,
    MODE_CODE,
    V_FIXED,
    GraphJEPAEncoder,
    project_turn_graph,
    render_tokens,
)
from organ.graph.turn_graph import TurnGraph
from training.writer.export_rbcq import (
    CB_3_UNIT,
    CB_4_UNIT,
    CQ_GROUP_SIZE,
    INV_SQRT_128,
    fwht_128_batch,
)
from training.writer.train_350m_writer import GraphBoundWriter350M, load_vocab


def _peak_rss_mib() -> float:
    """Return peak resident set size of the current process in MiB (Linux ru_maxrss is KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _unpack_3bit(raw: bytes, n_groups: int) -> np.ndarray:
    """Unpack 48-byte CQ3 groups back into uint8 indices of shape (n_groups, 128)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_groups * (CQ_GROUP_SIZE // 8), 3).astype(np.uint32)
    b0, b1, b2 = arr[:, 0], arr[:, 1], arr[:, 2]
    i0 = b0 & 0x7
    i1 = (b0 >> 3) & 0x7
    i2 = ((b0 >> 6) & 0x3) | ((b1 & 0x1) << 2)
    i3 = (b1 >> 1) & 0x7
    i4 = (b1 >> 4) & 0x7
    i5 = ((b1 >> 7) & 0x1) | ((b2 & 0x3) << 1)
    i6 = (b2 >> 2) & 0x7
    i7 = (b2 >> 5) & 0x7
    return np.stack([i0, i1, i2, i3, i4, i5, i6, i7], axis=-1).reshape(n_groups, CQ_GROUP_SIZE).astype(np.uint8)


def _unpack_4bit(raw: bytes, n_groups: int) -> np.ndarray:
    """Unpack 64-byte CQ4 groups back into uint8 indices of shape (n_groups, 128)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_groups * (CQ_GROUP_SIZE // 2))
    lo = arr & 0xF
    hi = (arr >> 4) & 0xF
    return np.stack([lo, hi], axis=-1).reshape(n_groups, CQ_GROUP_SIZE).astype(np.uint8)


def _dequantize_cq(raw: bytes, shape: list[int], bits: int, groups_per_row: int) -> np.ndarray:
    """Dequantize a CQ3 or CQ4 2D tensor back to float32."""
    rows, cols = int(shape[0]), int(shape[1])
    norms_bytes = groups_per_row * 2
    idx_bytes = groups_per_row * (48 if bits == 3 else 64)
    row_stride = norms_bytes + idx_bytes
    cb = (CB_3_UNIT if bits == 3 else CB_4_UNIT) * INV_SQRT_128

    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        base = r * row_stride
        norms = np.frombuffer(raw[base : base + norms_bytes], dtype=np.float16).astype(np.float32)
        packed = raw[base + norms_bytes : base + row_stride]
        idx = _unpack_3bit(packed, groups_per_row) if bits == 3 else _unpack_4bit(packed, groups_per_row)
        rot = cb[idx]
        # Normalized FWHT is an involution (H * H = I).
        unit = fwht_128_batch(rot)
        deq = (unit * norms[:, None]).reshape(-1)
        out[r] = deq[:cols]
    return out


def load_350m_checkpoint(
    ckpt_path: pathlib.Path,
    device: torch.device,
    manifest_path: pathlib.Path | None = None,
) -> tuple[GraphJEPAEncoder, GraphBoundWriter350M, dict[str, Any]]:
    """Load `GraphJEPAEncoder` and `GraphBoundWriter350M` from `.pt` or `.rbcq`."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    enc = GraphJEPAEncoder(d_out=1024, n_rounds=2).to(device)
    writer = GraphBoundWriter350M(use_ckpt=False).to(device)
    meta: dict[str, Any] = {"checkpoint": str(ckpt_path), "format": ckpt_path.suffix.lstrip(".")}

    if ckpt_path.suffix == ".rbcq":
        mpath = manifest_path or ckpt_path.with_suffix(".manifest.json")
        if not mpath.exists():
            raise FileNotFoundError(f"RBCQ manifest not found: {mpath}")
        manifest = json.loads(mpath.read_text())
        raw_bin = ckpt_path.read_bytes()
        magic, version, bits = struct.unpack("<4sII", raw_bin[:12])
        if magic != b"RBCQ" or version != 1:
            raise ValueError(f"Invalid RBCQ header: magic={magic!r}, version={version}")
        enc_sd: dict[str, torch.Tensor] = {}
        writer_sd: dict[str, torch.Tensor] = {}
        for t in manifest["tensors"]:
            chunk = raw_bin[t["offset"] : t["offset"] + t["nbytes"]]
            dtype = t["dtype"]
            if dtype in ("cq3", "cq4"):
                arr = _dequantize_cq(chunk, t["shape"], int(dtype[2:]), int(t["groups_per_row"]))
            elif dtype == "f16":
                arr = np.frombuffer(chunk, dtype=np.float16).reshape(t["shape"]).astype(np.float32)
            else:
                raise ValueError(f"Unsupported tensor dtype in RBCQ manifest: {dtype}")
            tensor = torch.from_numpy(arr.copy())
            full_name: str = t["name"]
            if full_name.startswith("enc."):
                enc_sd[full_name[len("enc.") :]] = tensor
            elif full_name.startswith("writer."):
                writer_sd[full_name[len("writer.") :]] = tensor
        enc.load_state_dict(enc_sd, strict=True)
        writer.load_state_dict(writer_sd, strict=True)
        meta["step"] = int(manifest.get("step", 0))
        meta["bits"] = int(bits)
        meta["file_mib"] = round(ckpt_path.stat().st_size / (1024**2), 2)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        enc.load_state_dict(ckpt["enc"], strict=True)
        writer.load_state_dict(ckpt["writer"], strict=True)
        meta["step"] = int(ckpt.get("step", 0))
        meta["file_mib"] = round(ckpt_path.stat().st_size / (1024**2), 2)

    enc.eval()
    writer.eval()
    return enc, writer, meta


@torch.no_grad()
def greedy_decode(
    enc: GraphJEPAEncoder,
    writer: GraphBoundWriter350M,
    graph: TurnGraph,
    mode_tok: int,
    device: torch.device,
    max_new_tokens: int = 32,
) -> tuple[list[int], torch.Tensor, float]:
    """Greedy decode from a TurnGraph, returning (generated_ids, first_step_logits, elapsed_s)."""
    proj = project_turn_graph(graph, device)
    z_graph = enc(proj)
    live_mask = proj.live_mask
    n_nodes = z_graph.size(0)
    seq = [V_FIXED + i for i in range(n_nodes)] + [BOS_ID, mode_tok]

    generated: list[int] = []
    first_logits: torch.Tensor | None = None
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        ids = torch.tensor([seq], dtype=torch.long, device=device)
        logits = writer(ids, z_graph, live_mask=live_mask)[0, -1]
        if first_logits is None:
            first_logits = logits.detach().cpu()
        nxt = int(logits.argmax().item())
        generated.append(nxt)
        seq.append(nxt)
        if nxt == EOS_ID:
            break
    elapsed = time.perf_counter() - t0
    assert first_logits is not None
    return generated, first_logits, elapsed


def benchmark_cpu_throughput(
    enc: GraphJEPAEncoder,
    writer: GraphBoundWriter350M,
    device: torch.device,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Measure decode tok/s and peak RSS MiB."""
    g = TurnGraph()
    req = g.request("What is the quarterly revenue for Q3?")
    ev = g.add("evidence", {"surface": "Q3 revenue report", "role_tokens": ["revenue", "q3"]}, "docs", for_=req)
    g.add("value", {"surface": "$42.5M", "role_tokens": ["amount", "revenue"]}, "docs", parents=(ev,))

    gen, _, elapsed = greedy_decode(enc, writer, g, MODE_ANSWER, device, max_new_tokens=max_new_tokens)
    tok_s = len(gen) / max(elapsed, 1e-9)
    return {
        "device": str(device),
        "tokens_generated": len(gen),
        "elapsed_s": round(elapsed, 4),
        "tok_per_s": round(tok_s, 2),
        "peak_rss_mib": round(_peak_rss_mib(), 2),
    }


def run_grounded_qa_revert_abstain(
    enc: GraphJEPAEncoder,
    writer: GraphBoundWriter350M,
    device: torch.device,
    id_to_tok: dict[int, str],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run grounded QA, reverted-node masking, and abstention checks."""
    # 1. Grounded QA
    g_qa = TurnGraph()
    req = g_qa.request("What is the server port?")
    ev = g_qa.add("evidence", {"surface": "config.yaml", "role_tokens": ["config", "server"]}, "docs", for_=req)
    val = g_qa.add("value", {"surface": "8080", "role_tokens": ["port", "number"]}, "docs", parents=(ev,))
    qa_ids, _, _ = greedy_decode(enc, writer, g_qa, MODE_ANSWER, device, max_new_tokens=max_new_tokens)
    qa_text = render_tokens(qa_ids, project_turn_graph(g_qa, device="cpu"), id_to_tok)
    cited_val = (V_FIXED + list(g_qa.nodes(live_only=False).keys()).index(val)) in qa_ids

    # 2. Revert check: revert `val` and verify it is strictly masked out of graph logits
    g_qa.revert(val, reason="stale config")
    val_idx = list(g_qa.nodes(live_only=False).keys()).index(val)
    rev_ids, rev_first_logits, _ = greedy_decode(enc, writer, g_qa, MODE_ANSWER, device, max_new_tokens=max_new_tokens)
    reverted_logit = float(rev_first_logits[V_FIXED + val_idx].item())
    reverted_never_selected = (V_FIXED + val_idx) not in rev_ids and reverted_logit <= -9999.0

    # 3. Abstain check: graph with only a miss node
    g_abs = TurnGraph()
    req_abs = g_abs.request("What is the CEO's private phone number?")
    g_abs.add("miss", {"surface": "no record found", "role_tokens": ["missing", "none"]}, "docs", for_=req_abs)
    abs_ids, abs_first_logits, _ = greedy_decode(enc, writer, g_abs, MODE_ANSWER, device, max_new_tokens=max_new_tokens)
    abstain_prob = float(torch.softmax(abs_first_logits, dim=-1)[ABSTAIN_ID].item())
    abstained = ABSTAIN_ID in abs_ids

    return {
        "grounded_qa": {
            "tokens": len(qa_ids),
            "cited_value_node": cited_val,
            "preview": qa_text[:160],
        },
        "revert_masking": {
            "passed": reverted_never_selected,
            "reverted_node_logit": round(reverted_logit, 2),
        },
        "abstain": {
            "abstained": abstained,
            "abstain_prob_step0": round(abstain_prob, 4),
            "tokens": len(abs_ids),
        },
    }


_FASTAPI_STUB = """
class FastAPI:
    '''FastAPI application instance.'''
    def __init__(self, title: str = "FastAPI") -> None: ...
    def get(self, path: str, response_model: object = None): ...
    def post(self, path: str, status_code: int = 200): ...

class HTTPException(Exception):
    '''HTTP error response.'''
    def __init__(self, status_code: int, detail: str = "") -> None: ...

class BaseModel:
    '''Pydantic schema base model.'''
    pass
"""


def run_fastapi_code_engram_test(
    enc: GraphJEPAEncoder,
    writer: GraphBoundWriter350M,
    device: torch.device,
    id_to_tok: dict[int, str],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run a FastAPI CodeEngram indexing + TurnGraph injection + MODE_CODE decode test."""
    engram = CodeEngram()
    indexed = engram.index_source(_FASTAPI_STUB, filename="fastapi_stub.py", language="python")

    g = TurnGraph()
    spec = "Build a FastAPI backend with GET /books and POST /books using BaseModel and HTTPException."
    g.request(spec)
    req_id = g.add("request", {"text": spec}, move="eval")
    injected = engram.inject_for_spec(spec, g, req_id=req_id, top_k_per_unit=6)

    code_ids, _, elapsed = greedy_decode(enc, writer, g, MODE_CODE, device, max_new_tokens=max_new_tokens)
    code_text = render_tokens(code_ids, g, id_to_tok)
    return {
        "indexed_symbols": indexed,
        "injected_nodes": len(injected),
        "audit_events": len(engram.audit_log),
        "tokens_generated": len(code_ids),
        "elapsed_s": round(elapsed, 4),
        "preview": code_text[:200],
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Post-H100 evaluation launchpad for Rebar 350M Graph-Bound Writer (.pt or .rbcq)."
    )
    ap.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("models/writer_350m/latest.pt"),
        help="Path to finished 350M checkpoint (.pt or .rbcq).",
    )
    ap.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=None,
        help="Optional .manifest.json path when loading a .rbcq checkpoint.",
    )
    ap.add_argument(
        "--vocab",
        type=pathlib.Path,
        default=pathlib.Path("models/writer/fixed_vocab.json"),
        help="Path to fixed_vocab.json.",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Evaluation device (default: cpu).")
    ap.add_argument("--max-new-tokens", type=int, default=32, help="Max tokens per decode test.")
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional path to write JSON results.")
    args = ap.parse_args()

    device = torch.device(args.device)
    vocab = load_vocab(args.vocab) if args.vocab.exists() else {}
    id_to_tok = {v: k for k, v in vocab.items()}

    enc, writer, ckpt_meta = load_350m_checkpoint(args.checkpoint, device, manifest_path=args.manifest)
    report: dict[str, Any] = {
        "checkpoint": ckpt_meta,
        "throughput": benchmark_cpu_throughput(enc, writer, device, args.max_new_tokens),
        "grounding": run_grounded_qa_revert_abstain(enc, writer, device, id_to_tok, args.max_new_tokens),
        "fastapi_code_engram": run_fastapi_code_engram_test(enc, writer, device, id_to_tok, args.max_new_tokens),
    }

    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    assert report["grounding"]["revert_masking"]["passed"], "Revert masking invariant failed!"


if __name__ == "__main__":
    main()
