"""Export a trained `ModernBert4Head` (`answerdotai/ModernBERT-base`, Apache-2.0)
into the `RBCQ1` binary format (`arch_modernbert=1`) for zero-PyTorch Rust serving
in `decoder-rs/src/cq_encoder.rs`.

Compresses 150M FP32 weights (~600 MiB) down to ~48 MiB (CQ2) or ~61 MiB (CQ3).
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch

from training.export_cq_core import RBCQ_MAGIC, _write_cq, _write_f32
from training.train_modernbert_4head import ModernBert4Head


def export_modernbert_rbcq(
    model: ModernBert4Head,
    out_path: Path,
    body_bits: int = 3,
    emb_bits: int = 4,
) -> int:
    ecfg = model.encoder.config
    header = {
        "arch_modernbert": 1,
        "vocab_size": int(ecfg.vocab_size),
        "d_model": int(ecfg.hidden_size),
        "n_layers": int(ecfg.num_hidden_layers),
        "n_heads": int(ecfg.num_attention_heads),
        "hidden_dim": int(ecfg.intermediate_size),
        "max_seq_len": int(ecfg.max_position_embeddings),
        "rope_theta": float(getattr(ecfg, "global_rope_theta", 160000.0)),
        "local_rope_theta": float(getattr(ecfg, "local_rope_theta", 10000.0)),
        "local_window": int(getattr(ecfg, "local_attention", 128)),
        "global_every": int(getattr(ecfg, "global_attn_every_n_layers", 3)),
        "body_bits": int(body_bits),
        "emb_bits": int(emb_bits),
        "nli_temperature": float(model.nli_temperature.item()),
        "abstain_temperature": float(model.abstain_temperature.item()),
        "abstain_threshold": float(model.abstain_threshold.item()),
        "tool_logit_scale": float(model.tool_logit_scale.item()),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(RBCQ_MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)

        # 1. Embeddings (CQ4) + embed LayerNorm (F32)
        _write_cq(fh, model.encoder.embeddings.tok_embeddings.weight, emb_bits)
        _write_f32(fh, model.encoder.embeddings.norm.weight)

        # 2. 22 ModernBERT layers
        ones = torch.ones(ecfg.hidden_size, dtype=torch.float32)
        for idx, layer in enumerate(model.encoder.layers):
            if idx == 0 or not hasattr(layer.attn_norm, "weight"):
                _write_f32(fh, ones)
            else:
                _write_f32(fh, layer.attn_norm.weight)
            _write_cq(fh, layer.attn.Wqkv.weight, body_bits)
            _write_cq(fh, layer.attn.Wo.weight, body_bits)
            _write_f32(fh, layer.mlp_norm.weight)
            _write_cq(fh, layer.mlp.Wi.weight, body_bits)
            _write_cq(fh, layer.mlp.Wo.weight, body_bits)

        # 3. Final LayerNorm + attention pool
        _write_f32(fh, model.encoder.final_norm.weight)
        _write_f32(fh, model.pool_gate.weight)

        # 4. Rerank head
        _write_f32(fh, model.rerank_head[0].weight)
        _write_f32(fh, model.rerank_head[0].bias)
        _write_f32(fh, model.rerank_head[2].weight)
        _write_f32(fh, model.rerank_head[2].bias)

        # 5. Span head
        _write_f32(fh, model.span_start_end.weight)
        _write_f32(fh, model.span_start_end.bias)
        _write_f32(fh, model.span_answerable.weight)
        _write_f32(fh, model.span_answerable.bias)

        # 6. Tool projection head
        _write_f32(fh, model.tool_proj.weight)

        # 7. NLI head
        _write_f32(fh, model.nli_head[0].weight)
        _write_f32(fh, model.nli_head[0].bias)
        _write_f32(fh, model.nli_head[2].weight)
        _write_f32(fh, model.nli_head[2].bias)

    return out_path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=".cache/modernbert-base")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--body-bits", type=int, default=3, choices=[2, 3, 4])
    ap.add_argument("--emb-bits", type=int, default=4, choices=[2, 3, 4])
    args = ap.parse_args()

    model = ModernBert4Head(args.backbone, grad_ckpt=False).eval()
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    nbytes = export_modernbert_rbcq(model, args.out, body_bits=args.body_bits, emb_bits=args.emb_bits)
    print(f"Exported {args.out} ({nbytes / (1024 * 1024):.2f} MiB, body=CQ{args.body_bits}, emb=CQ{args.emb_bits})")


if __name__ == "__main__":
    main()
