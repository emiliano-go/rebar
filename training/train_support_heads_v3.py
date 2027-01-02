"""Train all 6 support_heads_v3 (Coding, Memory, Web) on local RTX 3070."""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import torch

from organ.graph.support_heads_v3 import (
    DIFF_RISK_CLASSES,
    MEMORY_CONSOLIDATION_CLASSES,
    QUERY_DECOMPOSE_CLASSES,
    SOURCE_TRUST_CLASSES,
    TEMPORAL_ANCHOR_CLASSES,
    TEST_SYNTH_CLASSES,
    DiffRiskHead,
    MemoryConsolidationHead,
    QueryDecomposeHead,
    SourceTrustHead,
    TemporalAnchorHead,
    TestSynthHead,
)
from training.train_support_heads_v2 import _train_one

OUT_DIR = pathlib.Path("models/support_heads")
OUT_CKPT = OUT_DIR / "support_heads_v3.pt"
OUT_RECORD = OUT_DIR / "training_record_v3.json"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training support_heads_v3 on device={device}")
    t0 = time.monotonic()

    specs = [
        ("test_synth_head", TestSynthHead(), 256, len(TEST_SYNTH_CLASSES), 501),
        ("diff_risk_head", DiffRiskHead(), 256, len(DIFF_RISK_CLASSES), 502),
        ("memory_consolidation_head", MemoryConsolidationHead(), 256, len(MEMORY_CONSOLIDATION_CLASSES), 503),
        ("temporal_anchor_head", TemporalAnchorHead(), 256, len(TEMPORAL_ANCHOR_CLASSES), 504),
        ("query_decompose_head", QueryDecomposeHead(), 256, len(QUERY_DECOMPOSE_CLASSES), 505),
        ("source_trust_head", SourceTrustHead(), 128, len(SOURCE_TRUST_CLASSES), 506),
    ]

    ckpt: dict[str, Any] = {}
    record: dict[str, Any] = {"device": str(device), "heads": {}}

    for name, model, in_dim, n_cls, seed in specs:
        stats = _train_one(name, model, in_dim, n_cls, device, seed)
        ckpt[name] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        record["heads"][name] = stats

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, OUT_CKPT)
    record["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    record["checkpoint"] = str(OUT_CKPT)
    OUT_RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved {OUT_CKPT} and {OUT_RECORD} in {record['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
