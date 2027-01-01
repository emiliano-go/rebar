"""Tests for H100 350M trainer tokenization, pre-flight data guard, and 2-row overfit."""
from __future__ import annotations

import json
import pathlib
import time

import pytest
import torch
import torch.nn.functional as F

from deploy.h100_train_350m import (
    GraphBoundWriter350M,
    detokenize_ids,
    greedy_decode,
    load_vocab,
    preflight_check,
    row_to_turn_graph_and_seq,
    tokenize_text,
)
from organ.graph.jepa_writer import GraphJEPAEncoder, project_turn_graph

VOCAB_PATH = pathlib.Path("/home/eclipse/Documents/GitHub/rebar/models/writer/fixed_vocab.json")
DATA_FULL_DIR = pathlib.Path("/data/writer_full")


def _load_real_rows(max_per_shard: int = 25, max_shards: int = 4) -> list[dict]:
    rows: list[dict] = []
    if not DATA_FULL_DIR.exists():
        pytest.skip(f"{DATA_FULL_DIR} not found")
    for p in sorted(DATA_FULL_DIR.glob("*.jsonl"))[:max_shards]:
        with p.open() as f:
            for i, line in enumerate(f):
                if i >= max_per_shard:
                    break
                if line.strip():
                    rows.append(json.loads(line))
    assert rows, f"No rows loaded from {DATA_FULL_DIR}"
    return rows


def test_tokenize_real_rows_no_ans_and_low_unk() -> None:
    vocab = load_vocab(VOCAB_PATH)
    id_to_token = {v: k for k, v in vocab.items()}
    ans_id = vocab.get("<ans>", 16)
    unk_id = vocab.get("<unk>", 1)

    rows = _load_real_rows(max_per_shard=25, max_shards=4)
    tot, unk, unk_rate = preflight_check(rows, vocab, max_rows=100, max_unk_rate=0.01)
    assert tot > 0
    assert unk_rate < 0.01

    for row in rows[:100]:
        target = row.get("target", "")
        if isinstance(target, str) and target.strip():
            ids = tokenize_text(target, vocab)
            assert len(ids) > 0
            assert ans_id not in ids
            assert sum(1 for x in ids if x == unk_id) / len(ids) < 0.01
            roundtrip = detokenize_ids(ids, id_to_token)
            assert roundtrip.strip() != ""


def test_preflight_guard_rejects_ans_and_high_unk() -> None:
    vocab = load_vocab(VOCAB_PATH)
    ans_id = vocab.get("<ans>", 16)

    with pytest.raises(RuntimeError, match="<ans>"):
        preflight_check([{"mode": "ANSWER", "target_tokens": [ans_id]}], vocab)

    with pytest.raises(RuntimeError, match="unknown-token rate"):
        preflight_check([{"mode": "ANSWER", "target": "\u2603\u2604\u2605\u2606"}], vocab, max_unk_rate=0.01)


def test_tiny_writer_overfits_two_real_rows_exact_greedy_decode() -> None:
    vocab = load_vocab(VOCAB_PATH)
    id_to_token = {v: k for k, v in vocab.items()}
    rows = _load_real_rows(max_per_shard=50, max_shards=4)

    # Pick 1 real ANSWER (QA) row with a multi-token non-abstain word target and 1 real CODE row
    qa_row = next(
        r
        for r in rows
        if str(r.get("mode", "")).upper() == "ANSWER"
        and isinstance(r.get("target"), str)
        and r["target"] != "<ABSTAIN>"
        and any(c.isalpha() for c in r["target"])
        and len(tokenize_text(r["target"], vocab)) >= 3
    )
    code_row_raw = next(
        r
        for r in rows
        if str(r.get("mode", "")).upper() == "CODE"
        and isinstance(r.get("target"), str)
        and len(tokenize_text(r["target"], vocab)) >= 6
    )
    # Keep the CODE target concise (~16 tokens) so CPU overfit stays well under 5 seconds
    code_row = dict(code_row_raw)
    code_row["target"] = code_row_raw["target"][:80]

    train_rows = [qa_row, code_row]

    torch.manual_seed(42)
    device = torch.device("cpu")
    enc = GraphJEPAEncoder(d_hidden=128, d_out=128, n_rounds=2).to(device)
    writer = GraphBoundWriter350M(
        n_layers=2, d_model=128, n_q=4, n_kv=2, d_ff=256
    ).to(device)
    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(writer.parameters()), lr=3e-3, weight_decay=0.0
    )

    t0 = time.perf_counter()
    prepared = []
    for r in train_rows:
        tg, seq, pref_len = row_to_turn_graph_and_seq(r, vocab)
        pg = project_turn_graph(tg, device=device)
        prepared.append((pg, seq, pref_len))

    enc.train()
    writer.train()
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        for pg, seq, pref_len in prepared:
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[pref_len:], dtype=torch.long, device=device)
            z = enc(pg)
            logits = writer(inp, z, pg.live_mask)[0, pref_len - 1 :]
            total_loss = total_loss + F.cross_entropy(logits, tgt)
        (total_loss / len(prepared)).backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Overfit took too long: {elapsed:.2f}s"

    for idx, r in enumerate(train_rows):
        tgt_ids, pred_ids, tg = greedy_decode(enc, writer, r, vocab, device, max_new_tokens=64)
        tgt_str = detokenize_ids(tgt_ids, id_to_token, tg)
        pred_str = detokenize_ids(pred_ids, id_to_token, tg)
        print(f"[{idx}] ({r.get('mode')}) TARGET: {tgt_str}")
        print(f"[{idx}] ({r.get('mode')}) PRED:   {pred_str}")
        assert pred_ids == tgt_ids, f"Row {idx} token IDs mismatch:\nTARGET: {tgt_ids}\nPRED:   {pred_ids}"
        assert pred_str == tgt_str, f"Row {idx} string mismatch:\nTARGET: {tgt_str}\nPRED:   {pred_str}"
