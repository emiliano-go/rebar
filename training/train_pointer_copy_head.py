"""Train and evaluate PointerCopyGenHead on top of frozen ModernBERT-base (RTX 3070).

Builds a 16,000-train / 500-val grounded realization dataset from local
data/open_real_80k covering 4 grounded generation tasks:
  1. Concise grounded answer ([TASK: ANSWER])
  2. Yes/No grounded verification ([TASK: VERIFY])
  3. Plain-English / ELI5 simplification ([TASK: ELI5])
  4. Brief email/note framing ([TASK: NOTE])
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from model.pointer_copy_gen_head import (
    AllowedNumTrie,
    NUM_SPAN_RE,
    PointerCopyConfig,
    PointerCopyGenHead,
    VocabNumericIndex,
)

ROOT = Path(os.environ.get("REBAR_ROOT") or Path(__file__).resolve().parents[1])
CACHE_DIR = ROOT / ".cache" / "modernbert-base"
MODERNBERT_4HEAD_CKPT = ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"
DATA_TRAIN = ROOT / "data" / "open_real_80k" / "train.jsonl"
DATA_VAL = ROOT / "data" / "open_real_80k" / "val.jsonl"
CKPT_DIR = ROOT / "models" / "pointer_copy_gen_head"
CKPT_PATH = CKPT_DIR / "pointer_copy_head_v2.pt"

GLUE_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "that", "this", "it",
    "to", "of", "in", "on", "for", "with", "as", "by", "at", "from",
    "according", "based", "passage", "evidence", "text", "source", "states",
    "answer", "yes", "no", "hi", "quick", "note", "simply", "put", "simple",
    "terms", "key", "fact", "here", "confirms", "contradicts", "stating",
    "—", "-", ":", ".", ",",
}
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _crop_context(context: str, char_start: int, char_end: int, max_chars: int = 420) -> str:
    if len(context) <= max_chars:
        return context.strip()
    center = (char_start + char_end) // 2
    half = max_chars // 2
    start = max(0, center - half)
    end = min(len(context), start + max_chars)
    start = max(0, end - max_chars)
    snippet = context[start:end].strip()
    return snippet


def _clean_sentence(s: str, max_chars: int = 140) -> str:
    s = " ".join(s.strip().split())
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "."
    if s and s[-1] not in ".!?":
        s = s + "."
    return s


def build_grounded_pairs(
    jsonl_path: Path,
    n_answer: int,
    n_verify: int,
    n_eli5: int,
    n_note: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    spans = []
    nlis = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r.get("task")
            if t == "span" and r.get("is_answerable") == 1 and r.get("answer"):
                ans = r["answer"].strip()
                if 1 <= len(ans) <= 60:
                    spans.append(r)
            elif t == "nli" and r.get("label") in (0, 1):
                nlis.append(r)

    rng.shuffle(spans)
    rng.shuffle(nlis)

    pairs: list[dict[str, str]] = []

    # 1. Concise grounded answer
    for r in spans[:n_answer]:
        ctx = _crop_context(r["context"], r.get("char_start", 0), r.get("char_end", 0))
        ans = r["answer"].strip()
        src = f"[TASK: ANSWER] Question: {r['query'].strip()} Verified: {ans} Evidence: {ctx}"
        tgt = f"According to the evidence, the answer is {ans}."
        pairs.append({"task": "answer", "src": src, "tgt": tgt, "answer": ans, "evidence": ctx})

    # 2. Yes/No grounded verification
    for r in nlis[:n_verify]:
        ev = _clean_sentence(r["evidence"], max_chars=140)
        cl = r["claim"].strip()
        verdict = "Yes" if r["label"] == 0 else "No"
        src = f"[TASK: VERIFY] Claim: {cl} Verified: {verdict} — {ev} Evidence: {ev}"
        if r["label"] == 0:
            tgt = f"Yes — the evidence confirms: {ev}"
        else:
            tgt = f"No — the evidence contradicts this: {ev}"
        pairs.append({"task": "verify", "src": src, "tgt": tgt, "answer": ev, "evidence": ev})

    # 3. Plain-English / ELI5 simplification
    offset = n_answer
    for r in spans[offset : offset + n_eli5]:
        ctx = _crop_context(r["context"], r.get("char_start", 0), r.get("char_end", 0))
        ans = r["answer"].strip()
        src = f"[TASK: ELI5] Question: {r['query'].strip()} Verified: {ans} Evidence: {ctx}"
        tgt = f"In simple terms, the key fact is {ans}."
        pairs.append({"task": "eli5", "src": src, "tgt": tgt, "answer": ans, "evidence": ctx})

    # 4. Brief email/note framing
    offset = n_answer + n_eli5
    for r in spans[offset : offset + n_note]:
        ctx = _crop_context(r["context"], r.get("char_start", 0), r.get("char_end", 0))
        ans = r["answer"].strip()
        src = f"[TASK: NOTE] Question: {r['query'].strip()} Verified: {ans} Evidence: {ctx}"
        tgt = f"Hi — quick note: according to the source, it is {ans}."
        pairs.append({"task": "note", "src": src, "tgt": tgt, "answer": ans, "evidence": ctx})

    rng.shuffle(pairs)
    return pairs


class GroundedDataset(Dataset):
    def __init__(
        self,
        pairs: list[dict[str, str]],
        tokenizer,
        max_src_len: int = 160,
        max_tgt_len: int = 48,
    ) -> None:
        self.pairs = pairs
        self.tok = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.bos = tokenizer.cls_token_id
        self.eos = tokenizer.sep_token_id
        self.pad = tokenizer.pad_token_id

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        item = self.pairs[idx]
        src_ids = self.tok.encode(item["src"], add_special_tokens=True, truncation=True, max_length=self.max_src_len)
        tgt_core = self.tok.encode(item["tgt"], add_special_tokens=False, truncation=True, max_length=self.max_tgt_len - 1)
        dec_in = [self.bos] + tgt_core
        labels = tgt_core + [self.eos]
        return {"src_ids": src_ids, "dec_in": dec_in, "labels": labels}


def make_collate_fn(pad_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_s = max(len(b["src_ids"]) for b in batch)
        max_t = max(len(b["dec_in"]) for b in batch)
        B = len(batch)

        src_ids = torch.full((B, max_s), pad_id, dtype=torch.long)
        src_mask = torch.zeros((B, max_s), dtype=torch.long)
        dec_in = torch.full((B, max_t), pad_id, dtype=torch.long)
        labels = torch.full((B, max_t), -100, dtype=torch.long)

        for i, b in enumerate(batch):
            s = len(b["src_ids"])
            t = len(b["dec_in"])
            src_ids[i, :s] = torch.tensor(b["src_ids"], dtype=torch.long)
            src_mask[i, :s] = 1
            dec_in[i, :t] = torch.tensor(b["dec_in"], dtype=torch.long)
            labels[i, :t] = torch.tensor(b["labels"], dtype=torch.long)

        return {
            "src_ids": src_ids,
            "src_mask": src_mask,
            "dec_in": dec_in,
            "labels": labels,
        }

    return collate


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    tokenizer = AutoTokenizer.from_pretrained(str(CACHE_DIR))
    encoder = AutoModel.from_pretrained(
        str(CACHE_DIR),
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if MODERNBERT_4HEAD_CKPT.exists():
        ck = torch.load(str(MODERNBERT_4HEAD_CKPT), map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
        print(
            f"Loaded fine-tuned encoder from {MODERNBERT_4HEAD_CKPT.name} "
            f"(keys={len(enc_sd)}, missing={len(missing)}, unexpected={len(unexpected)})"
        )
    else:
        print(f"Using base encoder from {CACHE_DIR}")
    encoder = encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    cfg = PointerCopyConfig(
        vocab_size=len(tokenizer),
        enc_dim=encoder.config.hidden_size,
        d_model=384,
        d_emb=128,
        n_layers=3,
        n_heads=6,
        d_ff=1024,
        dropout=0.05,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    head = PointerCopyGenHead(cfg).to(device)
    est = head.cq_footprint_estimate()
    print(
        f"PointerCopyGenHead: total_params={est['total_params']:,} "
        f"(emb={est['emb_params']:,}, body={est['body_params']:,}) | "
        f"CQ4+CQ3 projected={est['total_mib']:.2f} MiB"
    )

    print("Building grounded realization dataset...")
    train_pairs = build_grounded_pairs(DATA_TRAIN, n_answer=6000, n_verify=4000, n_eli5=3000, n_note=3000, seed=42)
    val_pairs = build_grounded_pairs(DATA_VAL, n_answer=175, n_verify=125, n_eli5=100, n_note=100, seed=123)
    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    train_ds = GroundedDataset(train_pairs, tokenizer)
    val_ds = GroundedDataset(val_pairs, tokenizer)
    collate = make_collate_fn(tokenizer.pad_token_id)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

    epochs = 3
    grad_accum = 4
    total_steps = (len(train_loader) // grad_accum) * epochs
    optimizer = torch.optim.AdamW(head.parameters(), lr=1.2e-3, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        warmup = 40
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    global_step = 0
    for ep in range(1, epochs + 1):
        head.train()
        ep_loss = 0.0
        ep_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, 1):
            src_ids = batch["src_ids"].to(device, non_blocking=True)
            src_mask = batch["src_mask"].to(device, non_blocking=True)
            dec_in = batch["dec_in"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                enc_hidden = encoder(input_ids=src_ids, attention_mask=src_mask).last_hidden_state

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = head(
                    enc_hidden=enc_hidden,
                    src_input_ids=src_ids,
                    dec_input_ids=dec_in,
                    src_attention_mask=src_mask,
                    labels=labels,
                )
                loss = out["loss"] / grad_accum

            loss.backward()
            ep_loss += loss.item() * grad_accum

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        # Validation
        head.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].to(device, non_blocking=True)
                src_mask = batch["src_mask"].to(device, non_blocking=True)
                dec_in = batch["dec_in"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    enc_hidden = encoder(input_ids=src_ids, attention_mask=src_mask).last_hidden_state
                    out = head(
                        enc_hidden=enc_hidden,
                        src_input_ids=src_ids,
                        dec_input_ids=dec_in,
                        src_attention_mask=src_mask,
                        labels=labels,
                    )
                val_loss += out["loss"].item()

        avg_tr = ep_loss / len(train_loader)
        avg_va = val_loss / len(val_loader)
        print(
            f"Epoch {ep}/{epochs} ({time.time() - ep_start:.1f}s) | "
            f"train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | val_ppl={math.exp(min(avg_va, 20.0)):.2f}"
        )

    # Save checkpoint
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": head.state_dict()}, CKPT_PATH)
    print(f"Saved checkpoint to {CKPT_PATH} (train wall time: {time.time() - t0:.1f}s)")

    # --- Evaluation ---
    print("\n=== EVALUATION (v2) ===")
    vocab_num_idx = VocabNumericIndex.from_tokenizer(tokenizer)

    # 1. p_copy analysis on val set (verified span tokens vs glue words)
    p_copy_verified = []
    p_copy_glue = []
    head.eval()
    with torch.no_grad():
        for item in val_pairs[:200]:
            enc_in = tokenizer(item["src"], return_tensors="pt", truncation=True, max_length=160).to(device)
            tgt_core = tokenizer.encode(item["tgt"], add_special_tokens=False, truncation=True, max_length=47)
            dec_in = torch.tensor([[tokenizer.cls_token_id] + tgt_core], dtype=torch.long, device=device)
            labels_list = tgt_core + [tokenizer.sep_token_id]
            ver_ids = set(tokenizer.encode(item["answer"], add_special_tokens=False))
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                enc_hidden = encoder(input_ids=enc_in["input_ids"], attention_mask=enc_in["attention_mask"]).last_hidden_state
                out = head(
                    enc_hidden=enc_hidden,
                    src_input_ids=enc_in["input_ids"],
                    dec_input_ids=dec_in,
                    src_attention_mask=enc_in["attention_mask"],
                )
            pc = out["p_copy"][0, :, 0].cpu().tolist()
            for t, tid in enumerate(labels_list):
                if tid == tokenizer.sep_token_id:
                    continue
                piece = tokenizer.decode([tid], skip_special_tokens=True).strip()
                if not piece:
                    continue
                if tid in ver_ids and piece.lower() not in GLUE_WORDS:
                    p_copy_verified.append(pc[t])
                elif piece.lower() in GLUE_WORDS:
                    p_copy_glue.append(pc[t])

    mean_pc_ver = sum(p_copy_verified) / max(1, len(p_copy_verified))
    mean_pc_glue = sum(p_copy_glue) / max(1, len(p_copy_glue))
    print(f"Avg p_copy (verified span tokens): {mean_pc_ver:.4f} (n={len(p_copy_verified)})")
    print(f"Avg p_copy (glue words):           {mean_pc_glue:.4f} (n={len(p_copy_glue)})")

    # 2. Numeric hallucination rate & verified-span preservation on 100 heldout val examples
    eval_subset = val_pairs[:100]
    total_gen_nums = 0
    hallucinated_nums = 0
    span_preserved_exact = 0
    span_preserved_ci = 0
    for item in eval_subset:
        enc_in = tokenizer(item["src"], return_tensors="pt", truncation=True, max_length=160).to(device)
        trie = AllowedNumTrie(vocab_num_idx, source_text=item["src"])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            enc_hidden = encoder(input_ids=enc_in["input_ids"], attention_mask=enc_in["attention_mask"]).last_hidden_state
            gen = head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=enc_in["input_ids"],
                src_attention_mask=enc_in["attention_mask"],
                max_new_tokens=40,
                top_p=0.0,
                allowed_num_trie=trie,
                use_cache=True,
            )
        gen_text = tokenizer.decode(gen["token_ids"][0].tolist(), skip_special_tokens=True)
        src_nums = set(NUM_SPAN_RE.findall(item["src"]))
        for num in NUM_SPAN_RE.findall(gen_text):
            total_gen_nums += 1
            if num not in src_nums:
                hallucinated_nums += 1
        ver_span = item["answer"].strip()
        if ver_span in gen_text:
            span_preserved_exact += 1
        if ver_span.lower() in gen_text.lower():
            span_preserved_ci += 1

    halluc_rate = (hallucinated_nums / max(1, total_gen_nums)) * 100.0
    print(f"Numeric hallucination rate (AllowedNumTrie): {halluc_rate:.2f}% ({hallucinated_nums}/{total_gen_nums} generated numbers)")
    print(
        f"Verified-span exact preservation rate:       "
        f"{span_preserved_exact}/{len(eval_subset)} ({span_preserved_exact:.1f}% exact, {span_preserved_ci:.1f}% case-insensitive)"
    )

    # 3. Inference latency (ms per 30-token generation on RTX 3070 & CPU: uncached vs KV-cached)
    sample_enc_in = tokenizer(val_pairs[0]["src"], return_tensors="pt", truncation=True, max_length=160).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
        sample_enc_hidden = encoder(
            input_ids=sample_enc_in["input_ids"],
            attention_mask=sample_enc_in["attention_mask"],
        ).last_hidden_state

    def _bench(model_inst, enc_h, s_ids, s_mask, use_cache_flag: bool, n_warm: int, n_it: int, is_cuda: bool) -> float:
        for _ in range(n_warm):
            _ = model_inst.generate(enc_h, s_ids, s_mask, max_new_tokens=30, eos_token_id=-1, use_cache=use_cache_flag)
        if is_cuda:
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(n_it):
            _ = model_inst.generate(enc_h, s_ids, s_mask, max_new_tokens=30, eos_token_id=-1, use_cache=use_cache_flag)
        if is_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t_start) * 1000.0 / n_it

    gpu_ms_uncached = _bench(head, sample_enc_hidden, sample_enc_in["input_ids"], sample_enc_in["attention_mask"], False, 3, 10, device.type == "cuda")
    gpu_ms_cached = _bench(head, sample_enc_hidden, sample_enc_in["input_ids"], sample_enc_in["attention_mask"], True, 3, 10, device.type == "cuda")

    head_cpu = head.to("cpu").eval()
    enc_h_cpu = sample_enc_hidden.float().to("cpu")
    src_ids_cpu = sample_enc_in["input_ids"].to("cpu")
    src_mask_cpu = sample_enc_in["attention_mask"].to("cpu")
    cpu_ms_uncached = _bench(head_cpu, enc_h_cpu, src_ids_cpu, src_mask_cpu, False, 1, 5, False)
    cpu_ms_cached = _bench(head_cpu, enc_h_cpu, src_ids_cpu, src_mask_cpu, True, 1, 5, False)
    print(
        f"30-token latency RTX 3070: uncached={gpu_ms_uncached:.2f} ms -> KV-cached={gpu_ms_cached:.2f} ms "
        f"({gpu_ms_uncached / max(gpu_ms_cached, 1e-6):.2f}x speedup)"
    )
    print(
        f"30-token latency CPU:      uncached={cpu_ms_uncached:.2f} ms -> KV-cached={cpu_ms_cached:.2f} ms "
        f"({cpu_ms_uncached / max(cpu_ms_cached, 1e-6):.2f}x speedup)"
    )

    # 4. 5 verbatim generated examples (prioritizing Eugene Fama & pharmacy practice residency if in val)
    head.to(device).eval()
    print("\n=== VERBATIM GENERATED EXAMPLES ===")
    picked = []
    for kw in ("Eugene Fama", "pharmacy practice residency"):
        for item in val_pairs:
            if kw.lower() in item["src"].lower() and item not in picked:
                picked.append(item)
                break
    seen_tasks = {p["task"] for p in picked}
    for item in val_pairs:
        if item["task"] not in seen_tasks and item not in picked:
            picked.append(item)
            seen_tasks.add(item["task"])
        if len(picked) >= 5:
            break
    # Ensure at least one numeric answer example
    if not any(NUM_SPAN_RE.search(p["answer"]) for p in picked):
        for item in val_pairs:
            if item not in picked and NUM_SPAN_RE.search(item["answer"]):
                picked.append(item)
                break

    for idx, item in enumerate(picked[:5], 1):
        enc_in = tokenizer(item["src"], return_tensors="pt", truncation=True, max_length=160).to(device)
        trie = AllowedNumTrie(vocab_num_idx, source_text=item["src"])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            enc_hidden = encoder(input_ids=enc_in["input_ids"], attention_mask=enc_in["attention_mask"]).last_hidden_state
            gen = head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=enc_in["input_ids"],
                src_attention_mask=enc_in["attention_mask"],
                max_new_tokens=40,
                top_p=0.0,
                allowed_num_trie=trie,
                use_cache=True,
            )
        gen_text = tokenizer.decode(gen["token_ids"][0].tolist(), skip_special_tokens=True)
        print(f"\n--- Example {idx} ({item['task']}) ---")
        print(f"INPUT:     {item['src'][:260]}{'...' if len(item['src']) > 260 else ''}")
        print(f"GOLD:      {item['tgt']}")
        print(f"GENERATED: {gen_text}")


if __name__ == "__main__":
    main()
