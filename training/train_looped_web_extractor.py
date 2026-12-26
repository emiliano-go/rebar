#!/usr/bin/env python3
"""Fine-tune a MiniLM SQuAD2 extractor with optional weight-shared loops.

Same objective and open data as train_web_extractor.py.  Two ablations:

  --unique-layers 3 --loops 4   one 3-layer block applied four times
                                (12 effective layers, 1/4 of the block params)
  --unique-layers 12 --loops 1  ordinary 12-layer baseline

The looped checkpoint is written with a small loop.json next to it so the
Rust CPU runtime can replay the shared block the same number of times.
No BFCL text is read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip(" .,\"'")


def load_rows(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_example(tok, row, max_len):
    question = str(row.get("question") or "")
    context = str(row.get("context") or "")
    answers = row.get("answers") or []
    enc = tok(question, context, truncation="only_second",
              max_length=max_len, padding="max_length",
              return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    seq = enc.sequence_ids(0)
    start_pos = end_pos = 0
    if answers:
        ans = answers[0] or {}
        start_char = int(ans.get("start", -1))
        end_char = int(ans.get("end", -1))
        found_start = found_end = None
        if start_char >= 0 and end_char > start_char:
            for i, (s, e) in enumerate(offsets):
                if seq[i] != 1 or s == e:
                    continue
                if found_start is None and s <= start_char < e:
                    found_start = i
                if s < end_char <= e:
                    found_end = i
            if found_start is not None and found_end is not None \
                    and found_end >= found_start:
                start_pos, end_pos = found_start, found_end
    enc.pop("offset_mapping", None)
    return enc, start_pos, end_pos


def token_f1(pred: str, gold: str) -> tuple[float, float]:
    p = re.findall(r"[a-z0-9]+", pred.lower())
    g = re.findall(r"[a-z0-9]+", gold.lower())
    if not p or not g:
        return (1.0 if p == g else 0.0), (1.0 if p == g else 0.0)
    common = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in g:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0, 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return (2 * prec * rec / (prec + rec)), 1.0


def evaluate(model, tok, rows, max_len, device, torch):
    model.eval()
    em = f1 = em_total = 0.0
    none_ok = none_total = 0
    for row in rows:
        q = str(row.get("question") or "")
        ctx = str(row.get("context") or "")
        enc = tok(q, ctx, truncation="only_second", max_length=max_len,
                  return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        start = out.start_logits[0].cpu()
        end = out.end_logits[0].cpu()
        null = float(start[0] + end[0])
        best_i = int(start.argmax())
        best_j = int(end.argmax())
        if best_j < best_i:
            best_j = best_i
        score = float(start[best_i] + end[best_j]) - null
        off = tok(q, ctx, truncation="only_second", max_length=max_len,
                  return_offsets_mapping=True)
        offsets = off["offset_mapping"]
        seq = off.sequence_ids(0)
        pred = ""
        if score > 0.0 and seq[best_i] == 1:
            s = offsets[best_i][0]
            e = offsets[best_j][1]
            pred = norm(ctx[s:e])
        answers = row.get("answers") or []
        if answers:
            em_total += 1
            gold = norm(answers[0].get("text"))
            if pred and pred == gold:
                em += 1
            f, _ = token_f1(pred, gold)
            f1 += f
        else:
            none_total += 1
            if not pred:
                none_ok += 1
    return {
        "em": 100.0 * em / max(1, em_total),
        "f1": 100.0 * f1 / max(1, em_total),
        "none_acc": 100.0 * none_ok / max(1, none_total),
        "n_pos": int(em_total),
        "n_none": int(none_total),
    }


def install_loop(model, loops: int) -> None:
    if loops <= 1:
        return
    import types
    from transformers.modeling_outputs import (
        BaseModelOutputWithPastAndCrossAttentions,
    )

    def forward(self, hidden_states, attention_mask=None,
                encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, use_cache=None, **kwargs):
        for _ in range(loops):
            for layer in self.layer:
                hidden_states = layer(
                    hidden_states, attention_mask, encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    cache=cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states, cache=None)

    model.bert.encoder.forward = types.MethodType(forward, model.bert.encoder)


def build_model(args, torch):
    from transformers import AutoModelForQuestionAnswering
    from transformers.models.bert.modeling_bert import BertForQuestionAnswering
    if args.from_scratch:
        from transformers import BertConfig
        cfg = BertConfig.from_pretrained(args.base, local_files_only=True)
        n_src = cfg.num_hidden_layers
        cfg.num_hidden_layers = args.unique_layers or n_src
        torch.manual_seed(args.seed)
        return BertForQuestionAnswering(cfg), n_src
    base = AutoModelForQuestionAnswering.from_pretrained(
        args.base, local_files_only=True)
    n_src = base.config.num_hidden_layers
    if args.unique_layers <= 0 or args.unique_layers >= n_src:
        return base, n_src
    src_layers = list(base.bert.encoder.layer)
    cfg = base.config
    cfg.num_hidden_layers = args.unique_layers
    model = BertForQuestionAnswering(cfg)
    keep = {k: v for k, v in base.state_dict().items()
            if ".encoder.layer." not in k}
    model.load_state_dict(keep, strict=False)
    with torch.no_grad():
        for j in range(args.unique_layers):
            lo = j * n_src // args.unique_layers
            hi = (j + 1) * n_src // args.unique_layers
            if args.init == "group_avg" and hi - lo > 1:
                for name, p_dst in model.bert.encoder.layer[j].named_parameters():
                    vals = [dict(src_layers[t].named_parameters())[name]
                            for t in range(lo, hi)]
                    p_dst.copy_(torch.stack(vals).mean(0))
            else:
                model.bert.encoder.layer[j].load_state_dict(
                    src_layers[lo].state_dict())
    return model, n_src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/extractor_train.jsonl")
    ap.add_argument("--val-data", default="data/open_plan/extractor_val.jsonl")
    ap.add_argument("--base", default="deepset/minilm-uncased-squad2")
    ap.add_argument("--out", default="models/web_looped_extractor")
    ap.add_argument("--metrics", default="bench/web_rerun/looped_extractor.json")
    ap.add_argument("--unique-layers", type=int, default=3)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--init", choices=("group_avg", "first"), default="group_avg")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = load_rows(args.data)
    val_rows = load_rows(args.val_data)
    if args.max_train:
        train_rows = train_rows[:args.max_train]
    print("rows train=%d val=%d device=%s" % (
        len(train_rows), len(val_rows), device), flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model, n_src = build_model(args, torch)
    install_loop(model, args.loops)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("unique_layers=%d loops=%d total_params=%d (src %d)" % (
        args.unique_layers or n_src, args.loops, n_params, n_src), flush=True)

    def make_batch(batch):
        encs, starts, ends = [], [], []
        for row in batch:
            enc, sp, ep = encode_example(tok, row, args.max_length)
            encs.append(enc)
            starts.append(sp)
            ends.append(ep)
        ids = torch.tensor([e["input_ids"] for e in encs], dtype=torch.long)
        attn = torch.tensor([e["attention_mask"] for e in encs],
                            dtype=torch.long)
        ttype = torch.tensor(
            [e.get("token_type_ids", [0] * len(e["input_ids"]))
             for e in encs], dtype=torch.long)
        return ids, attn, ttype, torch.tensor(starts, dtype=torch.long), \
            torch.tensor(ends, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_rows) + args.batch_size - 1)
                          // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * total_steps), total_steps)

    metrics = {"args": vars(args), "total_params": n_params}
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_rows)
        t0 = time.time()
        loss_sum = 0.0
        n_batches = 0
        for i in range(0, len(train_rows), args.batch_size):
            batch = train_rows[i:i + args.batch_size]
            ids, attn, ttype, starts, ends = make_batch(batch)
            ids, attn = ids.to(device), attn.to(device)
            ttype, starts, ends = ttype.to(device), starts.to(device), ends.to(device)
            out = model(input_ids=ids, attention_mask=attn, token_type_ids=ttype)
            loss = (torch.nn.functional.cross_entropy(out.start_logits, starts)
                    + torch.nn.functional.cross_entropy(out.end_logits, ends)) / 2.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1
            if n_batches % 200 == 0:
                print("epoch %d batch %d/%d loss %.4f dt=%.0fs" % (
                    epoch, n_batches, steps_per_epoch,
                    loss_sum / max(1, n_batches), time.time() - t0),
                    flush=True)
        ev = evaluate(model, tok, val_rows, args.max_length, device, torch)
        print("epoch %d loss %.4f val_em %.2f val_f1 %.2f none_acc %.2f dt=%.0fs"
              % (epoch, loss_sum / max(1, n_batches), ev["em"], ev["f1"],
                 ev["none_acc"], time.time() - t0), flush=True)
        metrics["epoch_%d" % epoch] = {
            "loss": loss_sum / max(1, n_batches), **ev}
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    vocab_path = os.path.join(args.out, "vocab.txt")
    if not os.path.isfile(vocab_path):
        with open(vocab_path, "w") as vf:
            for piece, idx in sorted(tok.get_vocab().items(), key=lambda kv: kv[1]):
                vf.write(piece + "\n")
    with open(os.path.join(args.out, "loop.json"), "w") as f:
        json.dump({"num_hidden_layers": args.unique_layers or n_src,
                   "loop_count": args.loops}, f)
    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print("WROTE %s params=%d" % (args.out, n_params), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
