#!/usr/bin/env python3
"""RL fine-tune (REINFORCE with group baseline) of the MuSiQue extractor.

Policy: deepset/minilm-uncased-squad2 SQuAD2 head (init = models/web_extractor
SL checkpoint).  Actions: start/end token (CLS, CLS = no answer).  K spans are
sampled per question; reward = 1.0 exact match of the span text with the gold
answer (normalized), 0.3 partial overlap, 0 otherwise; NONE rows reward the
CLS action.  Advantage = reward - group mean.  Open MuSiQue data only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip(" .\"'`")


def encode(tok, row, max_len):
    question = str(row.get("question") or "")
    context = str(row.get("context") or "")
    answers = row.get("answers") or []
    enc = tok(question, context, truncation="only_second",
              max_length=max_len, padding="max_length",
              return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    seq = enc.sequence_ids(0)
    ctx_tokens = [i for i, s in enumerate(seq)
                  if s == 1 and offsets[i][0] != offsets[i][1]]
    start_pos = end_pos = 0
    if answers:
        ans = answers[0] or {}
        sc = int(ans.get("start", -1))
        ec = int(ans.get("end", -1))
        fs = fe = None
        if sc >= 0 and ec > sc:
            for i in ctx_tokens:
                s, e = offsets[i]
                if fs is None and s <= sc < e:
                    fs = i
                if s < ec <= e:
                    fe = i
            if fs is not None and fe is not None and fe >= fs:
                start_pos, end_pos = fs, fe
    return enc, offsets, seq, ctx_tokens, start_pos, end_pos


def span_text(offsets, context, i, j):
    if i <= 0 or j <= 0:
        return ""
    s, e = offsets[i][0], offsets[j][1]
    return str(context)[s:e]


def reward_for(span, gold):
    ns, ng = norm(span), norm(gold)
    if ns == ng:
        return 1.0
    if ng and ns and (ng in ns or ns in ng):
        return 0.3
    return 0.0


def evaluate(model, tok, rows, max_len, device, torch, batch=16):
    model.eval()
    em = em_total = none_ok = none_total = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            encs = []
            for row in chunk:
                enc, _, _, _, _, _ = encode(tok, row, max_len)
                encs.append(enc)
            ids = torch.tensor([e["input_ids"] for e in encs], dtype=torch.long)
            attn = torch.tensor([e["attention_mask"] for e in encs],
                                dtype=torch.long)
            ttype = torch.tensor(
                [e.get("token_type_ids", [0] * len(e["input_ids"]))
                 for e in encs], dtype=torch.long)
            out = model(input_ids=ids.to(device),
                        attention_mask=attn.to(device),
                        token_type_ids=ttype.to(device))
            for k, row in enumerate(chunk):
                s = out.start_logits[k].cpu()
                e = out.end_logits[k].cpu()
                null = float(s[0] + e[0])
                bi = int(s.argmax())
                bj = int(e.argmax())
                if bj < bi:
                    bj = bi
                score = float(s[bi] + e[bj]) - null
                context = str(row.get("context") or "")
                offsets = tok(str(row.get("question") or ""), context,
                              truncation="only_second", max_length=max_len,
                              return_offsets_mapping=True)["offset_mapping"]
                seq = tok(str(row.get("question") or ""), context,
                          truncation="only_second", max_length=max_len,
                          ).sequence_ids(0)
                pred = ""
                if score > 0.0 and seq[bi] == 1:
                    pred = norm(context[offsets[bi][0]:offsets[bj][1]])
                answers = row.get("answers") or []
                if answers:
                    em_total += 1
                    if pred and pred == norm(answers[0].get("text")):
                        em += 1
                else:
                    none_total += 1
                    if not pred:
                        none_ok += 1
    return {"em": 100.0 * em / max(1, em_total),
            "none_acc": 100.0 * none_ok / max(1, none_total),
            "n_pos": em_total, "n_none": none_total}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/extractor_train.jsonl")
    ap.add_argument("--val-data", default="data/open_plan/extractor_val.jsonl")
    ap.add_argument("--init", default="models/web_extractor")
    ap.add_argument("--out", default="models/web_extractor_rl")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/rl_extractor_metrics.json")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--val-rows", type=int, default=500)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    if args.max_train:
        rows = rows[:args.max_train]
    val_rows = [json.loads(l) for l in open(args.val_data)
                if l.strip()][:args.val_rows]
    print("rows train=%d val=%d device=%s" % (
        len(rows), len(val_rows), device), flush=True)

    tok = AutoTokenizer.from_pretrained(args.init, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        args.init, local_files_only=True).to(device)
    before = evaluate(model, tok, val_rows, args.max_length, device, torch)
    print("init", json.dumps(before), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(rows)
        t0 = time.time()
        total_r = 0.0
        n_states = 0
        for bi in range(0, len(rows), args.batch_size):
            batch = rows[bi:bi + args.batch_size]
            encs, offs, ctxs, golds = [], [], [], []
            target_spans = []
            for row in batch:
                enc, offsets, seq, ctx_tokens, sp, ep = encode(
                    tok, row, args.max_length)
                encs.append(enc)
                offs.append(offsets)
                ctxs.append(ctx_tokens)
                golds.append(str((row.get("answers") or [{}])[0].get(
                    "text", "")))
                target_spans.append((sp, ep))
            ids = torch.tensor([e["input_ids"] for e in encs], dtype=torch.long)
            attn = torch.tensor([e["attention_mask"] for e in encs],
                                dtype=torch.long)
            ttype = torch.tensor(
                [e.get("token_type_ids", [0] * len(e["input_ids"]))
                 for e in encs], dtype=torch.long)
            out = model(input_ids=ids.to(device),
                        attention_mask=attn.to(device),
                        token_type_ids=ttype.to(device))
            start_logits = out.start_logits
            end_logits = out.end_logits
            B, T = start_logits.shape
            loss_terms = []
            for k, row in enumerate(batch):
                allowed = torch.zeros(T, dtype=torch.bool, device=device)
                allowed[0] = True
                cidx = torch.tensor(ctxs[k], dtype=torch.long) if ctxs[k] else None
                if cidx is not None and len(cidx) > 0:
                    allowed[cidx.to(device)] = True
                s_log = start_logits[k].masked_fill(~allowed, -1e9)
                e_log = end_logits[k].masked_fill(~allowed, -1e9)
                s_lp = torch.log_softmax(s_log, dim=-1)
                e_lp = torch.log_softmax(e_log, dim=-1)
                s_p = s_lp.exp()
                e_p = e_lp.exp()
                K = args.group
                si = torch.multinomial(s_p, K, replacement=True)
                ej = torch.multinomial(e_p, K, replacement=True)
                # enforce end >= start (CLS is 0)
                ej = torch.where((si > 0) & (ej < si), si, ej)
                rewards = []
                logps = []
                for m in range(K):
                    i = int(si[m])
                    j = int(ej[m])
                    span = span_text(offs[k], str(row.get("context") or ""),
                                     i, j)
                    rewards.append(reward_for(span, golds[k]))
                    logps.append(s_lp[i] + e_lp[j])
                r = torch.tensor(rewards, dtype=torch.float32, device=device)
                adv = r - r.mean()
                lp = torch.stack(logps)
                loss_terms.append(-(adv * lp).mean())
                total_r += float(r.mean().item())
            loss = torch.stack(loss_terms).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n_states += len(batch)
            if n_states % 400 == 0:
                print("epoch %d states %d/%d mean_r %.3f dt=%.0fs" % (
                    epoch, n_states, len(rows), total_r / max(1, n_states),
                    time.time() - t0), flush=True)
        ev = evaluate(model, tok, val_rows, args.max_length, device, torch)
        print("epoch %d mean_r %.3f %s dt=%.0fs" % (
            epoch, total_r / max(1, n_states), json.dumps(ev),
            time.time() - t0), flush=True)
        history.append({"epoch": epoch,
                        "mean_r": total_r / max(1, n_states), **ev})

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    json.dump({"args": vars(args), "init": before, "history": history},
              open(args.metrics, "w"), indent=2)
    print("WROTE %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
