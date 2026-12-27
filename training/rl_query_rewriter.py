#!/usr/bin/env python3
"""GRPO-style RL fine-tune of the T5 query rewriter (open data only).

Policy: the SL rewriter checkpoint (T5-small) fine-tuned with a verifiable
per-step reward computed by the deterministic web stack:

  reward = 1.0   reader answer matches the decomposition step's gold answer
         = 0.5   gold answer appears in the retrieved passage pool but the
                 reader extracted a wrong/empty span
         = 0.0   neither
         = -0.2  invalid query (<3 words)

Training states come from open MuSiQue chains (data/open_plan/rewriter_train
.jsonl, chain examples excluding the validation chains).  One group of G
sampled queries per state, advantage = (r - mean(r)) / (std(r) + eps), loss
= -adv * sum_t log p(q_t | state).  No BFCL rows are read.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_reasoning import plan_question  # noqa: E402

import bfcl_v4_official as V4  # noqa: E402

WORD_NUM = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}


def norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower())
    t = " ".join(t.split())
    parts = [WORD_NUM.get(w, w) for w in t.split()]
    return " ".join(parts)


def answer_match(reader_answer: str, gold: str) -> bool:
    a, g = norm(reader_answer), norm(gold)
    if not a or not g:
        return False
    if a == g:
        return True
    return len(a) >= 3 and (a in g or g in a)


def build_answers(path: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            dec = row.get("question_decomposition") or []
            ans = [str((h.get("answer") or "")).strip() for h in dec]
            if ans and all(ans):
                out[str(row.get("id"))] = ans
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/rewriter_train.jsonl")
    ap.add_argument("--chains", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--init", default="models/web_query_rewriter/t5_small_rewriter.pt")
    ap.add_argument("--out", default="models/web_query_rewriter/t5_small_rewriter_rl.pt")
    ap.add_argument("--cache", default="bench/web_cache_rl")
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--states", type=int, default=200)
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-input", type=int, default=512)
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--metrics", default="bench/web_rerun/rl_rewriter_metrics.json")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    answers_by_chain = build_answers(args.chains)
    states = [json.loads(l) for l in open(args.data) if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(states)
    picked: List[Dict[str, Any]] = []
    for s in states:
        cid = str(s.get("chain_id"))
        ans = answers_by_chain.get(cid)
        hop = int(s.get("hop", 0))
        if not ans or not (1 <= hop <= len(ans)):
            continue
        gold_answer = ans[hop - 1]
        if not gold_answer:
            continue
        picked.append({"input": s["input"], "target": s["target"],
                       "gold_answer": gold_answer, "chain_id": cid,
                       "hop": hop})
        if len(picked) >= args.states:
            break
    print("states=%d group=%d" % (len(picked), args.group), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    ckpt = torch.load(args.init, map_location="cpu")
    base = ckpt.get("base_model", "google-t5/t5-small")
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)

    cache = WebCache(args.cache)
    qa = web_ircot.get_qa_reader()

    def search(q: str, t: float):
        return cache.search(
            q, False, t,
            lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

    def fetch(url: str, t: float):
        return cache.fetch(
            url, t,
            lambda: web_research._fetch_page_html(url, t))

    stats = {"rollouts": 0, "match": 0, "pool_hit": 0, "invalid": 0,
             "rew": 0.0}

    def sample_queries(state_input: str, g: int) -> List[str]:
        enc = tok([state_input], return_tensors="pt", truncation=True,
                  max_length=args.max_input)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=args.max_new, do_sample=True,
                temperature=args.temperature, top_p=args.top_p,
                num_return_sequences=g,
                pad_token_id=tok.pad_token_id)
        return [q.strip() for q in tok.batch_decode(gen, skip_special_tokens=True)]

    def reward_query(query: str, gold_answer: str) -> Tuple[float, str]:
        if len(query.split()) < 3:
            return -0.2, "invalid"
        try:
            hits = search(query, args.timeout)
            passages = web_ircot._collect_ircot(
                hits, 1, args.max_pages, fetch, args.timeout)
        except Exception:
            passages = []
        if not passages:
            return 0.0, "no_pool"
        kind = plan_question(query).final_kind or "name"
        ranked = web_ircot.rank_passages(passages, query, kind)
        got = qa.answer(query, ranked)
        reader = str((got or {}).get("answer") or "")
        if answer_match(reader, gold_answer):
            return 1.0, "match"
        gold_norm = norm(gold_answer)
        if gold_norm and any(gold_norm in norm(p.text) for p in passages):
            return 0.5, "pool_hit"
        return 0.0, "miss"

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    model.train()
    start = time.time()
    acc = 0.0
    acc_n = 0
    for epoch in range(1, args.epochs + 1):
        for si, state in enumerate(picked):
            queries = sample_queries(state["input"], args.group)
            rewards, labels = [], []
            for q in queries:
                r, tag = reward_query(q, state["gold_answer"])
                rewards.append(r)
                labels.append(tag)
                stats["rollouts"] += 1
                if tag == "match":
                    stats["match"] += 1
                elif tag == "pool_hit":
                    stats["pool_hit"] += 1
                elif tag == "invalid":
                    stats["invalid"] += 1
            mean = sum(rewards) / len(rewards)
            var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
            std = math.sqrt(var) + 1e-6
            # Policy-gradient loss over sampled sequences:
            # -adv * sum_t log p(q_t | state), then one backward per state.
            enc = tok([state["input"]], return_tensors="pt", truncation=True,
                      max_length=args.max_input)
            enc = {k: v.to(device) for k, v in enc.items()}
            terms = []
            for q, r in zip(queries, rewards):
                adv = (r - mean) / std
                if adv == 0 or not q:
                    continue
                ids = tok(q, return_tensors="pt").input_ids.to(device)
                n_tok = max(1, int(ids.shape[-1]))
                out = model(input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"],
                            labels=ids)
                sum_logp = -out.loss * n_tok
                terms.append(-adv * sum_logp)
            if terms:
                loss = torch.stack(terms).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            stats["rew"] += sum(rewards)
            acc += sum(rewards) / len(rewards)
            acc_n += 1
            if (si + 1) % 10 == 0 or si + 1 == len(picked):
                print("epoch %d state %d/%d mean_rew=%.3f match=%d "
                      "pool=%d invalid=%d dt=%.0fs" % (
                          epoch, si + 1, len(picked),
                          acc / max(1, acc_n), stats["match"],
                          stats["pool_hit"], stats["invalid"],
                          time.time() - start), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "base_model": base,
                "max_input": args.max_input, "max_target": args.max_new},
               args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    json.dump({"states": len(picked), "group": args.group,
               "epochs": args.epochs, "stats": stats,
               "mean_reward": stats["rew"] / max(1, stats["rollouts"])},
              open(args.metrics, "w"), indent=2)
    print("WROTE %s stats=%s" % (args.out, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
