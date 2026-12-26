#!/usr/bin/env python3
"""RL fine-tune (GRPO-style) of the T5 verbose answer generator.

Reward (verifiable, open MuSiQue only; no BFCL):
  +0.7  projected short answer equals the gold answer
  +0.2  contains a [S1] citation
  +0.2  a quoted span is verbatim in the evidence source
  +0.3  content words (template frame excluded) appear in source+answer
Samples G answers per state with temperature/top-p, standardizes the
rewards within the group, and does one backward per state on the
token-averaged log-probabilities.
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

from organ.web_answer_generator import project_short  # noqa: E402

_FRAME = frozenset("""
the evidence shows that therefore answer is according source based on
this means confirms and to of in a an as for with from
""".split())


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip(" .\"'")


def faithfulness(text: str, source: str, answer: str) -> float:
    words = [w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
             if len(w) > 2 and w not in _FRAME]
    hay = (str(source or "") + " " + str(answer or "")).lower()
    if not words:
        return 0.0
    return sum(1 for w in words if w in hay) / len(words)


def reward(src: str, answer: str, text: str):
    text = str(text or "")
    proj = project_short(text)
    match = 1.0 if proj and norm(proj) == norm(answer) else 0.0
    cite = 0.2 if "[S1]" in text else 0.0
    quotes = re.findall(r'"([^"]{8,})"', text)
    grounded = 0.0
    low_src = src.lower()
    for q in quotes:
        if q.strip().lower()[:40] in low_src:
            grounded = 0.2
            break
    faith = faithfulness(text, src, answer)
    return (0.7 * match + cite + grounded + 0.3 * faith,
            {"match": match, "cite": cite, "grounded": grounded,
             "faith": faith})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/answer_gen_train.jsonl")
    ap.add_argument("--val-data", default="data/open_plan/answer_gen_val.jsonl")
    ap.add_argument("--init",
                    default="models/web_answer_generator/t5_small_generator.pt")
    ap.add_argument("--out",
                    default="models/web_answer_generator/t5_small_generator_rl.pt")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/answer_generator_rl_metrics.json")
    ap.add_argument("--states", type=int, default=400)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-input", type=int, default=512)
    ap.add_argument("--max-target", type=int, default=128)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.init, map_location="cpu")
    base = ckpt.get("base_model", "google-t5/t5-small")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        base, local_files_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)

    states = [json.loads(l) for l in open(args.data) if l.strip()]
    random.shuffle(states)
    states = states[:args.states]
    val_rows = [json.loads(l) for l in open(args.val_data)
                if l.strip()][:args.val]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)

    def evaluate():
        model.eval()
        agree = exact = 0
        faith_sum = 0.0
        with torch.no_grad():
            for i in range(0, len(val_rows), 16):
                batch = val_rows[i:i + 16]
                enc = tok([r["source"] for r in batch], padding=True,
                          truncation=True, max_length=args.max_input,
                          return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                gen = model.generate(**enc, max_new_tokens=args.max_target,
                                     num_beams=1, do_sample=False)
                texts = tok.batch_decode(gen, skip_special_tokens=True)
                for r, text in zip(batch, texts):
                    if norm(project_short(text)) == norm(r["answer"]):
                        agree += 1
                    if norm(text) == norm(r["target"]):
                        exact += 1
                    faith_sum += faithfulness(text, r["source"], r["answer"])
        model.train()
        n = max(1, len(val_rows))
        return {"val_agreement": 100.0 * agree / n,
                "val_exact": 100.0 * exact / n,
                "val_faithfulness": 100.0 * faith_sum / n}

    before = evaluate()
    print("init", json.dumps(before), flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        random.shuffle(states)
        t0 = time.time()
        tot_r = 0.0
        matches = cites = grounded_n = 0
        n = 0
        for si, row in enumerate(states, 1):
            src = row["source"]
            answer = row["answer"]
            enc = tok([src], padding=True, truncation=True,
                      max_length=args.max_input, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=args.max_target,
                    do_sample=True, temperature=args.temperature,
                    top_p=args.top_p, num_return_sequences=args.group,
                    return_dict_in_generate=True)
            seqs = gen.sequences
            texts = tok.batch_decode(seqs, skip_special_tokens=True)
            rewards = []
            for text in texts:
                r, parts = reward(src, answer, text)
                rewards.append(r)
                matches += int(parts["match"] > 0)
                cites += int(parts["cite"] > 0)
                grounded_n += int(parts["grounded"] > 0)
            rf = torch.tensor(rewards, dtype=torch.float32, device=device)
            adv = (rf - rf.mean()) / (rf.std() + 1e-6)
            tot_r += float(rf.mean().item())
            n += 1
            # Recompute per-sequence log-probabilities under the policy.
            model.train()
            dec_in = seqs[:, :-1]
            targets = seqs[:, 1:]
            g = seqs.shape[0]
            logits = model(
                input_ids=enc["input_ids"].expand(g, -1),
                attention_mask=enc["attention_mask"].expand(g, -1),
                decoder_input_ids=dec_in).logits
            logp = torch.log_softmax(logits, dim=-1).gather(
                2, targets.unsqueeze(-1)).squeeze(-1)
            mask = (targets != tok.pad_token_id).float()
            logp = logp * mask
            seq_logp = logp.sum(1) / mask.sum(1).clamp(min=1)
            loss = -(adv * seq_logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if si % 50 == 0:
                print("epoch %d state %d/%d mean_r %.3f match %d cite %d "
                      "grounded %d dt=%.0fs" % (
                          epoch, si, len(states), tot_r / n, matches, cites,
                          grounded_n, time.time() - t0), flush=True)
        ev = evaluate()
        print("epoch %d done mean_r %.3f %s dt=%.0fs" % (
            epoch, tot_r / max(1, n), json.dumps(ev), time.time() - t0),
            flush=True)
        history.append({"epoch": epoch, "mean_reward": tot_r / max(1, n),
                        **ev})

    model.eval()
    torch.save({
        "state_dict": model.state_dict(),
        "base_model": base,
        "max_input": args.max_input,
        "max_target": args.max_target,
        "style_control": bool(ckpt.get("style_control", False)),
    }, args.out)
    metrics = {"args": vars(args), "init": before, "history": history}
    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    json.dump(metrics, open(args.metrics, "w"), indent=2)
    print("WROTE %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
