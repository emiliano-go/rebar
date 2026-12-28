"""Teach the 350M model to write the arithmetic that answers a word problem.

The model never writes the answer: code computes the expression and shows it.

    python -m training.reason.train_expr BASE DATA.jsonl OUT_DIR
"""
import json
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("Turn the word problem into one arithmetic expression that computes the answer. "
          "Use only numbers that appear in the problem. Reply with the expression only.")
EPOCHS, BATCH, ACCUMULATE, RATE = 4, 4, 4, 2e-5


def main() -> None:
    base, data, out = sys.argv[1:4]
    random.seed(1)
    torch.manual_seed(1)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                                                 use_kernels=False).to("cuda").train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    items = []
    for line in open(data):
        row = json.loads(line)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["text"]}],
            tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False).input_ids
        target = tok(row["expr"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        if len(ids) + len(target) <= 384:
            items.append((ids, target))
    steps = EPOCHS * len(items) // (BATCH * ACCUMULATE)
    optim = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01, foreach=False)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, RATE, total_steps=steps, pct_start=0.1,
                                                   anneal_strategy="linear")
    print(f"== problems={len(items)} steps={steps}", flush=True)
    pad, started, order = tok.eos_token_id, time.time(), []
    for step in range(steps):
        total = 0.0
        for _ in range(ACCUMULATE):
            if len(order) < BATCH:
                order = random.sample(range(len(items)), len(items))
            batch, order = [items[i] for i in order[:BATCH]], order[BATCH:]
            width = max(len(p) + len(t) for p, t in batch)
            ids = torch.full((len(batch), width), pad)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            labels = torch.full((len(batch), width), -100)
            for i, (p, t) in enumerate(batch):
                n = len(p) + len(t)
                ids[i, :n] = torch.tensor(p + t)
                mask[i, :n] = 1
                labels[i, len(p):n] = torch.tensor(t)
            loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                         labels=labels.cuda()).loss / ACCUMULATE
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        schedule.step()
        optim.zero_grad(set_to_none=True)
        if (step + 1) % 100 == 0:
            print(f"== step {step + 1} loss {total:.3f} {time.time() - started:.0f}s", flush=True)
    model.config.use_cache = True
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
