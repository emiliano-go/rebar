"""Phase 9: same corpus, same pattern-held-out split, 360M instead of 3.4M.

Perplexity is NOT comparable across tokenizers: the 3.4M model is byte-level and SmolLM2 is BPE.
Everything here is reported in bits-per-byte, which is.
"""
import json, math, os
os.environ.setdefault("HF_HOME", os.path.abspath(".hf"))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = "HuggingFaceTB/SmolLM2-360M"
dev = "cuda"
d = json.load(open("teacher_diverse.json"))
train, test = d["train"], d["test"][:200]
print("train %d | pattern-held-out %d" % (len(train), len(test)), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)

@torch.no_grad()
def bpb(paras, bs=4):
    model.eval()
    tot_loss, tot_bytes = 0.0, 0
    for i in range(0, len(paras), bs):
        chunk = paras[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        out = model(**enc, labels=enc["input_ids"])
        nbytes = sum(len(p.encode()) for p in chunk)
        tot_loss += float(out.loss) * enc["input_ids"].numel()
        tot_bytes += nbytes
    return tot_loss / math.log(2) / max(1, tot_bytes)

base = bpb(test)
print("BASELINE bits-per-byte: %.3f" % base, flush=True)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
rng = np.random.default_rng(0)
model.train()
for ep in range(3):
    order = rng.permutation(len(train))
    tot, n = 0.0, 0
    for i in range(0, len(order) - 4, 4):
        chunk = [train[j] for j in order[i:i + 4]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        out = model(**enc, labels=enc["input_ids"])
        out.loss.backward(); opt.step(); opt.zero_grad()
        tot += float(out.loss.detach()); n += 1
    print("epoch %d loss %.3f" % (ep, tot / max(1, n)), flush=True)

after = bpb(test)
print("AFTER    bits-per-byte: %.3f  (%+.3f, %+.1f%%)" % (after, after - base, 100 * (after - base) / base), flush=True)

model.eval()
with torch.no_grad():
    for prompt in ("Zebulun was a ", "The prophet Elijah ", "Moses was a "):
        e = tok(prompt, return_tensors="pt").to(dev)
        o = model.generate(**e, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        print("  %-22r -> %r" % (prompt, tok.decode(o[0, e["input_ids"].shape[1]:], skip_special_tokens=True)[:100]), flush=True)

json.dump({"base_bpb": base, "after_bpb": after}, open("phase9_scale.json", "w"), indent=1)
