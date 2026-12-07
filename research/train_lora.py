"""LoRA fine-tune of SmolLM2-360M on the Bible QA set, in the background.

Every training example is (passage, question, answer) so the model must READ the passage; the answer
is scored only if it could not have come from the question alone. Held-out split is by verse, so a
question about a verse cannot be memorised from a near-identical training item.
"""
import json, os
os.environ.setdefault("HF_HOME", os.path.abspath(".hf"))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = "HuggingFaceTB/SmolLM2-360M"
OUT = "lora_bible"
dev = "cuda"
data = json.load(open("bible_qa_set.json"))
items = [it for it in data["auto"] if it["verse"]] + [it for it in data["hand"] if it["verse"]]
rng = np.random.default_rng(0)
idx = rng.permutation(len(items))
cut = int(0.85 * len(items))
train = [items[i] for i in idx[:cut]]
test = [items[i] for i in idx[cut:]]
print("train %d | held-out %d" % (len(train), len(test)), flush=True)
json.dump(test, open("lora_bible_heldout.json", "w"), indent=1)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

def encode(it):
    prompt = "Passage: %s\nQuestion: %s\nAnswer:" % (it["verse"], it["q"])
    full = prompt + " " + it["a"] + tok.eos_token
    p = tok(prompt)["input_ids"]
    f = tok(full, truncation=True, max_length=384)["input_ids"]
    labels = list(f)
    for i in range(min(len(p), len(labels))):
        labels[i] = -100
    return f, labels

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
EPOCHS, BS = 6, 8
model.train()
step = 0
for ep in range(EPOCHS):
    order = rng.permutation(len(train))
    tot = 0.0
    for i in range(0, len(order) - BS + 1, BS):
        batch = [encode(train[j]) for j in order[i:i + BS]]
        mx = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), mx), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), mx), -100, dtype=torch.long)
        att = torch.zeros((len(batch), mx), dtype=torch.long)
        for k, (f, l) in enumerate(batch):
            ids[k, :len(f)] = torch.tensor(f); lab[k, :len(l)] = torch.tensor(l)
            att[k, :len(f)] = 1
        ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward(); opt.step(); opt.zero_grad()
        tot += float(loss.detach()); step += 1
    print("epoch %d loss %.3f (step %d)" % (ep, tot / max(1, i // BS + 1), step), flush=True)

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("saved", OUT)
