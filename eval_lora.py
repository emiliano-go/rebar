"""Score the fine-tuned 360M on the held-out Bible QA split."""
import json, os
os.environ.setdefault("HF_HOME", os.path.abspath(".hf"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL = "HuggingFaceTB/SmolLM2-360M"
dev = "cuda"
test = json.load(open("lora_bible_heldout.json"))
tok = AutoTokenizer.from_pretrained("lora_bible")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
model = PeftModel.from_pretrained(base, "lora_bible").eval()

def ask(q, passage):
    prompt = "Passage: %s\nQuestion: %s\nAnswer:" % (passage, q)
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=384).to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=10, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def run(arm):
    ok = tot = 0
    for it in test:
        passage = it["verse"] if arm == "passage" else "none"
        pred = ask(it["q"], passage)
        ok += it["a"].lower() in pred.lower(); tot += 1
    return ok, tot

for arm in ("passage", "no_passage"):
    ok, tot = run(arm)
    print("held-out [%s]: %d/%d = %.2f" % (arm, ok, tot, ok / max(1, tot)))

ok = tot = 0
for it in test[:0]:
    pred = ask(it["q"], it["verse"])
    good = it["a"].lower() in pred.lower()
    ok += good; tot += 1
    if tot <= 6:
        print("  %-34s -> %-16r want %-10s %s" % (it["q"][:34], pred[:16], it["a"], "HIT" if good else "miss"))
print("held-out: %d/%d = %.2f" % (ok, tot, ok / max(1, tot)))
