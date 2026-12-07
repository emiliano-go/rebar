"""Does a 360M model answer questions about a passage it is given?

Two arms, so the result separates reading from memorising:
  WITH passage   -> the gold verse is in the prompt; a reader should succeed
  NO passage     -> the question alone; only memorisation can succeed
"""
import json, os, re, sys
os.environ.setdefault("HF_HOME", os.path.abspath(".hf"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-360M"
dev = "cuda"
data = json.load(open("bible_qa_set.json"))
items = data["auto"] + data["hand"]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def ask(q, passage, max_new=12):
    if passage:
        prompt = ("Passage: %s\nQuestion: %s\nAnswer with only the name: " % (passage, q))
    else:
        prompt = ("Question: %s\nAnswer with only the name: " % q)
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return txt.strip().split("\n")[0].strip(" .,:;")

def score(pred, gold):
    return gold.lower() in pred.lower()

for arm in ("with_passage", "no_passage"):
    per = {}
    for it in items:
        passage = it["verse"] if arm == "with_passage" else ""
        if arm == "with_passage" and not passage:
            continue
        pred = ask(it["q"], passage)
        per.setdefault(it["form"], []).append((score(pred, it["a"]), pred, it["a"]))
    print("\n== %s ==" % arm)
    for form, rows in per.items():
        ok = sum(1 for r in rows if r[0])
        print("  %-8s %3d/%3d = %.2f" % (form, ok, len(rows), ok / len(rows)))
        for good, pred, gold in rows[:3]:
            print("      %-34s -> %-18s want %-10s %s" % ("", pred[:18], gold, "HIT" if good else "miss"))
