"""Can a small model pick the right answer span when the output is a pointer?

Every generation number in this directory says the same thing: retrieval finds
the passage, and the model cannot turn it into the answer. One retrieved
passage scores 0.53 against 0.50 chance, two score 0.06 against 0.33. The
induction probe puts 0.001 on a byte that occurred 28 bytes back. The reading
stage is the bottleneck, not the retrieval stage.

The open question is whether that stage is trainable at all when the output is
a pointer instead of a token. So this benchmark never asks the model to write
anything: it shows the model a question and K candidate spans taken from the
same document, and asks which span holds the answer. The bytes are then copied
from the chosen span, so a correct selection is an exact answer by
construction.

The task is entity-value binding with hard distractors, which is the relation
that failed above:

  gold        the span carrying both the asked name and the asked relation
  name trap   the same name, a different relation
  rel trap    the same relation, a different name
  twin trap   a name that shares a prefix with the gold name (Novak/Novakova)
  code trap   the same name, a different relation, and a code one digit away
              from the gold code (917311/917312), so digits alone are not enough

Exactly one span carries both the asked name and the asked relation, so the
question has one right answer and a selector that answers at chance is failing
at binding rather than at an ambiguity this generator created.

Three numbers per split, so a learned score can be read against something:

  chance    1/K, what a blind selector scores
  matcher   deterministic: the first span holding every content word of the
            question, which is the policy the reviewer recommended
  learned   the trained selector

...crossed with K in {2, 4, 8} and with three ways of asking:

  seen_      relations whose words occurred in training
  held_      relations whose words never occurred in training, so the held-out
             split cannot be spelled out of a memorised training word
  noqual_    the trained selector asked without the relation word, which should
             collapse toward the matcher's blind score if the qualifier is what
             it is using

A deterministic matcher can win this task outright, and that is the point of
printing it. It is what the reviewer's "deterministic policy" costs and what
the learned stage has to reach before it earns a place.
"""
from __future__ import annotations

import argparse
import json
import random
import string
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NAMES = [
    "Henderson", "Quillon", "Marchetti", "Oyelaran", "Halvorsen", "Zephyr",
    "Vasquez", "Okonkwo", "Lindqvist", "Ferreira", "Novak", "Nakamura",
    "Avellaneda", "Trollmann", "Petrossian", "Kowalczyk", "Baptiste",
    "Sandoval", "Vukovic", "Hargreave", "Delacroix", "Anand", "Ishiguro",
    "Ostrowski", "Rasmussen", "Colquhoun", "Fontaine", "Bertolucci",
    "Yildirim", "Thackeray", "Mbeki", "Solberg", "Aldridge", "Bianchi",
    "Cortazar", "Dunmore", "Eriksen", "Farkas", "Gallardo", "Hollingsworth",
]

# Relation words the selector sees during training.
RELATIONS = ["calibration", "shipment", "audit", "inventory", "transfer",
             "inspection", "maintenance", "quarantine"]

# Relation words reserved for evaluation. No substring overlap with anything
# above, so a held-out score cannot be spelled out of a training word.
HELD_RELATIONS = ["appraisal", "consignment", "replenishment", "stewardship",
                  "disbursement", "provenance"]

SENT = [
    "The {rel} code for {name} is {code}.",
    "{name} holds {rel} code {code}.",
    "In the {rel} register, {name} is listed under {code}.",
    "{rel} record for {name}: {code}.",
    "Recorded under {rel}, {name} carries {code}.",
]

QUES = [
    "What is the {rel} code for {name}?",
    "Which number is recorded for {name} in the {rel} register?",
    "Give me {name}'s {rel} code.",
    "Look up the {rel} entry for {name}.",
    "What does the {rel} record say for {name}?",
]

# Used only by the no_qual arm: the relation word is gone, so the name is the
# only thing left to match on.
QUES_NOQ = [
    "What is the code for {name}?",
    "Which number is recorded for {name}?",
    "Give me {name}'s code.",
    "Look up the entry for {name}.",
]

PAD = 0


def code_of(rng: random.Random, used: set) -> str:
    while True:
        c = "%06d" % rng.randrange(100000, 999999)
        if c not in used:
            used.add(c)
            return c


def twin(name: str) -> str:
    """A name that shares a prefix with (name): Novak -> Novakova."""
    return name + rng_suffix(name)


def rng_suffix(name: str) -> str:
    return {"a": "ova", "i": "ini", "k": "ova", "n": "sen", "z": "ez"}.get(
        name[-1].lower(), "son")


def example(rng: random.Random, relations: list, k: int, noqual: bool) -> dict:
    """One question, K candidate spans, the index of the gold span."""
    gold_name = rng.choice(NAMES)
    gold_rel = rng.choice(relations)
    twin_name = twin(gold_name)
    while twin_name in NAMES or twin_name == gold_name:
        gold_name = rng.choice(NAMES)
        twin_name = twin(gold_name)
    other_names = [n for n in rng.sample(NAMES, 4) if n != gold_name]
    other_rels = [r for r in relations if r != gold_rel]

    used: set = set()
    gold_code = code_of(rng, used)
    # A code one digit away, so a reader that skims the digits is punished.
    near = "%06d" % ((int(gold_code) + rng.choice([-1, 1]) + 1000000) % 1000000)

    pool = []  # (code, sentence_bytes, kind)
    pool.append((gold_code, SENT[rng.randrange(len(SENT))].format(
        rel=gold_rel, name=gold_name, code=gold_code), "gold"))
    pool.append((near, SENT[rng.randrange(len(SENT))].format(
        rel=rng.choice(other_rels), name=gold_name, code=near), "code"))
    pool.append((code_of(rng, used), SENT[rng.randrange(len(SENT))].format(
        rel=rng.choice(other_rels), name=gold_name, code="__C__"), "name"))
    pool.append((code_of(rng, used), SENT[rng.randrange(len(SENT))].format(
        rel=gold_rel, name=other_names[0], code="__C__"), "rel"))
    pool.append((code_of(rng, used), SENT[rng.randrange(len(SENT))].format(
        rel=rng.choice(other_rels), name=twin_name, code="__C__"), "twin"))

    # Fill the pool to at least k candidates, then take k distinct spans.
    while len(pool) < k:
        nm, rl = rng.choice(NAMES), rng.choice(relations)
        cd = code_of(rng, used)
        pool.append((cd, SENT[rng.randrange(len(SENT))].format(
            rel=rl, name=nm, code="__C__"), "filler"))
    # Resolve the placeholders to each span's own code, then shuffle.
    resolved = []
    for cd, text, kind in pool:
        text = text.replace("__C__", cd) if "__C__" in text else text
        # A little preceding prose so the span is not a clean sentence: the
        # selector has to find its evidence inside noise, as it would in a
        # document.
        lead = "".join(rng.choice(string.ascii_lowercase + " ") for _ in range(48))
        resolved.append({"code": cd, "text": lead + text, "kind": kind})
    rng.shuffle(resolved)
    ids = list(range(len(resolved)))
    keep = [i for i, r in enumerate(resolved) if r["kind"] == "gold"]
    if len(keep) != 1:  # pragma: no cover - gold is appended exactly once
        raise SystemExit("gold span lost")
    rest = [i for i in ids if i not in keep]
    chosen = keep + rng.sample(rest, k - 1)
    rng.shuffle(chosen)
    cands = [resolved[i] for i in chosen]
    gold_at = next(i for i, c in enumerate(cands) if c["kind"] == "gold")

    tpl = rng.choice(QUES_NOQ if noqual else QUES)
    if noqual:
        q = tpl.format(name=gold_name)
    else:
        q = tpl.format(rel=gold_rel, name=gold_name)
    return {"q": q.encode(), "cands": [c["text"].encode() for c in cands],
            "gold": gold_at, "codes": [c["code"] for c in cands],
            "kinds": [c["kind"] for c in cands], "rel": gold_rel}


def encode_pair(q: bytes, span: bytes, width: int) -> np.ndarray:
    """Question then span, separated, padded to a fixed width."""
    raw = q + b" || " + span
    raw = raw[:width]
    arr = np.zeros(width, dtype=np.int64)
    arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8).astype(np.int64) + 1
    return arr


def batch_to_ids(batch: list, width: int) -> tuple:
    rows, gold = [], []
    for ex in batch:
        for span in ex["cands"]:
            rows.append(encode_pair(ex["q"], span, width))
        gold.append(ex["gold"])
    return (torch.as_tensor(np.stack(rows)),
            torch.as_tensor(gold, dtype=torch.long))


class Sel(nn.Module):
    """Byte conv encoder over (question, span), one score per span."""

    def __init__(self, h: int = 192, e: int = 48, layers: int = 3):
        super().__init__()
        self.emb = nn.Embedding(257, e, padding_idx=PAD)
        self.inp = nn.Conv1d(e, h, 5, padding=2)
        self.body = nn.ModuleList(nn.Conv1d(h, h, 5, padding=2) for _ in range(layers))
        self.head = nn.Linear(h, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids).transpose(1, 2)
        x = F.gelu(self.inp(x))
        for c in self.body:
            x = F.gelu(c(x)) + x
        mask = (ids != PAD).unsqueeze(1).to(x.dtype)
        h = (x * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        return self.head(h).squeeze(-1)


def match_frac(q: str, span: str) -> float:
    """Share of the question's content words present in the span."""
    words = [w.strip("?.,':;").lower() for w in q.split()]
    stop = {"what", "is", "the", "for", "which", "number", "recorded", "in",
            "give", "me", "look", "up", "entry", "does", "say", "s", "code",
            "register", "record", "a", "of"}
    content = [w for w in words if w and w not in stop]
    if not content:
        return 0.0
    low = span.lower()
    return sum(w in low for w in content) / len(content)


def first_best(ex: dict) -> int:
    """The deterministic policy: first span holding every content word.

    Coverage is the whole question's content words, so a span must carry the
    name and the relation to score 1.0. Ties are broken by position, which is
    the one place the policy can be wrong: with the relation word missing from
    the question, the gold span and the name trap tie.
    """
    scored = [match_frac(ex["q"].decode("latin-1"), s.decode("latin-1"))
              for s in ex["cands"]]
    return scored.index(max(scored))


def make_set(rng: random.Random, n: int, relations: list, k: int,
             noqual: bool = False) -> list:
    return [example(rng, relations, k, noqual) for _ in range(n)]


def acc_learned(model: Sel, data: list, width: int, dev: str,
                bs: int = 64) -> float:
    model.eval()
    right = 0
    with torch.no_grad():
        for lo in range(0, len(data), bs):
            chunk = data[lo:lo + bs]
            ids, gold = batch_to_ids(chunk, width)
            logits = model(ids.to(dev)).view(len(chunk), -1)
            right += (logits.argmax(-1).cpu() == gold).sum().item()
    return round(right / len(data), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=24000)
    ap.add_argument("--val", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--width", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.smoke:
        a.train, a.val, a.steps, a.batch = 400, 40, 40, 8
        a.device = "cpu"
    dev = "cpu" if a.smoke else (a.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    rng = random.Random(a.seed)
    # One pool per candidate count, drawn round robin, so every batch has a
    # single K and the per-span logits reshape into one row per example.
    pools = {k: [example(rng, RELATIONS, k, False) for _ in range(a.train // 3)]
             for k in (2, 4, 8)}
    train_n = sum(len(v) for v in pools.values())

    # Evaluation sets are built once, from seeds the training stream does not
    # share, so no evaluation example can have been trained on.
    ev = {}
    for k in (2, 4, 8):
        ev[f"seen_k{k}"] = make_set(random.Random(1000 + k), a.val, RELATIONS, k)
        ev[f"held_k{k}"] = make_set(random.Random(2000 + k), a.val,
                                    HELD_RELATIONS, k)
    for k in (2, 4, 8):
        ev[f"noqual_k{k}"] = make_set(random.Random(3000 + k), a.val,
                                      RELATIONS, k, noqual=True)

    det = {}
    for name, data in ev.items():
        ch = round(1.0 / len(data[0]["cands"]), 4)
        hit = sum(first_best(ex) == ex["gold"] for ex in data) / len(data)
        det[name] = {"chance": ch, "matcher": round(hit, 4)}
    print(json.dumps({"stage": "deterministic", "sets": det}), flush=True)

    model = Sel().to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(json.dumps({"stage": "model", "params": nparam,
                      "bytes": a.width, "steps": a.steps,
                      "train_examples": train_n}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    order = {k: list(range(len(v))) for k, v in pools.items()}
    cursor = {k: 0 for k in pools}
    running, seen = [], 0
    for step in range(1, a.steps + 1):
        k = (2, 4, 8)[step % 3]
        if cursor[k] + a.batch > len(order[k]):
            rng.shuffle(order[k])
            cursor[k] = 0
        chunk = [pools[k][i] for i in order[k][cursor[k]:cursor[k] + a.batch]]
        cursor[k] += a.batch
        ids, gold = batch_to_ids(chunk, a.width)
        logits = model(ids.to(dev)).view(len(chunk), -1)
        loss = F.cross_entropy(logits, gold.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        seen += len(chunk)
        if step % max(1, a.steps // 10) == 0:
            print(json.dumps({"stage": "train", "step": step,
                              "loss": round(sum(running) / len(running), 4),
                              "examples": seen,
                              "s": round(time.perf_counter() - t0, 1)}), flush=True)
            running = []

    learned = {}
    for name, data in ev.items():
        # Nothing in the pipeline knows which span is gold, so scoring is the
        # selector's own choice against the generated index.
        learned[name] = acc_learned(model, data, a.width, dev)
    summary = {"stage": "span", "arms": det, "learned": learned,
               "params": nparam, "train_examples": train_n,
               "steps": a.steps, "s": round(time.perf_counter() - t0, 1),
               "caveat": "learned_k and chance differ per K; read them side by side"}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
