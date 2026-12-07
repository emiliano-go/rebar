"""Can it answer an open question inside its own reach?

Every capability measured so far is mechanical: chained positional reads
(`hops`), a swap, a mirror, a count. None of them is a question about a story.
This asks the smallest version of the user's question -- "who killed X?" -- with
the passage entirely inside the 1,280-byte reach, so a failure cannot be blamed
on distance.

Two controls decide whether a zero means anything:

  passkey   "The passkey is 483920." then the cue again. The answer is 6 bytes
            back and inside reach. If this fails, the harness is broken.
  echo      the question names the victim, and the answer is the OTHER name, so
            a model that simply repeats the most recent name scores zero. That
            separates "cannot answer" from "answers by echoing".

Scoring is exact: the answer name must appear in the decoded continuation.
"""

import argparse
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
from rebarloop_fast import load_model  # noqa: E402

DEV = "cuda"
NAMES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Heidi"]
VERBS = ["killed", "married", "betrayed", "poisoned", "arrested"]


def ask(model, prompt, n_bytes=12):
    """Greedy continuation, re-forwarding the whole prefix each step."""
    pref = list(prompt)
    out = []
    for _ in range(n_bytes):
        ids = torch.tensor([pref], dtype=torch.long, device=DEV)
        with torch.no_grad():
            lg, _ = model(ids, ids_cpu=ids.cpu())
        nxt = int(lg[0, -1].argmax())
        pref.append(nxt)
        out.append(nxt)
    return out


def as_text(ints):
    # the vocabulary has 260 symbols; anything above 255 is not a byte, so it
    # becomes a visible placeholder instead of raising
    return "".join(chr(i) if 0 <= i < 256 else "<%d>" % i for i in ints)


def build_cases(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    cases = []
    for i in range(n):
        a = int(torch.randint(0, len(NAMES), (1,), generator=g))
        b = int(torch.randint(0, len(NAMES) - 1, (1,), generator=g))
        if b >= a:
            b += 1
        v = int(torch.randint(0, len(VERBS), (1,), generator=g))
        who, victim, verb = NAMES[a], NAMES[b], VERBS[v]
        passage = f"{who} {verb} {victim}."
        cases.append({
            "kind": "open",
            "prompt": f"{passage}\nQuestion: who {verb} {victim}?\nAnswer:",
            "want": who,
        })
    return cases


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/ro_next2_fixed.pt")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    model = load_model(a.ckpt)
    cases = build_cases(a.n, a.seed)

    # control 1: a passkey six bytes back -- must succeed or the harness is wrong
    key = b"483920"
    pk_prompt = b"The passkey is 483920. The passkey is"
    got = ask(model, list(pk_prompt), n_bytes=8)
    pk_ok = int(b"483920" in bytes([b for b in got if b < 256]))
    print(json.dumps({"control": "passkey", "ok": pk_ok,
                      "got": as_text(got)}), flush=True)

    # control 2: answer is the first name, victim is the last -- echo scores 0
    hits, echoes = 0, 0
    rows = []
    for c in cases:
        got = ask(model, list(c["prompt"].encode()), n_bytes=12)
        text = as_text(got)
        hit = c["want"] in text
        # does it merely repeat the most recent name from the passage?
        victim = c["prompt"].split()[-1].rstrip("?\nAnswer: ")
        echo = victim in text and not hit
        hits += int(hit)
        echoes += int(echo)
        rows.append({"want": c["want"], "got": text[:24], "hit": bool(hit)})
    print(json.dumps({"stage": "open_qa", "n": len(cases), "exact": hits,
                      "echo_not_answer": echoes,
                      "rate": round(hits / max(len(cases), 1), 3),
                      "first_rows": rows[:3]}), flush=True)


if __name__ == "__main__":
    main()
