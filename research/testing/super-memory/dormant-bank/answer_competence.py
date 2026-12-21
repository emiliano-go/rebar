"""Competence control for the zero-training addressing probe.

The addressing probe asks whether a fact's routing signature can be
retrieved by its query.  A null there only means something if the arm can
use the fact at all, so this measures the answer probability of the correct
value byte at the query's final position, with and without the fact in
context.  If neither condition beats chance, the arm cannot do the task and
the addressing null is uninformative about memory that would exist with
training.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "model"))

import dormant_bank_probe as P  # noqa: E402
from loader import load_arm  # noqa: E402


def value_nll(model, texts, values):
    nll, top1 = [], []
    for text, value in zip(texts, values):
        ids = torch.tensor([[b for b in text.encode()]])
        with torch.no_grad():
            logits = model(ids)[0]
        lp = F.log_softmax(logits[0, -1].float(), -1)
        nll.append(-float(lp[ord(value)]))
        top1.append(chr(int(lp.argmax())))
    return nll, top1


def main():
    ckpt = os.environ.get("REBAR_INTENT_CKPT", "")
    if not ckpt:
        sys.exit("set REBAR_INTENT_CKPT")
    torch.set_num_threads(int(os.environ.get("REBAR_THREADS", "8")))
    model, _ = load_arm(ckpt)
    nll_q, top_q = value_nll(model, P.QUERIES, P.VALUES)
    nll_c, top_c = value_nll(model, P.QUERIES_CTX, P.VALUES)
    out = {
        "n": len(P.VALUES),
        "mean_nll_query_only": sum(nll_q) / len(nll_q),
        "mean_nll_with_fact": sum(nll_c) / len(nll_c),
        "exact_query_only": sum(t == v for t, v in zip(top_q, P.VALUES)),
        "exact_with_fact": sum(t == v for t, v in zip(top_c, P.VALUES)),
        "nll_with_fact": nll_c,
        "top1_with_fact": top_c,
        "values": P.VALUES,
    }
    path = os.path.join(HERE, "answer-competence.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("nll_with_fact", "top1_with_fact")},
                     indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
