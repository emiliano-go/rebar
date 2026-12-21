"""Serving wrapper for the real-arm external memory organ (k=2 default).

The product contract is `organ.decoder.decode(text) -> canonical command`.
This module keeps that contract and adds the external-memory decode plus the
OOV warning / fallback fields the UX needs:

    serve(text) -> {
        "command": str,          # memory-assisted decode (the organ)
        "fallback_command": str, # plain arm decode, computed lazily
        "oov_warning": bool,     # a prompt word is absent from the store
        "fired": bool,           # the pointer changed at least one byte
        "coverage": int,         # recalled store items for this prompt
        "latency_ms": float,
    }

It does NOT edit organ/decoder.py or any product file: it is an adapter that
can be called beside the existing decoder, and the hook point for a product
change is documented in the report. No weights change.

Policy evaluation reuses the saved per-row JSONs (no model runs):
    python serving_organ.py policy
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import external_memory as X  # noqa: E402
import intent_core as IC  # noqa: E402


class ServingOrgan:
    def __init__(self, k=2, ckpt=X.CKPT):
        self.train_rows = X.rows_of(os.path.join(X.DATA, "train.jsonl"))
        self.index = X.load_index(self.train_rows)
        self.mem = X.Memory(self.train_rows, self.index, k=k)
        self.model, _ck, _kw, _pidx = IC.load_model(
            ckpt, "cpu", use_index=False, copy_ngram=0, pointer_head=None)
        self.model.eval()
        self.stepper = IC._make_stepper(self.model, None)
        self.store_words = set(re.findall(
            r"[a-z0-9]+",
            " ".join(r["target"] for r in self.train_rows).lower()))

    def oov_warning(self, text):
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3]
        return any(w not in self.store_words for w in words)

    def serve(self, text, beta=3.0, with_fallback=True):
        t0 = time.time()
        warn = self.oov_warning(text)
        cmd, fired, n_recall = X.decode(self.model, self.stepper, text,
                                       self.mem, 0.0, beta)
        fallback = ""
        if with_fallback and warn:
            fallback, _, _ = X.decode(self.model, self.stepper, text, None)
        return {"command": cmd, "fallback_command": fallback,
                "oov_warning": warn, "fired": bool(fired),
                "coverage": int(n_recall),
                "latency_ms": round(1000 * (time.time() - t0), 1)}


def _split_rows(name, data_dir=X.DATA):
    val = X.rows_of(os.path.join(data_dir, "val.jsonl"))
    if name == "test":
        return val[100:600]
    if name == "rest":
        return val[600:]
    if name == "dev":
        return val[:100]
    return X.rows_of(os.path.join(data_dir, "val_oov.jsonl"))


def _load(path):
    with open(path) as f:
        return json.load(f)


def policy(args):
    """Offline UX policy table from saved per-row results (no model runs)."""
    organ = ServingOrgan(k=2)
    runs = {
        "test": ("test-ptr-b3-k2.json", "test-baseline.json", "test"),
        "rest": ("rest-ptr-b3-k2.json", "rest-baseline.json", "rest"),
        "oov": ("oovdet-oov-k2ung.json", "oov-baseline.json", "oov"),
    }
    out = {}
    for split, (mem_f, base_f, rows_name) in runs.items():
        rows = _split_rows(rows_name)
        mem = _load(os.path.join(HERE, "results", mem_f))
        base = _load(os.path.join(HERE, "results", base_f))
        m = {r["i"]: r for r in mem["per_row"]}
        b = {r["i"]: r for r in base["per_row"]}
        n = min(len(rows), len(m), len(b))
        warn = [organ.oov_warning(rows[i]["text"]) for i in range(n)]
        pol = {
            "memory": [m[i]["ok"] for i in range(n)],
            "always_fallback": [b[i]["ok"] for i in range(n)],
            "auto_fallback": [(b[i]["ok"] if warn[i] else m[i]["ok"])
                              for i in range(n)],
        }
        wv = {
            "memory": sum(m[i]["wv"] for i in range(n)) / n,
            "always_fallback": sum(b[i]["wv"] for i in range(n)) / n,
            "auto_fallback": sum(
                (b[i]["wv"] if warn[i] else m[i]["wv"]) for i in range(n)) / n,
        }
        out[split] = {"rows": n,
                      "warn_rate": sum(warn) / n,
                      "em": {k: sum(v) / n for k, v in pol.items()},
                      "wv": wv}
        print(split, json.dumps(out[split]))
    path = os.path.join(HERE, "results", "serving-policy.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "policy"])
    ap.add_argument("--text", default="")
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "policy":
        policy(a)
    else:
        organ = ServingOrgan(k=a.k)
        print(json.dumps(organ.serve(a.text)))


if __name__ == "__main__":
    main()
