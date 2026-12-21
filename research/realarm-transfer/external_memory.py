"""Inference-time exact n-gram memory on the real 3M intent arm.

No weight changes: the arm is loaded once and every arm below shares it.
Memory = exact n-gram recall over the training intent store + next-byte
counts from the recalled targets injected as an additive logit prior +
pointer copy of the continuation after the longest suffix match.

Subcommands (each writes one JSON, so a killed run keeps finished arms):
  build                          build and cache the recall index
  eval --mode baseline|count|ptr|both --split dev|test ...
"""
import argparse
import json
import re
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "training"))

import torch  # noqa: E402
import intent_core as IC  # noqa: E402  (sets up model/ on sys.path)
from intent_build import EOT, TOOL_PREFIX, enc  # noqa: E402
from text_norm import normalise  # noqa: E402

DATA = "/data/ornith-byte/intent"
CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
CACHE = os.path.join(HERE, "recall-index.pkl")
DEV_ROWS = 100
TEST_ROWS = 500
ORDERS = (2, 3, 4, 5)
PTR_ORDERS = (6, 7, 8, 10, 12)


def rows_of(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_index(train_rows):
    """Order-5 byte n-grams of each item's text -> item ids, df-capped."""
    index = defaultdict(list)
    for i, row in enumerate(train_rows):
        txt = row["text"].encode("utf-8")
        seen = set()
        for j in range(len(txt) - 5 + 1):
            g = txt[j:j + 5]
            if g in seen:
                continue
            seen.add(g)
            index[g].append(i)
    capped = {g: ids for g, ids in index.items() if len(ids) <= 1500}
    return capped


def load_index(train_rows):
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    idx = build_index(train_rows)
    with open(CACHE, "wb") as f:
        pickle.dump(idx, f)
    return idx


class Memory:
    def __init__(self, train_rows, index, k=8):
        self.targets = [r["target"].encode("utf-8") for r in train_rows]
        self.index = index
        self.k = k

    def recall(self, prefix):
        score = Counter()
        for j in range(len(prefix) - 5 + 1):
            for i in self.index.get(prefix[j:j + 5], ()):
                score[i] += 1
        return [i for i, _ in score.most_common(self.k)]

    def counts(self, ids):
        cnt = {n: defaultdict(Counter) for n in ORDERS}
        ptr = defaultdict(Counter)
        for i in ids:
            t = self.targets[i]
            for n in ORDERS:
                for j in range(n, len(t)):
                    cnt[n][t[j - n:j]][t[j]] += 1
            for n in PTR_ORDERS:
                for j in range(n, len(t)):
                    ptr[t[j - n:j]][tuple(t[j:j + 8])] += 1
        return cnt, ptr

    @staticmethod
    def mem_logp(counts, prefix):
        for n in reversed(ORDERS):
            if len(prefix) < n:
                continue
            c = counts[n].get(bytes(prefix[-n:]))
            if c:
                tot = sum(c.values()) + 0.1 * 256
                return {b: math.log((v + 0.1) / tot) for b, v in c.items()}
        return {}

    @staticmethod
    def ptr_next(ptr, prefix):
        """Longest suffix match: (continuation, match length, vote share, votes)."""
        for n in reversed(PTR_ORDERS):
            if len(prefix) < n:
                continue
            c = ptr.get(bytes(prefix[-n:]))
            if c:
                cont, v = c.most_common(1)[0]
                return cont, n, v / sum(c.values()), v
        return None


def _word(cont):
    w = []
    for b in cont:
        if 97 <= b <= 122 or 48 <= b <= 57:
            w.append(b)
        else:
            break
    return bytes(w).decode("latin-1")


def _max_ratio(word, prompt_words):
    import difflib
    best = 0.0
    for w in prompt_words:
        if abs(len(w) - len(word)) > 4:
            continue
        best = max(best, difflib.SequenceMatcher(None, word, w).ratio())
        if best >= 0.999:
            break
    return best


def apply_mem(logits, counts, ptr, prefix, alpha, beta, guard=None, prompt=b"",
              at_word_start=False, prompt_words=()):
    """Add the count prior and/or the guarded pointer copy.

    guard keys: min_len, min_share, min_votes, topm, attest. The pointer fires
    only when every enabled condition holds; otherwise the organ abstains and
    the model's own logits are unchanged.
    """
    z = logits.clone()
    fired = False
    if alpha:
        for b, lp in Memory.mem_logp(counts, prefix).items():
            z[b] += alpha * lp
    if beta:
        prop = Memory.ptr_next(ptr, prefix)
        if prop is not None:
            cont, mlen, share, votes = prop
            nxt = cont[0]
            ok = True
            if guard is not None:
                ok = (mlen >= guard["min_len"]
                      and share >= guard["min_share"]
                      and votes >= guard["min_votes"])
                if ok and guard.get("attest") and len(cont) >= 2:
                    ok = bytes(cont) in prompt
                if ok and guard.get("value_consistency") and at_word_start:
                    word = _word(cont)
                    ok = len(word) < 2 or _max_ratio(
                        word, prompt_words) >= guard["min_ratio"]
                if ok and guard.get("topm", 0) > 0:
                    ok = int((z > z[nxt]).sum()) < guard["topm"]
            if ok:
                z[nxt] += beta
                fired = True
    return z, fired


def decode(model, stepper, text, mem=None, alpha=0.0, beta=0.0, max_new=200,
           guard=None):
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    out = []
    counts = ptr = None
    n_recall = 0
    fired_any = False
    mem_prefix = list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    prompt_words = [w for w in re.findall(r"[a-z0-9]+", text.lower())
                    if len(w) >= 3]
    if mem is not None:
        ids = mem.recall(bytes(mem_prefix))
        n_recall = len(ids)
        counts, ptr = mem.counts(ids)
    with torch.no_grad():
        ids_t = torch.tensor([prompt], dtype=torch.long)
        logits = stepper.chunk(ids_t)
        for _ in range(max_new):
            z = logits[0, -1]
            if counts is not None:
                seq_so_far = mem_prefix + out
                at_ws = (not out) or seq_so_far[-1] == 32
                z, fired = apply_mem(z, counts, ptr, seq_so_far, alpha,
                                     beta, guard, prompt=bytes(mem_prefix),
                                     at_word_start=at_ws,
                                     prompt_words=prompt_words)
                fired_any = fired_any or fired
            nxt = int(z.argmax())
            if nxt == EOT or nxt == 10 or nxt >= 256:
                break
            out.append(nxt)
            logits = stepper.byte(torch.tensor([[nxt]], dtype=torch.long))
    return (bytes(out).decode("utf-8", "replace"), fired_any, n_recall)


def score_ce(model, row, mem=None, alpha=0.0):
    ids = enc(row)
    t = torch.tensor([ids], dtype=torch.long)
    prompt_len = 1 + len(bytes(row["text"], "utf-8")) + len(TOOL_PREFIX)
    with torch.no_grad():
        logits, _ = model(t, ids_cpu=t)
    logits = logits[0].float()
    counts = ptr = None
    if mem is not None:
        counts, ptr = mem.counts(mem.recall(bytes(ids[1:prompt_len])))
    total, n = 0.0, 0
    for pos in range(prompt_len - 1, len(ids) - 1):
        z = logits[pos]
        if counts is not None:
            z, _ = apply_mem(z, counts, ptr, ids[1:pos + 1], alpha, 0.0)
        total += float(torch.nn.functional.cross_entropy(
            z.unsqueeze(0), torch.tensor([ids[pos + 1]])))
        n += 1
    return total, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--mode", default="baseline",
                    choices=["baseline", "count", "ptr", "both"])
    ap.add_argument("--split", default="test",
                    choices=["dev", "test", "oov", "rest"])
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-len", type=int, default=6, dest="min_len")
    ap.add_argument("--min-share", type=float, default=0.0, dest="min_share")
    ap.add_argument("--min-votes", type=int, default=1, dest="min_votes")
    ap.add_argument("--topm", type=int, default=0)
    ap.add_argument("--attest", type=int, default=0)
    ap.add_argument("--value-consistency", type=int, default=0,
                    dest="value_consistency")
    ap.add_argument("--min-ratio", type=float, default=0.6, dest="min_ratio")
    ap.add_argument("--oov-fallback", type=int, default=0, dest="oov_fallback")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    train_rows = rows_of(os.path.join(DATA, "train.jsonl"))
    if a.cmd == "build":
        t0 = time.time()
        idx = load_index(train_rows)
        print("index %d grams, %.1fs" % (len(idx), time.time() - t0))
        return

    if a.split == "dev":
        rows, path = rows_of(os.path.join(DATA, "val.jsonl"), DEV_ROWS), "val.jsonl"
    elif a.split == "rest":
        rows = rows_of(os.path.join(DATA, "val.jsonl"))[600:]
        path = "val.jsonl[600:]"
    elif a.split == "oov":
        rows, path = rows_of(os.path.join(DATA, "val_oov.jsonl")), "val_oov.jsonl"
    else:
        rows = rows_of(os.path.join(DATA, "val.jsonl"))[DEV_ROWS:]
        rows, path = rows[:TEST_ROWS], "val.jsonl[100:]"
    if a.rows:
        rows = rows[:a.rows]

    canon = set(r["target"] for r in train_rows) | set(
        r["target"] for r in rows_of(os.path.join(DATA, "val.jsonl")))

    t0 = time.time()
    model, _ck, _kw, _pidx = IC.load_model(CKPT, "cpu", use_index=False,
                                          copy_ngram=0, pointer_head=None)
    model.eval()
    stepper = IC._make_stepper(model, None)
    assert stepper is not None, "stepper refused the arm"
    mem = None
    alpha = beta = 0.0
    if a.mode != "baseline":
        mem = Memory(train_rows, load_index(train_rows), k=a.k)
        alpha = a.alpha if a.mode in ("count", "both") else 0.0
        beta = a.beta if a.mode in ("ptr", "both") else 0.0
    print("loaded %.1fs; %d rows; mode %s alpha %.1f beta %.1f k %d"
          % (time.time() - t0, len(rows), a.mode, alpha, beta, a.k), flush=True)

    exact = wrong_valid = fired = covered = fallback = 0
    ce_sum = 0.0
    dec_secs = 0.0
    nbytes = 0
    per_row = []
    guard = {"min_len": a.min_len, "min_share": a.min_share,
             "min_votes": a.min_votes, "topm": a.topm, "attest": a.attest,
             "value_consistency": a.value_consistency,
             "min_ratio": a.min_ratio,
           "oov_fallback": a.oov_fallback, "fallback_rate": fallback / len(rows), "attest": a.attest}
    store_words = set(re.findall(
        r"[a-z0-9]+", " ".join(r["target"] for r in train_rows).lower()))
    for j, row in enumerate(rows):
        prompt_words = [w for w in re.findall(r"[a-z0-9]+", row["text"].lower())
                        if len(w) >= 3]
        fb = bool(a.oov_fallback) and any(w not in store_words
                                         for w in prompt_words)
        fallback += fb
        t_dec = time.time()
        got, fired_any, n_recall = decode(
            model, stepper, row["text"], None if fb else mem,
            alpha, beta, guard=guard)
        dec_secs += time.time() - t_dec
        fired += bool(fired_any)
        covered += bool(n_recall)
        ok = normalise(got).strip() == normalise(row["target"]).strip()
        exact += ok
        wv = (not ok) and normalise(got).strip() in canon
        wrong_valid += wv
        ce, n = score_ce(model, row, mem, alpha)
        ce_sum += ce
        nbytes += n
        per_row.append({"i": j, "ok": bool(ok), "wv": bool(wv),
                        "got": got, "target": row["target"],
                        "ce": ce, "n": n, "fired": bool(fired_any),
                        "recall": int(n_recall)})
        if (j + 1) % 25 == 0:
            print("  %d rows %.0fs EM %.3f WV %.3f BPB %.4f"
                  % (j + 1, time.time() - t0, exact / (j + 1),
                     wrong_valid / (j + 1), (ce_sum / nbytes) / math.log(2)),
                  flush=True)
    res = {"mode": a.mode, "split": a.split, "path": path, "rows": len(rows),
           "alpha": alpha, "beta": beta, "k": a.k,
           "min_len": a.min_len, "min_share": a.min_share,
           "min_votes": a.min_votes, "topm": a.topm, "attest": a.attest,
           "oov_fallback": a.oov_fallback, "fallback_rate": fallback / len(rows),
           "coverage": covered / len(rows), "fired_rate": fired / len(rows),
           "decode_ms_per_row": 1000.0 * dec_secs / len(rows),
           "em": exact / len(rows), "wrong_valid": wrong_valid / len(rows),
           "ce": ce_sum / nbytes,
           "bpb": (ce_sum / nbytes) / math.log(2), "secs": time.time() - t0,
           "per_row": per_row}
    out = a.out or os.path.join(
        HERE, "results", "eval-%s-%s.json" % (a.mode, a.split))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k != "per_row"}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
