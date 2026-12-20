#!/usr/bin/env python3
"""Finding 13 - outcome-credited prefix eviction, offline replay.

This is an offline replay over saved LongMemEval rows and the saved judge
labels.  No model is loaded and no server is contacted: every answer outcome
is the one already recorded, so the replay measures the *cache policy* only.

Data
----
``research/lme_llm_judge/qa_bench_main_full_local.json`` - 500 LME rows, each
with ``n_sessions``, ``answer_session_ids``, ``ingests[*].bytes`` and the local
judge label.  ``research/lme_llm_judge/results_pass1.json`` - the independent
LLM-judge labels for 120 of those rows.

A row is one session chain.  Every session listed for a row is an evidence
session in this run (``n_sessions == len(answer_session_ids)`` and
``noise_sessions == 0``), so every page of the chain is on the answer's
critical path.  Pages are 4096-byte prefix-cache pages (the shipped
``PrefixCache`` page size); a row's page count is
``max(n_sessions, round(ingest_bytes / 4096))`` split evenly over its
sessions.  The 500 chains are 3410 unique pages, which is what makes
2000/3000 tight and 6000 ample.

Answer value
------------
``v(row) = 1`` when the answer is correct.  The independent judge label is
used where it exists.  Elsewhere the local proxy label is used and scaled by
a confidence: the per-type agreement between the independent and local
labels measured on the 120 judged rows (Laplace smoothed).  The confidence
gate accepts an update only when confidence >= ``--gate``.

Trace
-----
Five epochs over the 500 rows.  In an epoch all rows advance in lockstep
rounds: round ``k <= S`` ingests session ``k`` (the turn re-reads the whole
prefix through that session), round ``S + 1`` asks the saved question (the
turn re-reads the full chain and observes the outcome).  Rows are shuffled
inside every round.  This keeps hundreds of chains live at once, which is the
only way a 3410-page working set produces eviction pressure at 2000 pages.

Policies
--------
``lru``              least recently used page
``lfu``              least frequently used page ("hit-max")
``outcome``          counterfactual/support credit, gated, chain-grouped,
                     suffix-first, with an exploration bonus
``outcome-nogate``   same, gate disabled
``outcome-strict``   leave-one-out credit: only fully preserved answer turns
                     update a chain
``outcome-shuffled`` same as ``outcome`` with the value labels shuffled
                     (null control)
``oracle``           chain-grouped eviction by the true value label
``outcome-ungrouped``same as ``outcome`` but page-level eviction

Run from the repo root:
  TMPDIR=/data/agent-work/tmp python3 \
    research/testing/super-decode/outcome-eviction/replay.py \
    --out research/testing/super-decode/outcome-eviction/metrics.json
"""
import argparse
import heapq
import json
import math
import os
import random
import statistics
import sys
from collections import OrderedDict, defaultdict

PAGE_BYTES = 4096
PAGE_TOKENS = 4096          # byte-level decoder: one token per byte
EPOCHS = 5
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
POLICIES = ("lru", "lfu", "grouped-lru", "outcome", "outcome-local",
            "outcome-nogate", "outcome-strict", "outcome-shuffled", "oracle",
            "outcome-ungrouped", "random", "shortest-first")
ALPHA = 0.4                  # credit step
DECAY = 0.85                # per-epoch decay of w
EXPLORE = 0.05              # exploration bonus scale
GATE = 0.75                 # confidence threshold

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.path.join(REPO, "research", "lme_llm_judge",
                   "qa_bench_main_full_local.json")
JUDGE = os.path.join(REPO, "research", "lme_llm_judge", "results_pass1.json")


# ---- workload ----------------------------------------------------------

class Row:
    __slots__ = ("index", "qid", "type", "sessions", "chain", "value",
                 "local_value", "indep_value", "conf", "type_conf",
                 "label_source", "prefix")

    def __init__(self, index, qid, typ, sessions, chain, value, conf, source):
        self.index = index
        self.qid = qid
        self.type = typ
        self.sessions = sessions
        self.chain = chain                 # tuple of page ids
        self.value = value
        self.local_value = 0
        self.indep_value = None
        self.conf = conf
        self.type_conf = conf
        self.label_source = source
        self.prefix = []                   # prefix[k] = pages after k sessions


def _ingest_bytes(row):
    return sum(i.get("bytes", 0) for i in row.get("ingests", [])
               if isinstance(i, dict))


def load_rows(data_path=DATA, judge_path=JUDGE):
    full = json.load(open(data_path))["rows"]
    judged = {r["qid"]: r for r in json.load(open(judge_path))["rows"]}
    by_qid = {r["qid"]: r for r in full}
    agree = defaultdict(lambda: [0, 0])
    for qid, jr in judged.items():
        t = by_qid[qid]["type"]
        agree[t][1] += 1
        if jr["indep_label"] == jr["local_label"]:
            agree[t][0] += 1
    conf_by_type = {t: (a + 1.0) / (n + 2.0) for t, (a, n) in agree.items()}

    rows = []
    page = 0
    for i, r in enumerate(full):
        qid = r["qid"]
        typ = r["type"]
        sessions = max(1, int(r["n_sessions"]))
        total = max(sessions, int(round(_ingest_bytes(r) / PAGE_BYTES)))
        base, rem = divmod(total, sessions)
        counts = [base + (1 if s < rem else 0) for s in range(sessions)]
        # A zero-page session would make the chain shorter than n_sessions.
        counts = [max(1, c) for c in counts]
        chain = tuple(range(page, page + sum(counts)))
        page += len(chain)
        jr = judged.get(qid)
        local_value = 1 if r.get("judge_label") else 0
        if jr is not None:
            value = 1 if jr["indep_label"] == "yes" else 0
            conf, source = 1.0, "independent"
        else:
            value = local_value
            conf, source = conf_by_type.get(typ, 0.5), "local"
        row = Row(i, qid, typ, sessions, chain, value, conf, source)
        row.local_value = local_value
        row.indep_value = (None if jr is None
                           else 1 if jr["indep_label"] == "yes" else 0)
        row.type_conf = conf_by_type.get(typ, 0.5)
        acc = 0
        for c in counts:
            acc += c
            row.prefix.append(chain[:acc])
        rows.append(row)
    return rows, conf_by_type


# ---- cache -------------------------------------------------------------

class Cache:
    """A prefix-page cache with one pluggable eviction policy."""

    def __init__(self, policy, capacity, rows, seed, shuffled_value=None,
                 gate=GATE, explore=EXPLORE, alpha=ALPHA, decay=DECAY):
        self.policy = policy
        self.capacity = capacity
        self.rows = rows
        self.rng = random.Random(seed)
        self.shuffled_value = shuffled_value or {}
        self.gate = gate
        self.explore = explore
        self.alpha = alpha
        self.decay_rate = decay

        n_pages = sum(len(r.chain) for r in rows)
        self.page_chain = [-1] * n_pages
        self.page_idx = [0] * n_pages
        for r in rows:
            for i, p in enumerate(r.chain):
                self.page_chain[p] = r.index
                self.page_idx[p] = i

        self.resident = {}                 # page -> True
        self.chain_live = defaultdict(set)  # chain -> resident pages
        self.last = defaultdict(int)
        self.freq = defaultdict(int)
        self.nacc = defaultdict(int)
        self.w = defaultdict(float)

        self.clock = 0
        self.hits = self.misses = self.evictions = 0

        # LRU list
        self.lru = OrderedDict()
        # lazy heaps
        self.page_ver = defaultdict(int)
        self.page_heap = []
        self.chain_ver = defaultdict(int)
        self.chain_heap = []

    # -- keys ------------------------------------------------------------
    def _page_score(self, p):
        if self.policy == "outcome-ungrouped":
            return (self.w[p] + self.explore / math.sqrt(self.nacc[p]),
                    self.last[p])
        raise AssertionError(self.policy)

    def _chain_score(self, c):
        pages = self.chain_live.get(c)
        if not pages:
            return None
        if self.policy == "oracle":
            return (self.rows[c].value, max(self.last[p] for p in pages))
        if self.policy == "grouped-lru":
            return (max(self.last[p] for p in pages),)
        if self.policy == "shortest-first":
            return (-len(self.rows[c].chain),
                    max(self.last[p] for p in pages))
        vals = [(self.w[p] + self.explore / math.sqrt(self.nacc[p]),
                 self.last[p]) for p in pages]
        mean = sum(v for v, _ in vals) / len(vals)
        return (mean, max(l for _, l in vals))

    def _push_page(self, p):
        self.page_ver[p] += 1
        if self.policy == "lru":
            key = (self.last[p],)
        elif self.policy == "lfu":
            key = (self.freq[p], self.last[p])
        elif self.policy == "outcome-ungrouped":
            key = self._page_score(p)
        else:
            return
        heapq.heappush(self.page_heap, (key, self.page_ver[p], p))

    def _push_chain(self, c):
        if self.policy not in ("outcome", "outcome-local", "outcome-nogate",
                               "outcome-strict", "outcome-shuffled", "oracle",
                               "grouped-lru", "shortest-first"):
            return
        key = self._chain_score(c)
        if key is None:
            return
        self.chain_ver[c] += 1
        heapq.heappush(self.chain_heap, (key, self.chain_ver[c], c))

    # -- access ----------------------------------------------------------
    def access(self, p):
        self.clock += 1
        self.nacc[p] += 1
        c = self.page_chain[p]
        if p in self.resident:
            self.hits += 1
            self.freq[p] += 1
            self.last[p] = self.clock
            if self.policy == "lru":
                self.lru.move_to_end(p)
            else:
                self._push_page(p)
                self._push_chain(c)
        else:
            self.misses += 1
            self.resident[p] = True
            self.chain_live[c].add(p)
            self.freq[p] = 1
            self.last[p] = self.clock
            if self.policy == "lru":
                self.lru[p] = None
            else:
                self._push_page(p)
                self._push_chain(c)
        while len(self.resident) > self.capacity:
            self._evict_one()

    # -- eviction --------------------------------------------------------
    def _victim_page(self):
        if self.policy == "lru":
            p, _ = self.lru.popitem(last=False)
            return p
        if self.policy == "random":
            p = self.rng.choice(list(self.resident))
            return p
        while self.page_heap:
            _, ver, p = self.page_heap[0]
            if self.page_ver[p] != ver or p not in self.resident:
                heapq.heappop(self.page_heap)
                continue
            heapq.heappop(self.page_heap)
            if self.policy == "lru":
                self.lru.pop(p, None)
            return p
        raise RuntimeError("empty page heap")

    def _victim_chain(self):
        while self.chain_heap:
            _, ver, c = self.chain_heap[0]
            if self.chain_ver[c] != ver or not self.chain_live.get(c):
                heapq.heappop(self.chain_heap)
                continue
            heapq.heappop(self.chain_heap)
            return c
        raise RuntimeError("empty chain heap")

    def _drop(self, p):
        c = self.page_chain[p]
        del self.resident[p]
        self.chain_live[c].discard(p)
        if self.policy == "lru":
            self.lru.pop(p, None)
        self._push_page(p)
        self._push_chain(c)
        self.evictions += 1

    def _evict_one(self):
        if self.policy in ("outcome", "outcome-local", "outcome-nogate",
                           "outcome-strict", "outcome-shuffled", "oracle",
                           "grouped-lru", "shortest-first"):
            c = self._victim_chain()
            pages = self.chain_live[c]
            # suffix first: the tail is useless without the prefix
            victim = max(pages, key=lambda p: self.page_idx[p])
            self._drop(victim)
        else:
            self._drop(self._victim_page())

    # -- outcome credit --------------------------------------------------
    def observe(self, row, resident_before, preserved):
        if self.policy not in ("outcome", "outcome-local", "outcome-nogate",
                               "outcome-strict", "outcome-shuffled"):
            return
        if self.policy == "outcome-local":
            if row.type_conf < self.gate:
                return
        elif row.conf < self.gate and self.policy != "outcome-nogate":
            return
        value = row.local_value if self.policy == "outcome-local" else row.value
        if self.policy == "outcome-shuffled":
            value = self.shuffled_value[row.index]
        frac = len(resident_before) / len(row.chain)
        if self.policy == "outcome-strict":
            if not preserved:
                return
            signal = 1.0 if value else -1.0
        else:
            signal = (1.0 if value else -1.0) * frac
        if self.policy == "outcome-local":
            scale = row.type_conf
        elif self.policy == "outcome-nogate":
            scale = 1.0
        else:
            scale = row.conf
        share = self.alpha * signal * scale / len(row.chain)
        for p in resident_before:
            self.w[p] = (1 - self.alpha) * self.w[p] + share
            self._push_page(p)
            self._push_chain(self.page_chain[p])

    def decay(self):
        for p in self.w:
            self.w[p] *= self.decay_rate
        for c in list(self.chain_live):
            self._push_chain(c)


# ---- credit quality ----------------------------------------------------

def chain_auc(cache, rows, independent=False):
    """AUC of the learned chain credit for separating correct answers.

    Independent-only AUC is the honest one: the credit is learned mostly from
    local labels, so scoring it against the same local labels would be
    circular.  ``None`` when a policy has no learned credit.
    """
    if cache.policy not in ("outcome", "outcome-local", "outcome-nogate",
                            "outcome-strict", "outcome-shuffled"):
        return None
    scored = []
    for r in rows:
        if independent and r.label_source != "independent":
            continue
        vals = [cache.w[p] for p in r.chain]
        label = r.indep_value if independent else r.value
        scored.append((sum(vals) / len(vals), label))
    pos = [s for s, v in scored if v == 1]
    neg = [s for s, v in scored if v == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
               for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


# ---- replay ------------------------------------------------------------

def run(rows, policy, capacity, seed, epochs=EPOCHS):
    shuffled = {}
    if policy == "outcome-shuffled":
        vals = [r.value for r in rows]
        random.Random(seed).shuffle(vals)
        shuffled = {r.index: vals[r.index] for r in rows}
    cache = Cache(policy, capacity, rows, seed, shuffled_value=shuffled)
    per_epoch = []
    for epoch in range(epochs):
        st = {"hits": 0, "misses": 0, "answers": 0, "preserved": 0,
              "correct": 0, "correct_preserved": 0, "prefill_tokens": 0,
              "evictions": 0, "indep_answers": 0, "indep_correct": 0,
              "indep_correct_preserved": 0, "correct_frac_sum": 0.0,
              "correct_frac_n": 0}
        max_s = max(r.sessions for r in rows)
        for k in range(1, max_s + 2):
            live = [r for r in rows if k <= r.sessions + 1]
            random.Random("%d:%d:%d" % (seed, epoch, k)).shuffle(live)
            for r in live:
                if k <= r.sessions:
                    pages = r.prefix[k - 1]
                    for p in pages:
                        cache.access(p)
                else:
                    resident_before = {p for p in r.chain if p in cache.resident}
                    preserved = len(resident_before) == len(r.chain)
                    for p in r.chain:
                        cache.access(p)
                    cache.observe(r, resident_before, preserved)
                    st["answers"] += 1
                    st["preserved"] += int(preserved)
                    st["correct"] += r.value
                    st["correct_preserved"] += int(preserved and r.value)
                    if r.value:
                        st["correct_frac_sum"] += len(resident_before) / len(r.chain)
                        st["correct_frac_n"] += 1
                    if r.label_source == "independent":
                        st["indep_answers"] += 1
                        st["indep_correct"] += r.value
                        st["indep_correct_preserved"] += int(preserved and r.value)
        st["hits"] = cache.hits
        st["misses"] = cache.misses
        st["evictions"] = cache.evictions
        st["prefill_tokens"] = cache.misses * PAGE_TOKENS
        st["hit_rate"] = cache.hits / max(1, cache.hits + cache.misses)
        st["preserved_rate"] = st["preserved"] / max(1, st["answers"])
        st["correct_preserved_rate"] = (st["correct_preserved"] /
                                        max(1, st["correct"]))
        st["preserved_per_1k_pages"] = (st["correct_preserved"] /
                                       capacity * 1000.0)
        st["prefill_per_preserved"] = (st["prefill_tokens"] /
                                       max(1, st["correct_preserved"]))
        st["resident_end"] = len(cache.resident)
        per_epoch.append(st)
        cache.decay()
    out = {"policy": policy, "capacity": capacity, "seed": seed,
           "epochs": per_epoch}
    for key in ("hits", "misses", "evictions", "prefill_tokens"):
        out[key] = sum(e[key] for e in per_epoch)
    out["hit_rate"] = out["hits"] / max(1, out["hits"] + out["misses"])
    out["preserved"] = sum(e["preserved"] for e in per_epoch)
    out["answers"] = sum(e["answers"] for e in per_epoch)
    out["correct"] = sum(e["correct"] for e in per_epoch)
    out["correct_preserved"] = sum(e["correct_preserved"] for e in per_epoch)
    out["preserved_rate"] = out["preserved"] / max(1, out["answers"])
    out["correct_preserved_rate"] = (out["correct_preserved"] /
                                    max(1, out["correct"]))
    out["preserved_per_1k_pages"] = (out["correct_preserved"] /
                                    capacity * 1000.0)
    out["prefill_per_preserved"] = (out["prefill_tokens"] /
                                   max(1, out["correct_preserved"]))
    out["correct_page_frac"] = (sum(e["correct_frac_sum"] for e in per_epoch) /
                                max(1, sum(e["correct_frac_n"]
                                           for e in per_epoch)))
    out["indep_answers"] = sum(e["indep_answers"] for e in per_epoch)
    out["indep_correct"] = sum(e["indep_correct"] for e in per_epoch)
    out["indep_correct_preserved"] = sum(e["indep_correct_preserved"]
                                        for e in per_epoch)
    out["indep_correct_preserved_rate"] = (
        out["indep_correct_preserved"] / max(1, out["indep_correct"]))
    out["auc_all"] = chain_auc(cache, rows, independent=False)
    out["auc_indep"] = chain_auc(cache, rows, independent=True)
    # steady state: epochs 2..N (epoch 1 is credit warm-up)
    steady = per_epoch[1:]
    out["steady"] = {
        "hit_rate": sum(e["hits"] for e in steady) /
                    max(1, sum(e["hits"] + e["misses"] for e in steady)),
        "preserved_rate": sum(e["preserved"] for e in steady) /
                          max(1, sum(e["answers"] for e in steady)),
        "correct_preserved": sum(e["correct_preserved"] for e in steady),
        "correct": sum(e["correct"] for e in steady),
        "correct_preserved_rate": sum(e["correct_preserved"] for e in steady) /
                                  max(1, sum(e["correct"] for e in steady)),
        "preserved_per_1k_pages": sum(e["correct_preserved"] for e in steady) /
                                  capacity * 1000.0,
        "prefill_per_preserved": sum(e["prefill_tokens"] for e in steady) /
                                 max(1, sum(e["correct_preserved"]
                                            for e in steady)),
        "indep_correct_preserved_rate": sum(
            e["indep_correct_preserved"] for e in steady) /
            max(1, sum(e["indep_correct"] for e in steady)),
        "correct_page_frac": sum(e["correct_frac_sum"] for e in steady) /
                             max(1, sum(e["correct_frac_n"] for e in steady)),
        "evictions": sum(e["evictions"] for e in steady),
    }
    out["resident_end"] = per_epoch[-1]["resident_end"]
    out["final_w"] = None
    return out


def median_range(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"median": round(statistics.median(vals), 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacities", default="2000,3000,6000")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--judge", default=JUDGE)
    args = ap.parse_args(argv)

    rows, conf_by_type = load_rows(args.data, args.judge)
    caps = [int(x) for x in args.capacities.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    pols = [x for x in args.policies.split(",") if x]

    env = {
        "data": os.path.relpath(args.data, REPO),
        "judge": os.path.relpath(args.judge, REPO),
        "rows": len(rows),
        "pages": sum(len(r.chain) for r in rows),
        "value_positive": sum(r.value for r in rows),
        "independent_labels": sum(1 for r in rows
                                  if r.label_source == "independent"),
        "conf_by_type": {k: round(v, 4) for k, v in sorted(conf_by_type.items())},
        "gate": GATE, "alpha": ALPHA, "decay": DECAY, "explore": EXPLORE,
        "page_bytes": PAGE_BYTES, "page_tokens": PAGE_TOKENS,
        "epochs": args.epochs, "seeds": seeds, "capacities": caps,
        "policies": pols,
    }
    runs = []
    for cap in caps:
        for pol in pols:
            for seed in seeds:
                runs.append(run(rows, pol, cap, seed, epochs=args.epochs))
    agg = defaultdict(lambda: defaultdict(list))
    for r in runs:
        key = (r["capacity"], r["policy"])
        for k in ("hit_rate", "preserved_rate", "correct_preserved_rate",
                  "preserved_per_1k_pages", "prefill_per_preserved",
                  "evictions", "resident_end", "indep_correct_preserved_rate",
                  "auc_all", "auc_indep", "correct_page_frac"):
            agg[key][k].append(r[k])
        for k in ("hit_rate", "preserved_rate", "correct_preserved_rate",
                  "preserved_per_1k_pages", "prefill_per_preserved",
                  "evictions", "indep_correct_preserved_rate",
                  "correct_page_frac"):
            agg[key]["steady_" + k].append(r["steady"][k])

    table = {}
    for (cap, pol), vals in agg.items():
        table.setdefault(str(cap), {})[pol] = {k: median_range(v)
                                              for k, v in vals.items()}
    out = {"environment": env, "aggregate": table,
           "runs": [{k: v for k, v in r.items() if k != "final_w"}
                    for r in runs]}
    checks = {
        "no_evictions_at_6000": all(r["evictions"] == 0 for r in runs
                                   if r["capacity"] == 6000),
        "all_preserved_at_6000": all(abs(r["preserved_rate"] - 1.0) < 1e-12
                                    for r in runs if r["capacity"] == 6000),
        "hits_plus_misses": all(r["hits"] + r["misses"] > 0 for r in runs),
        "resident_within_capacity": all(r["resident_end"] <= r["capacity"]
                                        for r in runs),
    }
    out["checks"] = checks
    text = json.dumps(out, indent=1)
    if args.out:
        open(args.out, "w").write(text + "\n")
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("capacity,policy,hit_rate,preserved_rate,"
                    "correct_preserved_rate,preserved_per_1k_pages,"
                    "prefill_per_preserved,evictions\n")
            for cap in caps:
                for pol in pols:
                    a = table[str(cap)][pol]
                    f.write("%d,%s,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f\n" % (
                        cap, pol, a["hit_rate"]["median"],
                        a["preserved_rate"]["median"],
                        a["correct_preserved_rate"]["median"],
                        a["preserved_per_1k_pages"]["median"],
                        a["prefill_per_preserved"]["median"],
                        a["evictions"]["median"]))

    print("pages %d rows %d value+ %d independent %d" % (
        env["pages"], env["rows"], env["value_positive"],
        env["independent_labels"]))
    print("conf by type %s" % env["conf_by_type"])
    print("checks %s" % checks)
    hdr = ("cap  policy              hit    pres   vpres  v/1k  pre/v  evict")
    print(hdr)
    for cap in caps:
        for pol in pols:
            a = table[str(cap)][pol]
            print("%-5d %-17s %.3f  %.3f  %.3f  %5.1f  %6.0f  %6.0f" % (
                cap, pol, a["hit_rate"]["median"],
                a["preserved_rate"]["median"],
                a["correct_preserved_rate"]["median"],
                a["preserved_per_1k_pages"]["median"],
                a["prefill_per_preserved"]["median"],
                a["evictions"]["median"]))
    if args.out:
        print("wrote %s" % args.out)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
