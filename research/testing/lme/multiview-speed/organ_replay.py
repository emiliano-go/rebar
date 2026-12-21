#!/usr/bin/env python3
"""Offline replay of organ strategies over real captured calls.

Runs N LME cases in-process, captures every question-path build_pool input
(question, engine, ctx copy, base answer), then re-runs each strategy on a
fresh ctx copy.  Strategies combine a view-set policy with implementation
patches (memoized demands, cached turn features for support), so several
approaches are compared on the very same calls in one process: no host-load
noise between arms, and no benchmark re-run.

Accuracy proxies per arm: EM of the selected value, gold present in the pool,
selection changes against the shipped default.
"""
import argparse
import collections
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)
if os.environ.get("REBAR_MCP_HOME"):
    sys.path.insert(0, os.environ["REBAR_MCP_HOME"])
os.environ["REBAR_TOTEM"] = "0"

import longmemeval_run as L  # noqa: E402
from rebar_mcp_server import testing  # noqa: E402
from organ.consumer import multiview as MV  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "organ", "consumer"))
try:  # the server imports consumer_extract flat, so it holds this copy
    import multiview as MV_FLAT  # noqa: E402
except ImportError:
    MV_FLAT = MV

CAPTURED = []
COMP = collections.Counter()


# ------------------------------------------------------------------ capture
def _wrap(module):
    orig = module.maybe_answer

    def _capture(q, engine, ctx, base, depth=False):
        result = orig(q, engine, ctx, base, depth=depth)
        if not module.is_teaching(q) and isinstance(ctx, dict):
            CAPTURED.append({"q": q, "L": engine, "ctx": dict(ctx),
                             "base": base, "result": result})
        return result

    module.maybe_answer = _capture


_wrap(MV)
if MV_FLAT is not MV:
    _wrap(MV_FLAT)


# ---------------------------------------------------------------- patches
def _patch_support():
    """Cache per-turn features; same predicate, same order, no retokenizing."""
    cache = {}

    def features(turns):
        entry = cache.get(id(turns))
        if entry is not None and entry[0] is turns:
            return entry[1]
        feats = []
        for turn in turns:
            text = str(turn.get("text") or "")
            feats.append((text, frozenset(MV._numbers(text)),
                          frozenset(MV._stems(text))))
        cache[id(turns)] = (turns, feats)
        return feats

    def support(value, turns, limit=MV.MAX_SUPPORT):
        value = str(value or "")
        if not value or not turns:
            return []
        nums = MV._numbers(value)
        toks = MV._terms(value)
        out = []
        for text, tnums, tstems in features(turns):
            if not text:
                continue
            if nums and all(n in tnums for n in nums):
                out.append(text)
            elif toks and len(toks & tstems) / float(len(toks)) >= 0.6:
                out.append(text)
            if len(out) >= limit:
                break
        return out

    MV._support_text = support


def _patch_demands():
    cache = {}
    orig = MV.demands

    def demands(question):
        q = str(question or "")
        if q in cache:
            return cache[q]
        if len(cache) > 64:
            cache.clear()
        cache[q] = orig(question)
        return cache[q]

    MV.demands = demands


PATCHES = {"support": _patch_support, "demands": _patch_demands}
ATTR = {"support": "_support_text", "demands": "demands"}


# ---------------------------------------------------------------- strategies
TRIM4 = frozenset({"reader", "aggregate", "synthesis", "state"})
TRIM6 = frozenset({"reader", "aggregate", "synthesis", "state", "elapsed",
                   "consensus"})

def _build_parallel(q, L, ctx, base, views, workers=4):
    """Same pool as build_pool, views run concurrently in threads.

    Threads can overlap only the parts of a view that release the GIL (the
    Rust organ calls and file reads); pure-Python ranking stays serialized.
    This is the "parallel views" approach measured against sequential.
    """
    pool = MV.Pool(base=base)
    if not views:
        return pool
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {}
        for name in MV.VIEWS:
            if name not in views or name not in MV.VIEW_TABLE:
                continue
            futures[name] = ex.submit(MV.VIEW_TABLE[name], q, L, ctx, base)
        cands = []
        for name, fut in futures.items():
            t0 = time.perf_counter()
            try:
                got = fut.result() or []
                pool.views[name] = len(got)
            except Exception as why:
                pool.views[name] = "error: %s" % (str(why)[:120])
                pool.timing[name] = round(
                    (time.perf_counter() - t0) * 1000.0, 1)
                continue
            pool.timing[name] = round((time.perf_counter() - t0) * 1000.0, 1)
            cands.extend(c for c in got if c is not None)
    cands = MV._dedupe(cands)
    for cand in cands:
        try:
            MV.verify(cand, q, ctx)
        except Exception:
            cand.ok = bool(cand.support)
        if cand.verdict == "accept":
            cand.confidence = min(1.0, cand.confidence + 0.1)
        elif cand.verdict == "reject":
            cand.confidence = max(0.0, cand.confidence - 0.15)
        cand.confidence = min(1.0, cand.confidence
                              + 0.05 * (len(cand.views) - 1))
    pool.candidates = sorted(cands, key=lambda c: (-c.authority,
                                                  -c.confidence, c.view))
    return pool


STRATEGIES = {
    # name: (view policy, patches)
    "lazy_abstain": (lambda q: frozenset(MV.DEFAULT_VIEWS), ()),
    "default": (lambda q: frozenset(MV.DEFAULT_VIEWS), ()),
    "legacy9": (lambda q: frozenset({"reader", "aggregate", "synthesis",
                                    "consensus", "ledger", "state", "elapsed",
                                    "role", "span"}), ()),
    "parallel4": (lambda q: frozenset({"reader", "aggregate", "synthesis",
                                      "state", "consensus", "ledger",
                                      "elapsed", "role", "span"}), ()),
    "parallel_all": (lambda q: frozenset(MV.VIEWS), ()),
    "trim4": (lambda q: TRIM4, ()),
    "trim6": (lambda q: TRIM6, ()),
    "support": (lambda q: frozenset(MV.DEFAULT_VIEWS), ("support",)),
    "demands": (lambda q: frozenset(MV.DEFAULT_VIEWS), ("demands",)),
    "trim4+shared": (lambda q: TRIM4, ("support", "demands")),
    "all": (lambda q: frozenset(MV.VIEWS), ()),
}

SAVED = {name: getattr(MV, name) for name in ("_support_text", "demands")}


def _selected(res):
    return str(res[1] or "") if isinstance(res, tuple) and len(res) > 1 else ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    args = ap.parse_args(argv)
    wanted = [s for s in args.strategies.split(",") if s]
    cases = L.load_cases()[:args.cases]
    work = "/data/agent-work/tmp/mv-replay"
    shutil.rmtree(work, ignore_errors=True)
    stats = collections.defaultdict(lambda: {
        "n": 0, "ms": 0.0, "views_ms": collections.Counter(),
        "changed": 0, "em": 0, "pool_gold": 0, "cand": 0,
        "selected_values": collections.Counter()})
    for index, q in enumerate(cases):
        folder = os.path.join(work, "qa_%04d" % index)
        data_dir = os.path.join(folder, "data")
        docs_dir = os.path.join(folder, "docs")
        os.makedirs(docs_dir, exist_ok=True)
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(folder, "organ")
        os.environ["REBAR_DATA_ROOT"] = data_dir
        os.environ["REBAR_BASE_DATE"] = (L.session_date(q, 0)
                                        or L.question_date(q))
        for si, text in enumerate(L.session_docs(q)):
            open(os.path.join(docs_dir, "s%03d.md" % si), "w").write(text)
        ctl = testing.engine_ctl(user="default", data=data_dir)
        ctl._docs_ingest(docs_dir)
        taught = set()
        for si, sess in enumerate(q["haystack_sessions"]):
            os.environ["REBAR_BASE_DATE"] = (L.session_date(q, si)
                                             or L.question_date(q))
            for turn in sess:
                L.teach_from_text(ctl, turn.get("content", ""), taught,
                                  turn.get("role", "user"))
        os.environ["REBAR_BASE_DATE"] = L.question_date(q)
        CAPTURED.clear()
        ctl.handle(q["question"])
        names = wanted[index % max(1, len(wanted)):] + wanted[
            :index % max(1, len(wanted))]
        for name in names:
            viewset, patches = STRATEGIES[name]
            for pname in patches:
                PATCHES[pname]()
            saved_settings = MV.settings
            MV.settings = lambda vs=viewset, qq=q: {"on": True,  # noqa: E731
                                                    "views": vs(qq)}
            try:
                for cap in CAPTURED:
                    ctx = dict(cap["ctx"])
                    if name == "lazy_abstain" and (
                            not isinstance(cap["base"], tuple)
                            or cap["base"][0] != "abstain"):
                        # the base answered: the organ's overrides were worth
                        # ~+1 EM over 500 cases, the abstention fills ~45
                        # answers; keep the fills and skip the rest
                        st = stats[name]
                        st["n"] += 1
                        st["skipped"] = st.get("skipped", 0) + 1
                        val = _selected(cap["base"])
                        st["selected_values"][val[:80]] += 1
                        if val != _selected(cap["result"]):
                            st["changed"] += 1
                        st["em"] += L.em_f1(val, [q["answer"]])[0]
                        continue
                    t0 = time.perf_counter()
                    if name.startswith("parallel"):
                        pool = _build_parallel(
                            cap["q"], cap["L"], ctx, cap["base"],
                            viewset(q), workers=int(name[-1]) if name[-1]
                            .isdigit() else 8)
                    else:
                        pool = MV.build_pool(cap["q"], cap["L"], ctx,
                                             cap["base"])
                    mid = time.perf_counter()
                    chosen = MV.select(pool, cap["q"], ctx)
                    end = time.perf_counter()
                    COMP["build"] += mid - t0
                    COMP["select"] += end - mid
                    st = stats[name]
                    st["n"] += 1
                    st["ms"] += (end - t0) * 1000.0
                    st["cand"] += len(pool.candidates)
                    for view, vms in pool.timing.items():
                        st["views_ms"][view] += vms
                    val = _selected(chosen)
                    st["selected_values"][val[:80]] += 1
                    if val != _selected(cap["result"]):
                        st["changed"] += 1
                    st["em"] += L.em_f1(val, [q["answer"]])[0]
                    gold = L.norm(q["answer"])
                    if any(gold and gold in L.norm(c.value)
                           for c in pool.candidates):
                        st["pool_gold"] += 1
            finally:
                MV.settings = saved_settings
                for pname in patches:
                    setattr(MV, ATTR[pname], SAVED[ATTR[pname]])
    out = {}
    for name, st in stats.items():
        n = max(1, st["n"])
        out[name] = {
            "n": st["n"],
            "mean_ms": round(st["ms"] / n, 2),
            "views_ms": {k: round(v / n, 2)
                         for k, v in st["views_ms"].most_common()},
            "changed_vs_default": st["changed"],
            "em": round(st["em"] / n, 4),
            "pool_gold": st["pool_gold"],
            "mean_candidates": round(st["cand"] / n, 2),
            "skipped": st.get("skipped", 0),
            "top_selected": st["selected_values"].most_common(5),
        }
    print(json.dumps(out, indent=1))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
