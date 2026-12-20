#!/usr/bin/env python3
"""Finding 05 on the real Rebar decoder: prefix admission vs decode-batch target.

This is not the simulator in research/prototypes/super-decode/prefix-admission.
It drives the shipped Rust decoder and the shipped tenant-scoped prefix cache
(organ.decoder.decode_prompts -> organ.decoder_rs.PrefixCache), with a
multi-tenant, multi-session workload shaped like an agent serving trace: every
session of a tenant shares a long context prefix that grows a little each
round, and each turn asks two prompts that differ only in the tail.

Measured per configuration: decoded tokens, wall and process CPU time, tok/s,
cache hits/misses/puts/evictions/pages/bytes/dedup, RSS high-water, load
average. The KV-reservation sweep is an *analog*: this decoder keeps active-row
KV in the handle and prefix snapshots in a separate cache, so the finding's
single shared pool does not exist here. The analog reserves N rows' worth of
bytes (one measured window snapshot per row) out of a fixed budget and hands
the remainder to the prefix cache as its REBAR_PREFIX_CACHE_BYTES cap.

Run from the repo root:
  TMPDIR=/data/agent-work/tmp \
  REBAR_INTENT_CKPT=.../models/rebar-intent-v3d.pt \
  REBAR_DECODER_DUMP=.../models/rebar-intent-v3d.pt.rs.bin \
  REBAR_DECODER_RS_LIB=.../decoder-rs/target/release/librebar_decoder.so \
  RB_WINDOW=128 .venv/bin/python research/testing/super-decode/prefix/real_prefix_bench.py
"""
import argparse
import json
import os
import resource
import shutil
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import organ.decoder as decoder  # noqa: E402
from organ import decoder_rs  # noqa: E402

MB = 1 << 20


def loadavg():
    try:
        with open("/proc/loadavg") as f:
            return [float(x) for x in f.read().split()[:3]]
    except OSError:
        return None


def rss_kb():
    """(current RSS, high-water RSS) in KiB from /proc/self/status."""
    cur = peak = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    cur = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak = int(line.split()[1])
    except OSError:
        pass
    return cur, peak


def cpu_times():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def tokens_for(tenant, session, rnd, n):
    """Deterministic byte tokens: tenant context, then per-session tail."""
    out = []
    x = (tenant + 1) * 7919 + 17
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(1 + x % 255)
    return out


def build_contexts(tenants, base_len, growth, rounds, stable_after=None):
    """One growing shared context per tenant, round by round.

    Sharing one list per tenant makes every session of that tenant reuse the
    same prefix, which is what a tenant's system prompt plus retrieved
    context looks like across sessions.
    """
    out = []
    for t in range(tenants):
        base = tokens_for(t, 0, 0, base_len)
        ctx = [base + tokens_for(t, 1, r,
                                 growth * (min(r + 1, stable_after)
                                           if stable_after else r + 1))
               for r in range(rounds)]
        out.append(ctx)
    return out


def one_session(decoder_mod, tenant, ctx_list, session, rounds, k, tail, max_new,
                lock, results):
    org, user, scope = "org%d" % tenant, "member", "decode"
    for r in range(rounds):
        ctx = ctx_list[r]
        prompts = []
        for j in range(k):
            prompts.append([1] + ctx + [250, session % 250, j]
                           + tokens_for(tenant, session * 10 + j, r, tail))
        t0 = time.perf_counter()
        c0 = cpu_times()
        out = decoder_mod.decode_prompts(prompts, max_new=max_new,
                                         constrain=False,
                                         tenant=(org, user, scope))
        dt = time.perf_counter() - t0
        dc = cpu_times() - c0
        with lock:
            results.append({"tenant": tenant, "session": session, "round": r,
                            "wall_s": dt, "cpu_s": dc,
                            "generated": sum(len(o) for o in out)})


def run_config(cfg, contexts, rounds, k, tail, max_new, threads):
    """One configuration in this process; returns a JSON-able summary."""
    # The Python gate enables the cache only when REBAR_PREFIX_CACHE_DIR is
    # set; a directory with a zero disk cap is the memory-only configuration.
    cache_dir = cfg.get("dir") or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "prefix-bench-cache")
    enabled = cfg["cap"] > 0 and not cfg.get("no_cache")
    if enabled:
        os.environ["REBAR_PREFIX_CACHE_DIR"] = cache_dir
        shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(cache_dir, exist_ok=True)
    else:
        os.environ.pop("REBAR_PREFIX_CACHE_DIR", None)
    os.environ["REBAR_PREFIX_CACHE_BYTES"] = str(cfg["cap"])
    os.environ["REBAR_PREFIX_CACHE_DISK_BYTES"] = str(cfg.get("disk", 0))
    # Reset the process-global cache so a config never inherits another's pages.
    old = decoder._PREFIX_CACHE
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    decoder._PREFIX_CACHE = None
    decoder._PREFIX_CACHE_KEY = None
    cache = decoder._prefix_cache()
    before = cache.stats() if cache is not None else None
    p0 = dict(decoder_rs.prefix_stats()) if hasattr(decoder_rs, "prefix_stats") \
        else dict(decoder.prefix_stats())
    rss0, hwm0 = rss_kb()
    cpu0, wall0 = cpu_times(), time.perf_counter()
    load0 = loadavg()

    results = []
    lock = threading.Lock()
    jobs = []
    for t in range(cfg["tenants"]):
        for s in range(cfg["sessions"]):
            jobs.append(threading.Thread(
                target=one_session,
                args=(decoder, t, contexts[t], s, rounds, k, tail, max_new,
                      lock, results)))
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    wall = time.perf_counter() - wall0
    cpu = cpu_times() - cpu0
    rss1, hwm1 = rss_kb()
    after = cache.stats() if cache is not None else None
    p1 = dict(decoder_rs.prefix_stats()) if hasattr(decoder_rs, "prefix_stats") \
        else dict(decoder.prefix_stats())
    generated = sum(r["generated"] for r in results)
    turns = len(results)
    per_session_wall = {}
    for r in results:
        per_session_wall.setdefault(r["session"], []).append(r["wall_s"])
    summary = {
        "name": cfg["name"],
        "cap_bytes": cfg["cap"],
        "dir": bool(cache_dir),
        "tenants": cfg["tenants"],
        "sessions": cfg["sessions"],
        "threads": threads,
        "rounds": rounds,
        "prompts_per_turn": k,
        "generated_tokens": generated,
        "turns": turns,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "tok_s_wall": round(generated / wall, 1) if wall else 0,
        "tok_s_cpu": round(generated / cpu, 1) if cpu else 0,
        "mean_turn_wall_ms": round(1000 * sum(r["wall_s"] for r in results) / turns, 2),
        "max_turn_wall_ms": round(1000 * max(r["wall_s"] for r in results), 2),
        "rss_mb": round(rss1 / 1024, 1),
        "rss_hwm_mb": round(hwm1 / 1024, 1),
        "load_before": load0,
        "load_after": loadavg(),
        "prefix_stats_delta": {k2: p1[k2] - p0.get(k2, 0) for k2 in p1},
        "cache": None if after is None else
        {k2: after[k2] - before[k2] for k2 in after},
        "cache_abs": after,
    }
    if cache is not None:
        cache.close()
        decoder._PREFIX_CACHE = None
        decoder._PREFIX_CACHE_KEY = None
    return summary


def snapshot_bytes():
    """Encoded bytes of one window-length prefix snapshot, per tenant.

    This is the decoder's KV state for one row at the window, so it is the
    unit the KV-reservation analog reserves.
    """
    st = decoder._rust()
    dec = st.dec
    cap = 64 * MB
    cache = decoder_rs.PrefixCache(dec, directory=None, fingerprint="measure",
                                   max_bytes=cap, max_disk_bytes=0)
    toks = [1] + tokens_for(0, 0, 0, int(dec.window))
    dec.reset()
    st.prefill(toks)
    ok = cache.put(toks, "org", "user", "scope", decoder=dec)
    s = cache.stats()
    cache.close()
    return {"window": int(dec.window), "put": bool(ok),
            "snapshot_bytes": s["bytes"], "snapshot_pages": s["pages"],
            "entries": s["entries"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, default=64, help="shared context tokens")
    ap.add_argument("--growth", type=int, default=4, help="context growth/round")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--tenants", type=int, default=3)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--tail", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--budget-mb", type=int, default=32,
                    help="total bytes handed to prefix + reserved KV (analog)")
    ap.add_argument("--kv-rows", default="0,8,16,24,32,48,64",
                    help="comma separated reserved-row counts for the analog")
    ap.add_argument("--caps-mb", default="0,1,2,4,8,16,32",
                    help="direct prefix-cap sweep; 0 means no cache")
    ap.add_argument("--tenant-modes", default="per-session,shared")
    ap.add_argument("--threads-sweep", default="1,2,4,6")
    ap.add_argument("--disk", type=int, default=0, help="disk cap bytes")
    ap.add_argument("--stable-after", type=int, default=0,
                    help="stop growing the context after N rounds so later "
                         "rounds repeat a prefix and hit")
    ap.add_argument("--repeat", type=int, default=3,
                    help="runs per configuration; median is reported")
    ap.add_argument("--steady", action="store_true",
                    help="also run the no-growth workload (pure reuse)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not decoder.available() or not decoder.runnable():
        sys.stderr.write("real decoder not runnable: %r\n" % (
            decoder.rs_reason() if hasattr(decoder, "rs_reason") else None,))
        raise SystemExit(2)
    t0 = time.perf_counter()
    decoder.warm()
    warm_s = time.perf_counter() - t0
    snap = snapshot_bytes()
    kv = snap["snapshot_bytes"]
    contexts = build_contexts(args.tenants, args.base, args.growth, args.rounds,
                              stable_after=args.stable_after)
    steady = (build_contexts(args.tenants, args.base, 0, args.rounds)
              if args.steady else None)

    configs = []
    # 1. direct cap sweep, one tenant per session (tenant isolation on).
    for mb in [int(x) for x in args.caps_mb.split(",") if x.strip()]:
        configs.append({"name": "cap-%dmb" % mb, "cap": mb * MB,
                        "tenants": args.tenants, "sessions": args.sessions})
    # 2. KV-reservation analog: cap = budget - rows * one snapshot.
    for rows in [int(x) for x in args.kv_rows.split(",") if x.strip()]:
        cap = max(0, args.budget_mb * MB - rows * kv)
        configs.append({"name": "reserve-%drows" % rows, "cap": cap,
                        "tenants": args.tenants, "sessions": args.sessions})
    # 3. tenant isolation tax at one ample cap: per-session tenant vs shared.
    for mode in [m for m in args.tenant_modes.split(",") if m]:
        configs.append({"name": "tenant-%s" % mode, "cap": 32 * MB,
                        "tenants": 1 if mode == "shared" else args.tenants,
                        "sessions": args.sessions * (args.tenants
                                                     if mode == "shared" else 1)})
    # 4. multi-session scaling at an ample cap.
    for th in [int(x) for x in args.threads_sweep.split(",") if x.strip()]:
        configs.append({"name": "threads-%d" % th, "cap": 32 * MB,
                        "tenants": args.tenants, "sessions": args.sessions,
                        "threads": th})
    # 5. disk-backed admission once, if asked.
    if args.disk:
        configs.append({"name": "disk-8mb", "cap": 8 * MB,
                        "tenants": args.tenants, "sessions": args.sessions,
                        "dir": os.path.join(os.environ.get("TMPDIR", "/tmp"),
                                            "prefix-bench-disk"),
                        "disk": args.disk})

    out = {"environment": {
        "repo": REPO,
        "backend": decoder.backend(),
        "window": snap["window"],
        "weights_bytes": os.path.getsize(os.environ.get("REBAR_INTENT_CKPT", ""))
        if os.environ.get("REBAR_INTENT_CKPT") else None,
        "snapshot": snap,
        "warm_s": round(warm_s, 3),
        "nproc": os.cpu_count(),
        "load": loadavg(),
        "argv": sys.argv,
    }, "configs": []}
    if steady is not None:
        extra = []
        for cfg in configs:
            if cfg["name"].startswith("cap-"):
                e = dict(cfg, name="steady-" + cfg["name"])
                extra.append(e)
        configs += extra
    for cfg in configs:
        th = cfg.get("threads", args.threads)
        ctx = steady if cfg["name"].startswith("steady-") else contexts
        runs = [run_config(cfg, ctx, args.rounds, args.prompts, args.tail,
                           args.max_new, th) for _ in range(args.repeat)]
        keys = ("wall_s", "cpu_s", "tok_s_wall", "tok_s_cpu",
                "mean_turn_wall_ms", "rss_mb", "rss_hwm_mb")
        med = {k: round(statistics.median(r[k] for r in runs), 3)
               for k in keys}
        med["cache"] = runs[-1]["cache"]
        med["cache_abs"] = runs[-1]["cache_abs"]
        med["prefix_stats_delta"] = runs[-1]["prefix_stats_delta"]
        entry = dict(runs[-1], median=med, runs=[
            {k: r[k] for k in keys + ("cache", "prefix_stats_delta")}
            for r in runs])
        out["configs"].append(entry)
        print(json.dumps({"name": cfg["name"], "median": med}), flush=True)
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
