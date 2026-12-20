#!/usr/bin/env python3
"""Exact admission/eviction statistics for the shipped Rebar prefix cache.

Timing on this host moves with the load average; these counters do not. The
workload is the prefix half of decode_prompts without any decode: several
sessions of a tenant share one context prefix that grows a little each round,
so every round is a new prefix over a mostly shared ancestor. Each session
does get-then-put on miss, exactly as organ.decoder_decode does.

Caps are in bytes of the cache's in-memory page pool. One window snapshot is
about 1.4 MB, so a cap below that cannot retain one entry and the hit rate must
collapse. `shared` runs the same bytes under one tenant instead of four: the
difference is what tenant isolation costs, since pages never dedup across
tenants.

Run from the repo root with the decoder artifacts named as in
real_prefix_bench.py; writes JSON to stdout.
"""
import json
import os
import resource
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import organ.decoder as decoder  # noqa: E402
from organ import decoder_rs  # noqa: E402

MB = 1 << 20


def toks(seed, n):
    out, x = [], seed * 7919 + 17
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(1 + x % 255)
    return out


def cpu_s():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def run(st, cap, tenants, sessions, rounds, growth, stable_after=None, disk=0,
        directory=None, purge=False):
    dec = st.dec
    path = directory
    if path:
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path, exist_ok=True)
    cache = decoder_rs.PrefixCache(dec, directory=path, fingerprint="admission",
                                   max_bytes=cap, max_disk_bytes=disk)
    base = [toks(t, 48) for t in range(tenants)]
    t0, c0 = time.perf_counter(), cpu_s()
    for r in range(rounds):
        grown = growth * (min(r + 1, stable_after) if stable_after else r + 1)
        for t in range(tenants):
            prefix = [1] + base[t] + toks(t, grown)
            for s in range(sessions):
                # Tenant identity is (org, owner, scope): sessions of one org
                # share it, which is what makes a repeated prefix a hit.
                tenant = ("org%d" % t, "member", "decode")
                dec.reset()
                if cache.get(prefix, *tenant, decoder=dec):
                    continue
                dec.reset()
                st.prefill(prefix)
                if not cache.put(prefix, *tenant, decoder=dec):
                    raise RuntimeError("put refused at cap %d" % cap)
    stats = cache.stats()
    purged = None
    if purge:
        purged = cache.purge("org0", "member", "decode")
        stats = dict(cache.stats(), purged_entries=purged)
    cache.close()
    return {"cap_bytes": cap, "tenants": tenants, "sessions": sessions,
            "rounds": rounds, "dir": bool(path), "disk_cap": disk,
            "wall_s": round(time.perf_counter() - t0, 3),
            "cpu_s": round(cpu_s() - c0, 3),
            **{k: int(v) for k, v in stats.items()}}


def main():
    if not decoder.available() or not decoder.runnable():
        sys.stderr.write("real decoder not runnable\n")
        raise SystemExit(2)
    decoder.warm()
    st = decoder._rust()
    out = {"environment": {"backend": decoder.backend(), "nproc": os.cpu_count(),
                           "load": open("/proc/loadavg").read().split()[:3]},
           "runs": []}
    caps = [MB // 2, MB, 3 * MB // 2, 2 * MB, 4 * MB, 8 * MB, 16 * MB, 64 * MB]
    for cap in caps:
        for tenants, label in ((4, "per-tenant"), (1, "shared")):
            r = run(st, cap, tenants, 3, 5, 4, stable_after=3)
            r["mode"] = label
            out["runs"].append(r)
            print(json.dumps(r), flush=True)
    # Purge and the disk tier at a mid cap.
    r = run(st, 8 * MB, 4, 3, 5, 4, stable_after=3, purge=True)
    r["mode"] = "per-tenant+purge"
    out["runs"].append(r)
    r = run(st, 8 * MB, 4, 3, 5, 4, stable_after=3, disk=8 * MB,
            directory=os.path.join(os.environ.get("TMPDIR", "/tmp"),
                                   "admission-disk"))
    r["mode"] = "per-tenant+disk8mb"
    out["runs"].append(r)
    print(json.dumps(out, indent=1))
    if os.environ.get("ADMISSION_OUT"):
        with open(os.environ["ADMISSION_OUT"], "w") as f:
            f.write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
