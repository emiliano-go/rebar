#!/usr/bin/env python3
"""Measure Rebar model and organ efficiency: wall time, CPU time, peak RSS.

Each measurement runs in a child process so importing torch for the model
does not contaminate the tier-0 organ's memory, and so one process's peak
resident set is attributable to one component.

Run from the repository root with the environment that has torch:

    .venv/bin/python perf/bench_efficiency.py --out perf/results.json
    .venv/bin/python perf/bench_efficiency.py --child model   # one probe

The output is machine-specific. Paths, versions and kernel-reported RSS are
recorded beside every number so a result cannot be mistaken for a claim about
another machine.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP = os.path.join(ROOT, "tool_system")
CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")


def _status_mb(key):
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def rss_mb():
    return _status_mb("VmRSS")


def hwm_mb():
    return _status_mb("VmHWM")


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def timing(fn, repeats=3):
    walls, cpus = [], []
    for _ in range(max(1, repeats)):
        c0 = cpu_s()
        t0 = time.perf_counter()
        fn()
        walls.append((time.perf_counter() - t0) * 1000.0)
        cpus.append((cpu_s() - c0) * 1000.0)
    return {
        "n": repeats,
        "wall_ms_median": round(statistics.median(walls), 2),
        "wall_ms_min": round(min(walls), 2),
        "cpu_ms_median": round(statistics.median(cpus), 2),
        "samples_wall_ms": [round(v, 2) for v in walls],
        "samples_cpu_ms": [round(v, 2) for v in cpus],
    }


def pct(values, q):
    if not values:
        return 0.0
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


# ----------------------------------------------------------------- child probes


def child_model():
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ["REBAR_INTENT_CKPT"] = CKPT
    os.environ.pop("REBAR_THINK", None)
    os.environ.pop("REBAR_TRACE", None)
    sys.path.insert(0, ROOT)
    out = {}
    t0 = time.perf_counter()
    import torch
    threads = int(os.environ.get("PERF_THREADS", "0") or 0)
    if threads:
        torch.set_num_threads(threads)
    import organ.decoder as dec
    from organ.kvcache import SlowStepper
    out["import_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["torch"] = torch.__version__
    out["torch_threads"] = torch.get_num_threads()
    out["rss_after_import_mb"] = rss_mb()
    t0 = time.perf_counter()
    m, torch_, _pidx, base_state = dec._load()
    out["load_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["load_cpu_ms"] = round(cpu_s() * 1000.0, 2)
    out["rss_after_load_mb"] = rss_mb()
    out["hwm_after_load_mb"] = hwm_mb()
    out["checkpoint"] = os.path.relpath(dec._ckpt(), ROOT)
    out["checkpoint_bytes"] = os.path.getsize(dec._ckpt())
    out["params"] = sum(p.numel() for p in m.parameters())
    out["window"] = int(getattr(m, "window", 0))
    out["tile"] = int(getattr(m, "tile", 0))
    out["use_index"] = bool(getattr(m, "use_index", False))
    out["pointer_head"] = int(getattr(m, "pointer_head", 0) or 0)
    out["has_copy_gate"] = hasattr(m, "copy_gate")
    torch.manual_seed(0)

    def fwd(ids):
        with torch.no_grad():
            return m(ids, ids_cpu=ids)

    fwd(torch.randint(0, 256, (1, 64)))
    out["prefill"] = {}
    for n in (64, 128, 256, 512, 1024):
        ids = torch.randint(0, 256, (1, n))
        r = timing(lambda: fwd(ids), repeats=3)
        r["bytes"] = n
        r["bytes_per_s_median"] = round(n / (r["wall_ms_median"] / 1000.0), 1)
        r["hwm_mb"] = hwm_mb()
        r["rss_mb"] = rss_mb()
        out["prefill"][str(n)] = r

    prompt = [dec.EOT] + list(b"how much did i spend on coffee and milk " * 8)[:127]
    assert len(prompt) == 128

    def stepper_run(steps=64):
        st = SlowStepper(m, window=int(getattr(m, "window", 128)))
        t0 = time.perf_counter()
        c0 = cpu_s()
        st.chunk(torch.tensor([prompt], dtype=torch.long))
        pre = (time.perf_counter() - t0) * 1000.0
        pre_cpu = (cpu_s() - c0) * 1000.0
        t0 = time.perf_counter()
        c0 = cpu_s()
        for _ in range(steps):
            st.byte(torch.tensor([[65]], dtype=torch.long))
        dec_ms = (time.perf_counter() - t0) * 1000.0
        dec_cpu = (cpu_s() - c0) * 1000.0
        return pre, pre_cpu, dec_ms, dec_cpu

    stepper_run(1)
    vals = [stepper_run(64) for _ in range(3)]
    out["stepper_decode"] = {
        "prompt_bytes": len(prompt),
        "decode_bytes": 64,
        "prefill_wall_ms_median": round(statistics.median(v[0] for v in vals), 2),
        "prefill_cpu_ms_median": round(statistics.median(v[1] for v in vals), 2),
        "decode_wall_ms_median": round(statistics.median(v[2] for v in vals), 2),
        "decode_cpu_ms_median": round(statistics.median(v[3] for v in vals), 2),
        "ms_per_byte_median": round(statistics.median(v[2] for v in vals) / 64.0, 3),
        "bytes_per_s_median": round(64.0 / (statistics.median(v[2] for v in vals) / 1000.0), 1),
    }

    try:
        from organ import decoder_rs
        out["rust_fresh"] = bool(decoder_rs.fresh(dec._ckpt()))
        if out["rust_fresh"]:
            def rust_run(steps=64):
                st = decoder_rs.load(dec._ckpt())
                t0 = time.perf_counter()
                c0 = cpu_s()
                st.chunk(prompt)
                pre = (time.perf_counter() - t0) * 1000.0
                pre_cpu = (cpu_s() - c0) * 1000.0
                t0 = time.perf_counter()
                c0 = cpu_s()
                for _ in range(steps):
                    st.byte(65)
                dec_ms = (time.perf_counter() - t0) * 1000.0
                dec_cpu = (cpu_s() - c0) * 1000.0
                return pre, pre_cpu, dec_ms, dec_cpu
            rust_run(1)
            vals = [rust_run(64) for _ in range(3)]
            out["rust_decode"] = {
                "prompt_bytes": len(prompt),
                "decode_bytes": 64,
                "prefill_wall_ms_median": round(statistics.median(v[0] for v in vals), 2),
                "prefill_cpu_ms_median": round(statistics.median(v[1] for v in vals), 2),
                "decode_wall_ms_median": round(statistics.median(v[2] for v in vals), 2),
                "decode_cpu_ms_median": round(statistics.median(v[3] for v in vals), 2),
                "ms_per_byte_median": round(statistics.median(v[2] for v in vals) / 64.0, 3),
                "bytes_per_s_median": round(64.0 / (statistics.median(v[2] for v in vals) / 1000.0), 1),
            }
    except Exception as e:  # a machine without the Rust library reports why
        out["rust_error"] = "%s: %s" % (type(e).__name__, e)

    out["think"] = {}
    ids128 = torch.randint(0, 256, (1, 128))
    saved = {}
    for name in ("think_mode", "think_steps", "think_anchor", "n_passes", "think_lo", "think_hi"):
        saved[name] = getattr(m, name, None)
    configs = (
        ("off", ("off", 1, 0.0, 1, None, None)),
        ("naive_2", ("naive", 2, 0.0, 2, None, None)),
        ("damped_2", ("damped", 2, 0.0, 1, None, None)),
        ("damped_layer_2", ("damped_layer", 2, 0.0, 1, 2, 5)),
    )
    think_samples = {label: [] for label, _ in configs}
    def set_think(cfg):
        mode, steps, anchor, passes, lo, hi = cfg
        m.think_mode, m.think_steps, m.think_anchor, m.n_passes = mode, steps, anchor, passes
        if lo is not None:
            m.think_lo, m.think_hi = lo, hi
        elif hasattr(m, "think_lo"):
            delattr(m, "think_lo")
        if lo is None and hasattr(m, "think_hi"):
            delattr(m, "think_hi")
    for _ in range(5):
        for label, cfg in configs:
            set_think(cfg)
            try:
                r = timing(lambda: fwd(ids128), repeats=1)
                think_samples[label].append(r["wall_ms_min"])
            except Exception as e:
                think_samples[label].append({"error": "%s: %s" % (type(e).__name__, e)})
    for label, samples in think_samples.items():
        if samples and isinstance(samples[0], dict):
            out["think"][label] = samples[0]
        else:
            med = statistics.median(samples)
            out["think"][label] = {
                "n": len(samples),
                "wall_ms_median": round(med, 2),
                "wall_ms_min": round(min(samples), 2),
                "bytes": 128,
                "bytes_per_s_median": round(128 / (med / 1000.0), 1),
                "samples_wall_ms": [round(v, 2) for v in samples],
            }
    for name, value in saved.items():
        if value is not None:
            setattr(m, name, value)
        elif hasattr(m, name):
            delattr(m, name)
    out["rss_final_mb"] = rss_mb()
    out["hwm_final_mb"] = hwm_mb()
    return out


def child_decoder():
    os.environ["REBAR_TOTEM"] = "0"
    os.environ["REBAR_DECODER"] = "1"
    os.environ["REBAR_DECODE_CACHE"] = "512"
    os.environ["REBAR_CONSTRAIN"] = "1"
    os.environ["REBAR_INTENT_CKPT"] = CKPT
    os.environ.pop("REBAR_THINK", None)
    os.environ.pop("REBAR_TRACE", None)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, TOP)
    out = {}
    t0 = time.perf_counter()
    import intent_decoder as dec
    out["import_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["rss_after_import_mb"] = rss_mb()
    t0 = time.perf_counter()
    warm = dec.warm()
    out["warm_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["warm_reported_ms"] = warm
    out["rss_after_warm_mb"] = rss_mb()
    prompts = [
        "add milk to my shopping list",
        "how much did i spend on coffee",
        "what is on my shopping list",
        "remember that my wifi is net5",
        "mark bread as bought",
    ]
    cold, hot = [], []
    for p in prompts:
        for _ in range(3):
            dec._CACHE.clear()
            t0 = time.perf_counter()
            c0 = cpu_s()
            raw = dec.decode(p)
            cold.append(((time.perf_counter() - t0) * 1000.0, (cpu_s() - c0) * 1000.0))
            t0 = time.perf_counter()
            c0 = cpu_s()
            raw2 = dec.decode(p)
            hot.append(((time.perf_counter() - t0) * 1000.0, (cpu_s() - c0) * 1000.0))
    out["decode"] = {
        "prompts": len(prompts),
        "cold_wall_ms_p50": round(statistics.median(v[0] for v in cold), 2),
        "cold_med_wall_ms_p95": round(pct([v[0] for v in cold], 0.95), 2),
        "cold_cpu_ms_p50": round(statistics.median(v[1] for v in cold), 2),
        "hot_wall_ms_p50": round(statistics.median(v[0] for v in hot), 2),
        "hot_cpu_ms_p50": round(statistics.median(v[1] for v in hot), 2),
        "sample_answer": raw,
        "cached_same_answer": raw == raw2,
    }
    # Batched vs per-row decode, with the answer cache cleared for each run.
    batch_texts = prompts * 2
    dec._CACHE.clear()
    t0 = time.perf_counter()
    c0 = cpu_s()
    got_batch = dec.decode_many(batch_texts, max_new=200)
    batch_wall = (time.perf_counter() - t0) * 1000.0
    batch_cpu = (cpu_s() - c0) * 1000.0
    dec._CACHE.clear()
    t0 = time.perf_counter()
    c0 = cpu_s()
    got_one = [dec.decode(t, max_new=200) for t in batch_texts]
    one_wall = (time.perf_counter() - t0) * 1000.0
    one_cpu = (cpu_s() - c0) * 1000.0
    out["batch_decode"] = {
        "rows": len(batch_texts),
        "batch_wall_ms": round(batch_wall, 2),
        "batch_cpu_ms": round(batch_cpu, 2),
        "per_row_wall_ms": round(one_wall, 2),
        "per_row_cpu_ms": round(one_cpu, 2),
        "wall_speedup": round(one_wall / max(batch_wall, 1e-9), 2),
        "same_answers": got_batch == got_one,
    }
    out["stats"] = dec.stats()
    out["rss_final_mb"] = rss_mb()
    out["hwm_final_mb"] = hwm_mb()
    return out


def child_engine():
    os.environ["REBAR_TOTEM"] = "0"
    os.environ["REBAR_DECODER"] = "0"
    sys.path.insert(0, ROOT)
    sys.path.insert(0, TOP)
    out = {}
    t0 = time.perf_counter()
    import rebartools.tool_ctl as tool_ctl
    out["import_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["torch_imported"] = "torch" in sys.modules
    out["rss_after_import_mb"] = rss_mb()
    root = tempfile.mkdtemp(prefix="rebar_perf_engine_")
    ctl = tool_ctl.ToolCtl(user="perf", data=root)
    seeds = [
        "i spent 12.50 on lunch on monday",
        "add milk to my shopping list",
        "save ana as a contact",
    ]
    for s in seeds:
        ctl.handle(s)
    shapes = [
        ("money total", "how much did i spend in total"),
        ("list", "what is on my shopping list"),
        ("count", "how many contacts do i have"),
        ("refusal", "how much milk do i have"),
        ("small talk", "hello"),
    ]
    for _ in range(3):
        for _, text in shapes:
            ctl.handle(text)
    rows = {}
    for name, text in shapes:
        walls, cpus = [], []
        status = None
        for _ in range(25):
            c0 = cpu_s()
            t0 = time.perf_counter()
            r = ctl.handle(text)
            cpus.append((cpu_s() - c0) * 1000.0)
            walls.append((time.perf_counter() - t0) * 1000.0)
            status = r.get("status")
        rows[name] = {
            "n": len(walls),
            "status": status,
            "wall_ms_p50": round(statistics.median(walls), 2),
            "wall_ms_p95": round(pct(walls, 0.95), 2),
            "cpu_ms_p50": round(statistics.median(cpus), 2),
            "cpu_ms_mean": round(statistics.mean(cpus), 2),
        }
    out["turns"] = rows
    out["all_turns"] = sum(r["n"] for r in rows.values())
    # Locking/concurrency: one ToolCtl instance is shared across threads,
    # matching a single serving engine handling concurrent client calls.
    q = "what is on my shopping list"

    def concurrent_run(n_threads, per_thread=10):
        walls = []
        guard = threading.Lock()
        def worker():
            local = []
            for _ in range(per_thread):
                c0 = cpu_s()
                t0 = time.perf_counter()
                ctl.handle(q)
                local.append(((time.perf_counter() - t0) * 1000.0,
                              (cpu_s() - c0) * 1000.0))
            with guard:
                walls.extend(local)
        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        c0 = cpu_s()
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = (time.perf_counter() - t0) * 1000.0
        cpu = (cpu_s() - c0) * 1000.0
        return {
            "threads": n_threads,
            "turns": n_threads * per_thread,
            "wall_ms": round(wall, 2),
            "cpu_ms": round(cpu, 2),
            "turns_per_s": round((n_threads * per_thread) / max(wall / 1000.0, 1e-9), 1),
            "call_wall_ms_p50": round(statistics.median(w[0] for w in walls), 2),
            "call_wall_ms_p95": round(pct([w[0] for w in walls], 0.95), 2),
        }
    out["concurrency"] = [concurrent_run(1), concurrent_run(4)]
    out["rss_final_mb"] = rss_mb()
    out["hwm_final_mb"] = hwm_mb()
    return out


def child_consumer():
    os.environ["REBAR_TOTEM"] = "0"
    os.environ["REBAR_DECODER"] = "0"
    sys.path.insert(0, ROOT)
    sys.path.insert(0, TOP)
    out = {}
    t0 = time.perf_counter()
    import rebartools.tool_ctl as tool_ctl
    out["import_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    root = tempfile.mkdtemp(prefix="rebar_perf_docs_")
    folder = os.path.join(root, "docs")
    os.makedirs(folder)
    paragraphs = (
        "The quarterly operations review covered supplier delivery, warehouse "
        "capacity, invoice reconciliation and the maintenance schedule. "
        "The team agreed to revisit the penalty clause in the supplier contract "
        "after the next audit. Delivery lead times improved to twelve days."
    )
    n_docs = 24
    total_bytes = 0
    for i in range(n_docs):
        body = "# Operations note %02d\n%s\n\nSection %02d: %s\n" % (
            i, paragraphs, i, paragraphs)
        p = os.path.join(folder, "note_%02d.md" % i)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(body)
        total_bytes += len(body.encode("utf-8"))
    ctl = tool_ctl.ToolCtl(user="perf", data=os.path.join(root, "data"))
    c0 = cpu_s()
    t0 = time.perf_counter()
    res = ctl._docs_ingest(folder)
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    ingest_cpu = (cpu_s() - c0) * 1000.0
    out["ingest"] = {
        "docs": n_docs,
        "corpus_bytes": total_bytes,
        "wall_ms": round(ingest_ms, 2),
        "cpu_ms": round(ingest_cpu, 2),
        "status": res.get("status"),
    }
    ctx = ctl.docs["ctx"]
    out["rust_organ_attached"] = ctx.get("rust") is not None
    queries = [
        "supplier delivery penalty clause",
        "warehouse capacity review",
        "invoice reconciliation audit",
        "maintenance schedule twelve days",
    ]
    walls, cpus = [], []
    sample_spans = 0
    for _ in range(10):
        for q in queries:
            c0 = cpu_s()
            t0 = time.perf_counter()
            # The probe used to call consumer_extract.ranked_spans directly,
            # but a module cannot cross the MCP wire (it arrives as its repr),
            # so the search is measured through the surface a person uses.
            ans = ctl.handle(q)
            cpus.append((cpu_s() - c0) * 1000.0)
            walls.append((time.perf_counter() - t0) * 1000.0)
            src = ans.get("source")
            sample_spans = max(sample_spans,
                               len(src) if isinstance(src, list)
                               else 1 if src else 0)
    out["search"] = {
        "n": len(walls),
        "wall_ms_p50": round(statistics.median(walls), 2),
        "wall_ms_p95": round(pct(walls, 0.95), 2),
        "cpu_ms_p50": round(statistics.median(cpus), 2),
        "sample_spans": sample_spans,
    }
    out["rss_final_mb"] = rss_mb()
    out["hwm_final_mb"] = hwm_mb()
    return out


def child_training():
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ["REBAR_INTENT_CKPT"] = CKPT
    sys.path.insert(0, ROOT)
    out = {}
    t0 = time.perf_counter()
    import torch
    import torch.nn.functional as F
    import organ.decoder as dec
    out["import_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    t0 = time.perf_counter()
    m, torch_, _pidx, _base = dec._load()
    out["load_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    m.train()
    for p in m.parameters():
        p.requires_grad_(True)
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (1, 128))
    def step():
        m.zero_grad(set_to_none=True)
        logits, _ = m(ids, ids_cpu=ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                               ids[:, 1:].reshape(-1))
        loss.backward()
    try:
        r = timing(step, repeats=2)
        row = dict(r)
        row["bytes"] = 128
        row["ms_per_byte_median"] = round(r["wall_ms_median"] / 128.0, 3)
        out["step"] = row
    except Exception as e:
        out["step_error"] = "%s: %s" % (type(e).__name__, e)
    out["rss_final_mb"] = rss_mb()
    out["hwm_final_mb"] = hwm_mb()
    # data stream building, separate from model math
    try:
        sys.path.insert(0, os.path.join(ROOT, "model"))
        sys.path.insert(0, os.path.join(ROOT, "training"))
        import intent_build as ib
        td = tempfile.mkdtemp(prefix="rebar_perf_data_")
        path = os.path.join(td, "train.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for i in range(200):
                fh.write(json.dumps({"text": "add item %d to my shopping list" % i,
                                     "target": "add item %d to my shopping list" % i}) + "\n")
        t0 = time.perf_counter()
        c0 = cpu_s()
        streams, rows_ = ib.build_streams(path, 1024, None)
        out["build_streams"] = {
            "rows": len(rows_),
            "streams": len(streams),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cpu_ms": round((cpu_s() - c0) * 1000.0, 2),
        }
    except Exception as e:
        out["build_streams_error"] = "%s: %s" % (type(e).__name__, e)
    return out


# ----------------------------------------------------------------- parent


def run_wait4(cmd, cwd=None, timeout=600):
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=out_f, stderr=err_f)
    pid, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    out_f.seek(0)
    err_f.seek(0)
    out = out_f.read().decode("utf-8", "replace")
    err = err_f.read().decode("utf-8", "replace")
    return {
        "rc": p.returncode,
        "wall_ms": round(wall_ms, 2),
        "cpu_ms": round((ru.ru_utime + ru.ru_stime) * 1000.0, 2),
        "maxrss_mb": round(ru.ru_maxrss / 1024.0, 1),
        "stdout": out,
        "stderr": err,
    }


def run_child(name):
    r = run_wait4([sys.executable, os.path.abspath(__file__), "--child", name])
    data = None
    for line in reversed(r["stdout"].splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
                break
            except ValueError:
                pass
    return {
        "process": {k: r[k] for k in ("rc", "wall_ms", "cpu_ms", "maxrss_mb")},
        "data": data,
        "stderr_tail": r["stderr"].strip().splitlines()[-3:],
    }


def bench_organ_rs():
    binary = os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")
    if not os.path.exists(binary):
        return {"skipped": "binary not built: %s" % os.path.relpath(binary, ROOT)}
    td = tempfile.mkdtemp(prefix="rebar_perf_rust_organ_")
    docs = []
    for i in range(20):
        p = os.path.join(td, "doc_%02d.md" % i)
        text = ("# Operations note %02d\nSupplier delivery penalty clause applies "
                "to the warehouse capacity review and invoice reconciliation. "
                "The maintenance schedule is audited each quarter.\n" % i) * 12
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
        docs.append(p)
    archive = os.path.join(td, "archive")
    steps = []
    r = run_wait4([binary, "init", archive, "--shards", "4"], cwd=td)
    steps.append({"cmd": "init", **{k: r[k] for k in ("rc", "wall_ms", "cpu_ms", "maxrss_mb")}})
    r = run_wait4([binary, "ingest", archive] + docs, cwd=td)
    steps.append({"cmd": "ingest_20_docs", **{k: r[k] for k in ("rc", "wall_ms", "cpu_ms", "maxrss_mb")}})
    queries = ["supplier delivery penalty clause", "warehouse capacity review",
               "invoice reconciliation audit", "maintenance schedule quarter"]
    search_wall, search_cpu = [], []
    total_rss = 0.0
    for _ in range(10):
        for q in queries:
            r = run_wait4([binary, "search", archive, q, "--k", "5"], cwd=td)
            if r["rc"] != 0:
                return {"skipped": "search failed: %s" % (r["stderr"].strip()[:200])}
            search_wall.append(r["wall_ms"])
            search_cpu.append(r["cpu_ms"])
            total_rss = max(total_rss, r["maxrss_mb"])
    return {
        "binary": os.path.relpath(binary, ROOT),
        "init": steps[0],
        "ingest": steps[1],
        "search": {
            "n": len(search_wall),
            "wall_ms_p50": round(statistics.median(search_wall), 2),
            "wall_ms_p95": round(pct(search_wall, 0.95), 2),
            "cpu_ms_p50": round(statistics.median(search_cpu), 2),
            "maxrss_mb": total_rss,
        },
        "shards": 4,
        "docs": 20,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--child", choices=["model", "decoder", "engine", "consumer", "training"])
    ap.add_argument("--out", default=os.path.join(ROOT, "perf", "results.json"))
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args()
    if args.child:
        fn = {"model": child_model, "decoder": child_decoder,
              "engine": child_engine, "consumer": child_consumer,
              "training": child_training}[args.child]
        print(json.dumps(fn(), sort_keys=True))
        return 0
    results = {"meta": {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "loadavg_start": open("/proc/loadavg").read().strip() if os.path.exists("/proc/loadavg") else None,
        "checkpoint": os.path.relpath(CKPT, ROOT) if os.path.exists(CKPT) else None,
        "torch": None,
    }}
    for name in ("model", "decoder", "engine", "consumer"):
        print("bench: %s ..." % name, file=sys.stderr, flush=True)
        results[name] = run_child(name)
    if results["model"].get("data"):
        results["meta"]["torch"] = results["model"]["data"].get("torch")
    if not args.skip_training:
        print("bench: training ...", file=sys.stderr, flush=True)
        results["training"] = run_child("training")
    print("bench: organ-rs ...", file=sys.stderr, flush=True)
    results["organ_rs"] = bench_organ_rs()
    if os.path.exists("/proc/loadavg"):
        results["meta"]["loadavg_end"] = open("/proc/loadavg").read().strip()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
