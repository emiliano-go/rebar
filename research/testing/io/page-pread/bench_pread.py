#!/usr/bin/env python3
"""Read-only I/O benchmark: os.pread vs O_DIRECT at controlled alignments.

Measures the actual mounted filesystem under /data (btrfs on dm-crypt on NVMe).
No writes outside the configured scratch file.  Produces JSONL raw runs and a
CSV summary; content/alignment correctness is checked in a separate pass so it
does not pollute latency or CPU numbers.

Typical:
    TMPDIR=/data/agent-work/tmp python3 bench_pread.py --target-mib 512
"""
import argparse
import array
import ctypes
import json
import math
import mmap
import os
import platform
import random
import resource
import statistics
import struct
import sys
import threading
import time

import numpy as np

PAGE = 4096
MASK = 0x9E3779B97F4A7C15
FILE_BYTES = 1 << 30
CHUNK = 8 << 20
SEED = 0xC0FFEE
DATA_NAME = "page-pread-data-1GiB.bin"
META_NAME = "page-pread-data-1GiB.meta.json"


def gib(x):
    return x / (1 << 30)


def mib(x):
    return x / (1 << 20)


def aligned_view(size, alignment):
    """Return (raw mmap, memoryview) with the view address aligned."""
    alignment = max(alignment, 1)
    raw = mmap.mmap(-1, size + max(alignment, PAGE))
    base = ctypes.addressof(ctypes.c_char.from_buffer(raw))
    off = (-base) % alignment
    return raw, memoryview(raw)[off:off + size]


def ensure_data_file(path, size):
    meta_path = os.path.join(os.path.dirname(path), META_NAME)
    meta = {"version": 1, "size": size, "block": PAGE, "mask": MASK, "seed": 20261221}
    if os.path.exists(path) and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                old = json.load(f)
            if old == meta and os.path.getsize(path) == size:
                return meta, False
        except (OSError, ValueError):
            pass
    rng = np.random.default_rng(meta["seed"])
    tmp = path + ".tmp"
    with open(tmp, "wb", buffering=0) as f:
        for start in range(0, size, CHUNK):
            n = min(CHUNK, size - start)
            buf = bytearray(rng.integers(0, 256, n, dtype=np.uint8).tobytes())
            for b in range(0, n, PAGE):
                idx = (start + b) // PAGE
                struct.pack_into("<QQ", buf, b, idx, idx ^ MASK)
            f.write(buf)
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(meta_path, "w") as f:
        json.dump(meta, f, sort_keys=True)
    return meta, True


def next_offset(rng, size, delta):
    base = rng.randrange(0, FILE_BYTES - size - PAGE) & ~(PAGE - 1)
    return base + delta


def page_positions(offset, size):
    """Byte positions in the buffer that are 4096-byte file page boundaries."""
    first = (-offset) % PAGE
    if first + 16 > size:
        return []
    positions = list(range(first, size - 15, PAGE))
    if size <= 65536 or len(positions) <= 16:
        return positions
    # For 1 MiB reads sample evenly instead of checking 256 headers.
    step = max(1, len(positions) // 16)
    return positions[::step]


def check_pages(data, offset, size):
    checked = 0
    bad = []
    for pos in page_positions(offset, size):
        page = (offset + pos) // PAGE
        got, got2 = struct.unpack_from("<QQ", data, pos)
        checked += 1
        if got != page or got2 != (page ^ MASK):
            bad.append(f"pos={pos} page={page} got={got},{got2}")
    return checked, bad


def worker(wid, nops, fd, mode, size, delta, buf_align, barrier, out, errors):
    raw = None
    try:
        if mode == "direct":
            raw, view = aligned_view(size, buf_align or PAGE)
        rng = random.Random(SEED ^ (wid << 32) ^ (size << 8) ^ (delta << 1) ^ buf_align)
        lats = array.array("Q")
        barrier.wait()
        for _ in range(nops):
            off = next_offset(rng, size, delta)
            t0 = time.perf_counter_ns()
            if mode == "direct":
                n = os.preadv(fd, [view], off)
            else:
                n = len(os.pread(fd, size, off))
            t1 = time.perf_counter_ns()
            if n != size:
                errors.append(f"wid={wid} short_read n={n!r:.80} off={off}")
            lats.append(t1 - t0)
        out[wid] = lats
    except BaseException as exc:  # propagate to the main thread
        errors.append(f"wid={wid} exception {type(exc).__name__}: {exc}")
    finally:
        if raw is not None:
            del view
            raw.close()


def run_once(path, mode, size, workers, delta, buf_align, target_bytes):
    total_ops = max(256, target_bytes // size)
    per = [total_ops // workers + (1 if i < total_ops % workers else 0) for i in range(workers)]
    flags = os.O_RDONLY | (os.O_DIRECT if mode == "direct" else 0)
    fd = os.open(path, flags)
    try:
        # Drop clean page cache for both modes: O_DIRECT on btrfs can fall back
        # to buffered I/O for some offset/buffer combinations.
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        barrier = threading.Barrier(workers + 1)
        out = [None] * workers
        errors = []
        threads = [
            threading.Thread(
                target=worker,
                args=(i, per[i], fd, mode, size, delta, buf_align, barrier, out, errors),
                daemon=True,
            )
            for i in range(workers)
        ]
        for t in threads:
            t.start()
        barrier.wait()
        cpu0 = time.process_time_ns()
        t0 = time.perf_counter_ns()
        for t in threads:
            t.join()
        t1 = time.perf_counter_ns()
        cpu1 = time.process_time_ns()
    finally:
        os.close(fd)
    if errors:
        raise RuntimeError("; ".join(errors[:10]))
    lats = array.array("Q")
    for a in out:
        lats.extend(a)
    arr = np.frombuffer(lats, dtype=np.uint64).astype(np.float64) / 1000.0
    wall = (t1 - t0) / 1e9
    cpu = (cpu1 - cpu0) / 1e9
    return {
        "ops": len(arr),
        "bytes": len(arr) * size,
        "wall_s": wall,
        "iops": len(arr) / wall,
        "throughput_mib_s": mib(len(arr) * size) / wall,
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "max_us": float(arr.max()),
        "cpu_s": cpu,
        "cpu_pct": 100.0 * cpu / wall,
    }


def verify(path, ref_fd, mode, size, delta, buf_align, samples=200):
    flags = os.O_RDONLY | (os.O_DIRECT if mode == "direct" else 0)
    fd = os.open(path, flags)
    raw = None
    try:
        if mode == "direct":
            raw, view = aligned_view(size, buf_align or PAGE)
        rng = random.Random(SEED ^ 0x5EED ^ size ^ delta ^ buf_align ^ (samples << 16))
        pages = 0
        full = 0
        failures = []
        for i in range(samples):
            off = next_offset(rng, size, delta)
            if mode == "direct":
                n = os.preadv(fd, [view], off)
                data = bytes(view)
            else:
                data = os.pread(fd, size, off)
                n = len(data)
            if n != size or len(data) != size:
                failures.append(f"short n={n} off={off}")
                continue
            checked, bad = check_pages(data, off, size)
            pages += checked
            if bad:
                failures.append(f"page_header off={off}: {bad[:2]}")
            if i % 10 == 0:
                ref = os.pread(ref_fd, size, off)
                if data != ref:
                    failures.append(f"content_mismatch off={off}")
                full += 1
        return {"samples": samples, "pages_checked": pages, "full_compares": full,
                "failures": failures[:10], "failure_count": len(failures)}
    finally:
        if raw is not None:
            del view
            raw.close()
        os.close(fd)


def collect_env(path):
    def rd(p):
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError as exc:
            return f"unavailable: {exc}"
    env = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "path": path,
        "file_size": os.path.getsize(path),
        "statvfs_bsize": os.statvfs(path).f_bsize,
        "sysfs": {},
    }
    for dev in sorted(os.listdir("/sys/block")):
        q = f"/sys/block/{dev}/queue"
        if not os.path.isdir(q):
            continue
        env["sysfs"][dev] = {
            k: rd(f"{q}/{k}")
            for k in ("logical_block_size", "physical_block_size",
                      "optimal_io_size", "minimum_io_size", "rotational", "nr_requests")
        }
    try:
        with open("/proc/mounts") as f:
            env["mounts"] = [ln.strip() for ln in f if " /data " in ln or " /home " in ln]
    except OSError:
        env["mounts"] = []
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mib", type=int, default=512)
    ap.add_argument("--sizes", default="4096,8192,16384,65536,1048576")
    ap.add_argument("--workers", default="1,4,16")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--modes", default="buffered,direct")
    ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--smoke", action="store_true", help="tiny matrix to validate the harness")
    args = ap.parse_args()
    if args.smoke:
        args.target_mib = 8
        args.sizes = "4096,65536"
        args.workers = "1,4"

    scratch = os.environ.get("TMPDIR", "/data/agent-work/tmp")
    os.makedirs(scratch, exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(scratch, DATA_NAME)
    meta, created = ensure_data_file(path, FILE_BYTES)
    env = collect_env(path)
    env.update({"data_file_created": created, "data_meta": meta,
                "scratch_dir": scratch})
    with open(os.path.join(args.outdir, "environment.json"), "w") as f:
        json.dump(env, f, indent=2, sort_keys=True)

    ref_fd = os.open(path, os.O_RDONLY)
    sizes = [int(x) for x in args.sizes.split(",")]
    workers_list = [int(x) for x in args.workers.split(",")]
    buffered_align = [("off0", 0), ("off512", 512), ("off2048", 2048), ("off1", 1)]
    direct_align = [("off0_buf0", 0, 0), ("off512_buf0", 512, 0),
                    ("off0_buf512", 0, 512), ("off1_buf0", 1, 0)]
    records = []
    raw_path = os.path.join(args.outdir, "raw_runs.jsonl")
    with open(raw_path, "w") as raw:
        try:
            for mode in args.modes.split(","):
                variants = ([(a, d, 0) for a, d in buffered_align] if mode == "buffered"
                            else [(a, d, b) for a, d, b in direct_align])
                for size in sizes:
                    for workers in workers_list:
                        for name, delta, buf_align in variants:
                            for rep in range(args.repeats):
                                rec = {
                                    "mode": mode, "cache": "cold" if mode == "buffered" else "n/a",
                                    "size": size, "workers": workers, "align": name,
                                    "file_align": delta, "buf_align": buf_align,
                                    "target_bytes": args.target_mib << 20, "rep": rep,
                                    "loadavg_before": open("/proc/loadavg").read().split()[0],
                                }
                                try:
                                    m = run_once(path, mode, size, workers, delta, buf_align,
                                                 args.target_mib << 20)
                                    v = verify(path, ref_fd, mode, size, delta, buf_align)
                                    rec.update(m)
                                    rec["verify"] = v
                                except Exception as exc:
                                    rec["error"] = f"{type(exc).__name__}: {exc}"[:1000]
                                rec["loadavg_after"] = open("/proc/loadavg").read().split()[0]
                                records.append(rec)
                                raw.write(json.dumps(rec, sort_keys=True) + "\n")
                                raw.flush()
                                if "error" in rec:
                                    print(f"ERROR {mode} size={size} w={workers} {name}: "
                                          f"{rec['error'][:500]}", file=sys.stderr)
                                else:
                                    print(f"{mode:8s} size={size:7d} w={workers:2d} {name:12s} "
                                          f"rep={rep} {rec['throughput_mib_s']:8.1f} MiB/s "
                                          f"{rec['iops']:9.0f} IOPS p50={rec['p50_us']:8.1f}us "
                                          f"p99={rec['p99_us']:9.1f}us cpu={rec['cpu_pct']:6.1f}%",
                                          flush=True)
        finally:
            os.close(ref_fd)

    # Warm-cache control at 4 KiB / 16 workers.
    for name, delta in ([("off0", 0), ("off512", 512), ("off1", 1)]
                        if "buffered" in args.modes.split(",") else []):
        rec = {"mode": "buffered", "cache": "warm", "size": 4096, "workers": 16,
               "align": name, "file_align": delta, "buf_align": 0,
               "target_bytes": args.target_mib << 20}
        try:
            m = run_once_warm(path, 4096, 16, delta, args.target_mib << 20)
            rec.update(m)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
        with open(raw_path, "a") as raw:
            raw.write(json.dumps(rec, sort_keys=True) + "\n")
        print(f"warm     size=4096 w=16 {name:12s} "
              f"{rec.get('throughput_mib_s', float('nan')):8.1f} MiB/s", flush=True)

    fields = ["mode", "cache", "size", "workers", "align", "file_align", "buf_align",
              "rep", "loadavg_before", "loadavg_after", "ops", "wall_s", "iops",
              "throughput_mib_s", "p50_us", "p95_us", "p99_us", "max_us", "cpu_s",
              "cpu_pct", "error"]
    csv_path = os.path.join(args.outdir, "summary.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(fields) + "\n")
        for r in records:
            f.write(",".join(str(r.get(k, "")) for k in fields) + "\n")
    print(f"\nwrote {raw_path}\nwrote {csv_path}")


def run_once_warm(path, size, workers, delta, target_bytes):
    """Same as run_once but without dropping the page cache first."""
    total_ops = max(256, target_bytes // size)
    per = [total_ops // workers + (1 if i < total_ops % workers else 0) for i in range(workers)]
    fd = os.open(path, os.O_RDONLY)
    try:
        # Prime the cache with one sequential pass over the hottest range.
        os.pread(fd, min(FILE_BYTES, 64 << 20), 0)
        barrier = threading.Barrier(workers + 1)
        out = [None] * workers
        errors = []
        threads = [
            threading.Thread(target=worker,
                             args=(i, per[i], fd, "buffered", size, delta, 0,
                                   barrier, out, errors), daemon=True)
            for i in range(workers)
        ]
        for t in threads:
            t.start()
        barrier.wait()
        cpu0 = time.process_time_ns()
        t0 = time.perf_counter_ns()
        for t in threads:
            t.join()
        t1 = time.perf_counter_ns()
        cpu1 = time.process_time_ns()
    finally:
        os.close(fd)
    if errors:
        raise RuntimeError("; ".join(errors[:10]))
    lats = array.array("Q")
    for a in out:
        lats.extend(a)
    arr = np.frombuffer(lats, dtype=np.uint64).astype(np.float64) / 1000.0
    wall = (t1 - t0) / 1e9
    cpu = (cpu1 - cpu0) / 1e9
    return {"ops": len(arr), "bytes": len(arr) * size, "wall_s": wall,
            "iops": len(arr) / wall, "throughput_mib_s": mib(len(arr) * size) / wall,
            "p50_us": float(np.percentile(arr, 50)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "max_us": float(arr.max()), "cpu_s": cpu, "cpu_pct": 100.0 * cpu / wall}


if __name__ == "__main__":
    sys.exit(main())
