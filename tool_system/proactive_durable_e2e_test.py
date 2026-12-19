#!/usr/bin/env python3
"""End-to-end durable proactive execution with real worker processes.

This suite is deliberately not a mock: a worker is a separate process with
its own SQLite handle, and "the worker died" is a real SIGKILL. It proves the
four failure modes the design exists for:

  1. a worker killed after its side effect does not repeat it;
  2. a worker killed before its side effect has the job picked up later;
  3. several workers draining one queue run every job exactly once;
  4. a lease left by a dead worker is recovered instead of stuck.

It also prints the lease throughput it measured (batch vs one-at-a-time), so
a regression in the claim path is visible as a number and not only as a
timeout.

Run: python3 tool_system/proactive_durable_e2e_test.py
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

fails = 0


def gate(name, cond, detail=""):
    global fails
    print(("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       "" if cond else " :: " + str(detail)[:300])))
    if not cond:
        fails += 1


# ---------------------------------------------------------------------------
# Worker mode: run as a separate process
# ---------------------------------------------------------------------------
def worker_main(argv):
    import proactive_jobs as pj
    args = dict(zip(argv[::2], argv[1::2]))
    db, tenant, marker_dir, effect_file = (args["--db"], args["--tenant"],
                                          args["--markers"],
                                          args["--effects"])
    mode = args.get("--mode", "normal")
    lease = float(args.get("--lease", "30"))
    stop_after = float(args.get("--seconds", "20"))
    store = pj.DurableJobStore(db, tenant=tenant, jitter=0,
                               lease_seconds=lease)
    end = time.time() + stop_after
    empty = 0
    while time.time() < end and empty < 6:
        # A worker is also the recovery path: the lease of a process that
        # died is requeued here, not only by a test that knows it died.
        store.recover_expired(now=time.time())
        jobs = store.claim("worker-%d" % os.getpid(), 1, now=time.time())
        if not jobs:
            empty += 1
            time.sleep(0.03)
            continue
        empty = 0
        job = jobs[0]
        index = (job.get("payload") or {}).get("i")
        with open(os.path.join(marker_dir, "claimed-%s" % index), "w") as fh:
            fh.write(str(job["id"]))
        if mode == "sleep-before-effect":
            time.sleep(60)
        key = "append:%s" % index
        state, _detail = store.effect_begin(
            job["id"], job["fence"], key, now=time.time())
        if state == "run":
            with open(effect_file, "a") as fh:
                fh.write("%s\n" % index)
                fh.flush()
                os.fsync(fh.fileno())
            store.effect_resolve(key, job["fence"], True, detail="line",
                                 now=time.time())
        elif state != "done":
            raise SystemExit("effect %s is %s" % (key, state))
        with open(os.path.join(marker_dir, "effect-%s" % index), "w") as fh:
            fh.write("done")
        if mode == "sleep-after-effect":
            time.sleep(60)
        store.complete(job["id"], job["lease_token"], job["fence"],
                       {"i": index}, now=time.time())


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def wait_for(path, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if os.path.exists(path):
            return True
        time.sleep(0.02)
    return False


def spawn(script, db, tenant, markers, effects, mode="normal", lease=30,
          seconds=20):
    return subprocess.Popen(
        [sys.executable, script, "worker",
         "--db", db, "--tenant", tenant, "--markers", markers,
         "--effects", effects, "--mode", mode, "--lease", str(lease),
         "--seconds", str(seconds)])


def kill(proc):
    try:
        os.kill(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.terminate()


def effects_lines(path):
    try:
        with open(path) as fh:
            return [line.strip() for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def wait_job(store, key, state, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        job = store.get_by_key(key)
        if job is not None and job.get("state") == state:
            return job
        time.sleep(0.02)
    return store.get_by_key(key)


def main(script):
    import proactive_jobs as pj
    root = tempfile.mkdtemp(prefix="proactive_e2e_")
    db = os.path.join(root, "jobs.db")
    markers = os.path.join(root, "markers")
    effects = os.path.join(root, "effects.txt")
    os.makedirs(markers, exist_ok=True)
    store = pj.DurableJobStore(db, tenant="alice", jitter=0,
                               lease_seconds=2, base_backoff=1,
                               max_backoff=2)

    # 1. killed after the side effect: the effect ledger must say "done".
    store.enqueue("task", "kill:after:0", {"i": 0})
    proc = spawn(script, db, "alice", markers, effects,
                 mode="sleep-after-effect", lease=2)
    applied = wait_for(os.path.join(markers, "effect-0"))
    kill(proc)
    first_lines = effects_lines(effects)
    gate("the first worker applied its side effect", applied
         and first_lines == ["0"], first_lines)
    time.sleep(2.2)  # let the killed worker's lease expire
    recovered = store.recover_expired(now=time.time())
    gate("the dead worker's lease is recovered",
         any(r["id"] == store.get_by_key("kill:after:0")["id"]
             for r in recovered), recovered)
    proc = spawn(script, db, "alice", markers, effects, lease=30)
    done = wait_job(store, "kill:after:0", pj.SUCCEEDED)
    proc.terminate()
    proc.wait(timeout=10)
    gate("the reclaimed job completes without repeating the side effect",
         done is not None and done["state"] == pj.SUCCEEDED
         and effects_lines(effects) == ["0"], effects_lines(effects))
    gate("the reclaim is visible as a higher fencing token",
         done is not None and done["fence"] >= 2, done and done["fence"])

    # 2. killed before the side effect: the work must still happen once.
    store.enqueue("task", "kill:before:1", {"i": 1})
    proc = spawn(script, db, "alice", markers, effects,
                 mode="sleep-before-effect", lease=2)
    claimed = wait_for(os.path.join(markers, "claimed-1"))
    kill(proc)
    gate("the second worker was killed before its side effect", claimed
         and "1" not in effects_lines(effects), effects_lines(effects))
    time.sleep(2.2)
    proc = spawn(script, db, "alice", markers, effects, lease=30)
    done = wait_job(store, "kill:before:1", pj.SUCCEEDED)
    proc.terminate()
    proc.wait(timeout=10)
    gate("the interrupted work is executed exactly once after recovery",
         done is not None and done["state"] == pj.SUCCEEDED
         and effects_lines(effects).count("1") == 1, effects_lines(effects))

    # 3. concurrent workers: every job exactly once, no double effect.
    for i in range(20, 40):
        store.enqueue("task", "conc:%d" % i, {"i": i})
    workers = [spawn(script, db, "alice", markers, effects, lease=30,
                     seconds=25) for _ in range(4)]
    end = time.time() + 30
    while time.time() < end:
        states = [j["state"] for j in store.list_jobs(limit=100)
                  if str(j["dedupe_key"]).startswith("conc:")]
        if states and all(s == pj.SUCCEEDED for s in states):
            break
        time.sleep(0.1)
    for proc in workers:
        proc.terminate()
    for proc in workers:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            kill(proc)
    lines = effects_lines(effects)
    concurrent = [line for line in lines if 20 <= int(line) < 40]
    gate("concurrent workers run each job exactly once",
         sorted(concurrent) == [str(i) for i in range(20, 40)],
         (len(concurrent), len(set(concurrent))))
    gate("no job was left leased by a killed worker",
         all(j["state"] != pj.LEASED for j in store.list_jobs(limit=100)),
         store.stats())

    # 4. throughput: batch claims amortise the write transaction.
    total = 600

    def claim_rate(limit, name):
        bench = pj.DurableJobStore(
            os.path.join(root, "bench-%s.db" % name), tenant="alice",
            jitter=0, quotas={"max_active_jobs": total + 10,
                              "max_active_leases": total + 10})
        for i in range(total):
            bench.enqueue("task", "bench:%d" % i, {"i": i})
        started = time.perf_counter()
        claimed = 0
        while claimed < total:
            jobs = bench.claim("bench", limit, now=time.time())
            if not jobs:
                break
            claimed += len(jobs)
        return claimed / (time.perf_counter() - started)

    flat = claim_rate(1, "flat")
    batched = claim_rate(50, "batch")
    print("MEASURE lease throughput: one-at-a-time %.0f/s, batch-50 %.0f/s"
          % (flat, batched))
    gate("batch claiming is not slower than flat claiming",
         batched >= flat * 0.9, (flat, batched))
    gate("the measured batch rate clears the design budget",
         batched >= 300, batched)
    print("\n%d fail(s)" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker_main(sys.argv[2:])
        sys.exit(0)
    sys.exit(main(os.path.abspath(__file__)))
