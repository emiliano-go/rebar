"""One copy each of the four helpers that were duplicated across the rebar eval scripts.

WHY THIS FILE EXISTS
The same four pieces of code had been copy-pasted into six or more scripts, and every copy had already
produced a measured bug:

  device selection   Twelve-plus scripts (run.py, shrink1.py, shrink2.py, pretrain40*.py, ...) write
                     dev = "cuda" inline, so they die with "Torch not compiled with CUDA" or "no CUDA
                     GPUs are available" on a CPU-only host. One helper makes that impossible.
  the document       eval_system.build_doc, eval_sizes.build and eval_position.build were three
                     variants of "KJV embedded in stories, filled to size_mb". They agreed only by
                     accident: one truncated stories with max(0, need) and the others with [:need],
                     which differ for size_mb below the KJV size (need goes negative, and [:need]
                     silently drops bytes from the END instead of the front). Merging them forced the
                     negative case to be written down once. build_doc(32) is byte-for-byte the old
                     eval_system.build_doc(32) - same total length and same KJV offset - and that was
                     checked against all three old builders before any caller was switched over.
  the gold tile      compare_indexes.py used to score retrieval against doc.find(answer_name), i.e.
                     the first occurrence of the answer ANYWHERE in the document, instead of the tile
                     holding the question's passage. Those differ in 94 of 150 cases (63%), so the
                     printed recall table was measuring retrieval against an arbitrary occurrence.
                     The corrected expression was then pasted into compare_hier.py and
                     index_compression.py as well; gold_tile() is that expression, in one place.
  GPU liveness       Liveness checks read nvidia-smi and then string-matched a process name against
                     text that could not contain it (one queried only pid and used_memory, then grepped
                     for "python"), so a live trainer was reported dead twice on 05/12/26. The query
                     below asks for pid and process_name, the only two columns that answer the
                     question, and reports "unknown" rather than "empty" when nvidia-smi cannot run -
                     an unanswerable query is not evidence of death.

Nothing here imports torch at module import time. The eval scripts (eval_sizes, eval_position,
compare_indexes, compare_hier, index_compression) are numpy/sklearn-only, and a document builder
should not cost a 2 s CUDA initialisation.
"""
from __future__ import annotations

import contextlib
import os
import subprocess

DIR = os.path.dirname(os.path.abspath(__file__))
KJV_PATH = os.path.join(DIR, "_paper", "kjv.txt")
STORIES_PATH = os.path.join(DIR, "spike_weights", "stories.txt")

__all__ = [
    "DIR", "KJV_PATH", "STORIES_PATH",
    "pick_device", "build_doc", "gold_tile", "file_lock", "claim_lock", "LockBusy",
    "gpu_compute_pids",
]


# --------------------------------------------------------------------------------------- device ---
def pick_device():
    """"cuda" if this host can actually use it, else "cpu".

    Hardcoding dev = "cuda" is a crash on every CPU-only host, and CUDA_VISIBLE_DEVICES="" turns even a
    GPU box into one. This is the single answer to "which device", so a script cannot get it wrong.
    """
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------- document ---
def build_doc(size_mb=32, placement="middle"):
    """Build the evaluation document: the whole KJV embedded in KJV-free stories, filled to size_mb.

    The KJV must be embedded at every size or the QA facts are simply absent and the size sweep would
    measure the absence of data instead of the cost of scale. Stories fill the remainder, so the
    document really is size_mb megabytes and the facts really are buried.

    placement:
      "start"   KJV first, stories after              (KJV offset 0)
      "middle"  stories split in half, KJV between    (KJV offset len(stories)//2)  <- default
      "end"     stories first, KJV last               (KJV offset len(stories))

    Returns (doc_bytes, meta) where meta carries the byte counts and the KJV offset. Callers that only
    want the bytes write `doc, _ = build_doc(...)`.

    Sizes below the KJV (about 4.14 MB) are legal and deliberate: need = size_mb*1MiB - len(kjv) goes
    negative, no stories fit, and the document is the bare KJV (4,141,812 bytes, 4,044 tiles at
    tile=1024). That is what the recorded 1 MB row of the size sweep measured; truncating stories with
    the negative slice instead would have silently kept 1 MB of stories minus the KJV and produced a
    document of the wrong size.

    build_doc() with no arguments reproduces the old eval_system.build_doc(32) exactly: same total
    length and same KJV offset (14,706,310).
    """
    if placement not in ("start", "middle", "end"):
        raise ValueError("placement must be 'start', 'middle' or 'end', got %r" % (placement,))
    kjv = open(KJV_PATH, "rb").read()
    need = size_mb * 1024 * 1024 - len(kjv)
    stories = open(STORIES_PATH, "rb").read()[:max(0, need)]
    if placement == "start":
        doc, off = kjv + stories, 0
    elif placement == "end":
        doc, off = stories + kjv, len(stories)
    else:
        cut = len(stories) // 2
        doc, off = stories[:cut] + kjv + stories[cut:], cut
    meta = {"stories": len(stories), "kjv": len(kjv), "kjv_offset": off,
            "size_mb": size_mb, "placement": placement}
    return doc, meta


def gold_tile(doc, item, tile=1024):
    """The tile that holds the QUESTION'S PASSAGE, or None if the passage is not in the document.

    Not doc.find(item["answer"]): the answer name occurs many times in a 32 MB document, and the first
    occurrence is the right tile in only 37% of the 150 questions (94 of 150 wrong). Scoring recall
    against it made the retrieval tables meaningless. The passage prefix is the only offset that
    identifies where the question was actually answerable from; 80 bytes is enough to be unique in
    practice and short enough to survive whitespace normalisation in the QA set.
    """
    pos = doc.find(item["passage"].encode()[:80])
    return pos // tile if pos >= 0 else None


# ----------------------------------------------------------------------------------------- lock ---
class LockBusy(RuntimeError):
    """Raised when another live process holds the lock. Carries the holder's pid (or None)."""

    def __init__(self, path, pid):
        self.path, self.pid = path, pid
        super().__init__("lockfile %s is held by live pid %s - refusing to start" % (path, pid))


def _read_pid(path):
    """The pid recorded in a lockfile, or None if it is missing, empty or not a positive integer."""
    try:
        raw = open(path).read().strip()
        pid = int(raw)
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def _pid_alive(pid):
    """True/False for "this pid exists", with PermissionError counted as ALIVE.

    qa_fresh.py's reference version catches OSError and treats every case as dead, which includes
    PermissionError - a live process owned by someone else would then have its lock deleted and two
    trainers would run. Only ProcessLookupError (ESRCH) proves the process is gone; anything else
    means "a process is there that we may not signal".
    """
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


@contextlib.contextmanager
def file_lock(path):
    """Single-writer lockfile with stale-lock self-healing. Yields the pid that now owns the lock.

    Acquiring:
      - the lock is created with O_CREAT|O_EXCL, so two processes starting in the same instant cannot
        both win the way a check-then-write sequence lets them;
      - if it already exists, the recorded pid is tested with os.kill(pid, 0);
      - a dead holder (or an unreadable/empty file, retried for ~1 s so a lock caught mid-write is not
        mistaken for garbage) is removed and the acquisition retried - this is the qa_fresh.py
        recovery behaviour, the one that lets a crashed run be restarted without hand-deleting files;
      - a live holder raises LockBusy. Two trainers writing one checkpoint is how 50k steps were
        nearly overwritten on 03/12/26; refusing to start is the whole point.

    Releasing: the finally clause removes the lock only if it still names this process, so a lock that
    was already declared stale and re-acquired by somebody else is never deleted out from under them.

    Not reentrant. Deliberately does not wait: a queueing trainer that silently starts 20 minutes
    later on a different checkpoint state is worse than one that refuses immediately.
    """
    import time

    pid = os.getpid()
    for _ in range(50):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = _read_pid(path)
            if holder is None and os.path.exists(path) and _file_age(path) < 1.0:
                # Caught another process between create and write: wait for its pid rather than
                # deleting a lock that is about to be valid.
                time.sleep(0.2)
                continue
            if holder is not None and _pid_alive(holder):
                raise LockBusy(path, holder)
            print("removing stale lock %s (holder pid %s is gone) - recovering"
                  % (os.path.basename(path), holder), flush=True)
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(pid))
            f.flush()
            os.fsync(f.fileno())
        break
    else:
        raise LockBusy(path, _read_pid(path))
    try:
        yield pid
    finally:
        if _read_pid(path) == pid:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass


def _file_age(path):
    try:
        import time
        return max(0.0, time.time() - os.path.getmtime(path))
    except OSError:
        return 0.0


def claim_lock(path):
    """Hold the lock for the rest of this process's life; released by atexit, or by recovery if killed.

    Training scripts want the lock to cover the whole run, not a lexical block. This is that, so the
    release cannot be misplaced by an edit that moves code out of a `with` body - the 03/12/26
    double-trainer incident happened because nothing tied the lock's lifetime to the trainer's. A
    killed process leaves the file behind, and the next run self-heals it via the dead-pid path.
    """
    import atexit

    cm = file_lock(path)
    cm.__enter__()
    atexit.register(lambda: cm.__exit__(None, None, None))
    return os.getpid()

# ------------------------------------------------------------------------------------ GPU query ---
def gpu_compute_pids():
    """[(pid, process_name), ...] for the processes nvidia-smi sees on the compute devices.

    This is the fix for the 05/12/26 incident: a liveness check queried pid,used_memory and then
    searched the output for "python", a word those two columns cannot contain, so it reported "dead"
    twice while the trainer was running. pid and process_name are the columns that answer the
    question, and process_name is what a caller should match on.

    Returns None - not [] - when nvidia-smi cannot be run at all (no driver, no binary, timeout,
    non-zero exit). "I could not ask" and "nothing is running" are different facts and collapsing them
    into an empty list is what made the old check lie. Callers must branch:

        pids = gpu_compute_pids()
        if pids is None:            # unknown, NOT dead
            ...
        elif any("pretrain40" in name for _, name in pids):
            ...

    An empty list means nvidia-smi answered and nothing is on the GPU.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    rows = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, _, name = line.partition(",")
        pid_s, name = pid_s.strip(), name.strip()
        if not pid_s.isdigit():
            continue                      # "[N/A]" and header leftovers
        rows.append((int(pid_s), name))
    return rows
