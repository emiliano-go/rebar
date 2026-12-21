#!/usr/bin/env python3
"""Probe O_DIRECT alignment constraints on the actual mounted filesystem.

Creates (or reuses) a scratch file, then tries O_DIRECT reads with independent
offset and user-buffer alignments.  Reports errno for every combination so the
minimum accepted boundary is measured, not assumed.

Run with TMPDIR pointing at the scratch filesystem, e.g.:
    TMPDIR=/data/agent-work/tmp python3 probe_alignment.py
"""
import ctypes
import errno
import json
import mmap
import os
import sys

PAGE = 4096
SIZE = PAGE
ALIGNMENTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def aligned_mmap(size, alignment):
    """Anonymous mmap with a slice whose address is `alignment`-aligned."""
    raw = mmap.mmap(-1, size + alignment)
    base = ctypes.addressof(ctypes.c_char.from_buffer(raw))
    off = (-base) % alignment
    view = memoryview(raw)[off:off + size]
    return raw, view, off


def preadv(fd, view, offset):
    return os.preadv(fd, [view], offset)


def main():
    scratch_dir = os.environ.get("TMPDIR", "/data/agent-work/tmp")
    path = os.path.join(scratch_dir, "probe-alignment.bin")
    pattern = bytes((i * 7 + 3) & 0xFF for i in range(8 * PAGE))
    with open(path, "wb") as f:
        f.write(pattern)
        f.flush()
        os.fsync(f.fileno())

    results = {"path": path, "page_size": os.sysconf("SC_PAGE_SIZE"),
               "file_system_block_size": os.statvfs(scratch_dir).f_bsize,
               "o_direct_open": None, "pread_direct": {}, "preadv_direct": {}}
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        results["o_direct_open"] = "ok"
    except OSError as e:
        results["o_direct_open"] = f"{e.errno}:{errno.errorcode.get(e.errno, '?')}:{e.strerror}"
        print(json.dumps(results, indent=2))
        return 1

    try:
        # os.pread with O_DIRECT: CPython's returned bytes buffer alignment is
        # not under our control.
        try:
            data = os.pread(fd, SIZE, 0)
            results["pread_direct"]["0/0"] = f"ok len={len(data)}"
        except OSError as e:
            results["pread_direct"]["0/0"] = f"{e.errno}:{errno.errorcode.get(e.errno, '?')}"

        for boff in ALIGNMENTS:
            raw, view, real_off = aligned_mmap(SIZE, boff)
            for foff in ALIGNMENTS:
                key = f"file={foff}/buf={boff}"
                try:
                    n = preadv(fd, view, foff)
                    ok = n == SIZE and bytes(view) == pattern[foff:foff + SIZE]
                    results["preadv_direct"][key] = f"ok n={n} content_ok={ok}"
                except OSError as e:
                    results["preadv_direct"][key] = f"{e.errno}:{errno.errorcode.get(e.errno, '?')}"
            del view
            raw.close()
    finally:
        os.close(fd)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
