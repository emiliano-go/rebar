# 4 KiB page-aligned `os.pread` / O_DIRECT reads on local NVMe

Date: 2026-12-21 (America/Montevideo).  Host: `equinox`, Linux 7.3.5-arch1-1, 16 CPUs,
Python 3.14.10, 1 GiB incompressible scratch file on `/data`.

**Scope:** local hardware only.  The smartphone/UFS part was explicitly deferred by
the owner.  No UFS hardware was present, and nothing below claims to measure one.

## Bottom line

1. **The NVMe device reports a 512-byte boundary, not 4096.**  `logical_block_size =
   512`, `physical_block_size = 512`, `minimum_io_size = 512`, `optimal_io_size = 0`
   for both `nvme0n1` and `nvme1n1`.  The 4096-byte figure is the OS page size and the
   btrfs block size (`statvfs` 4096), not a reported NVMe page.
2. **The effective O_DIRECT boundary is 4096 bytes, set by btrfs.**  O_DIRECT accepts
   file offsets and buffers misaligned down to 1 byte without `EINVAL`, but only
   4096-aligned file offsets get true direct I/O; 512- and 1-byte offsets are served
   through the buffered path (proved by cache-hit latency, then reproduced cold).
3. **Buffer alignment is irrelevant** on this stack: a 512-byte-offset buffer with a
   4096-aligned file offset stayed on the direct path and performed within noise of
   the fully aligned case.
4. **16-way concurrency helps substantially but sublinearly:** 5.4x (4 KiB buffered),
   8.2x (4 KiB direct), 8.7x (64 KiB buffered), 6.3x (64 KiB direct), 4.7x (1 MiB
   buffered), 3.2x (1 MiB direct) versus one worker.
5. **4 KiB alignment does not improve genuine direct reads**; its only measurable
   effect is avoiding the silent buffered fallback.  Buffered reads show no
   consistent 4 KiB-alignment penalty (ratios 0.89-1.11 at 4 KiB/16 workers, within
   run-to-run noise).

## Measured storage stack

| Item | Value | Source |
|---|---|---|
| `/data` backing device | `/dev/mapper/nvme_data` (crypt) on `nvme0n1p2` | `findmnt`, `lsblk` |
| NVMe model | `HS-SSD-FUTURE Lite 1024G`, fw `HS25314`, serial `30161654048` | `/sys/class/nvme/nvme0` |
| Second NVMe | `HS-SSD-WAVE_P_ 512G` (`nvme1n1`, holds `/home`), not benchmarked | `lsblk` |
| Filesystem | btrfs, `rw,noatime,compress=zstd:3,ssd,space_cache=v2` | `findmnt` |
| Encryption | dm-crypt/LUKS layer (`nvme_data`) | `lsblk` TYPE `crypt` |
| Logical / physical / minimum / optimal I/O | 512 / 512 / 512 / 0 bytes | `/sys/block/nvme0n1/queue/*` |
| Filesystem block size | 4096 bytes | `statvfs` / `stat -f` |
| System page size | 4096 bytes | `getconf PAGE_SIZE` |
| Rotational | 0 (NVMe) | sysfs |

`blockdev --getss/--getpbsz` on `/dev/nvme0n1` and `/dev/mapper/nvme_data` returned
exit 1 (`Permission denied`) because this session is uid 1000 and cannot open block
devices.  `nvme` CLI is not installed, so NVMe Identify / LBA-format data was **not
available**; the sysfs queue values above are the authoritative host-visible data.
The NAND page of the drive is hidden behind the FTL and is not host-addressable.

## Method

- Code: [`bench_pread.py`](bench_pread.py), [`probe_alignment.py`](probe_alignment.py),
  [`analyze_results.py`](analyze_results.py).
- Scratch file: `/data/agent-work/tmp/page-pread-data-1GiB.bin`, 1 GiB of
  incompressible random data with a 16-byte page-index header at every 4096-byte
  boundary; `fsync`ed before use.
- Reads: random offsets, 256 MiB per run, sizes 4 KiB / 8 KiB / 16 KiB / 64 KiB / 1 MiB,
  1 / 4 / 16 threads, buffered `os.pread` and `O_DIRECT` + `os.preadv` into an
  anonymous `mmap` buffer.  Every run drops clean page cache with
  `posix_fadvise(DONTNEED)` first.
- Alignment variants: file offset 0, 512, 2048, 1 (buffered); file offset 0/512/1 with
  a 4096-aligned buffer, and file offset 0 with a 512-byte-offset buffer (direct).
- Latency is the `pread`/`preadv` call only, per operation; p50/p95/p99 from every
  operation.  CPU is `CLOCK_PROCESS_CPUTIME_ID` over wall time (all threads).
- Correctness, separate from timing: 200 sampled reads per run, every 4096-page
  header in the returned range checked against the expected page index, and every
  10th sample compared byte-for-byte against a buffered reference read.
- Two repetitions per configuration; medians are reported.

## Results

### Throughput (MiB/s) and IOPS, 4 KiB-aligned, medians of 2 runs

| workload | 1 worker | 4 workers | 16 workers | 16w / 1w |
|---|---|---|---|---|
| 4 KiB buffered | 26.4 (6,759 IOPS) | 92.0 (23,539) | 143.3 (36,690) | 5.43x |
| 4 KiB O_DIRECT | 18.6 (4,766) | 51.0 (13,056) | 153.4 (39,275) | 8.24x |
| 64 KiB buffered | 123.5 (1,976) | 409.9 (6,558) | 1,079.0 (17,264) | 8.74x |
| 64 KiB O_DIRECT | 239.1 (3,826) | 616.3 (9,861) | 1,513.4 (24,214) | 6.33x |
| 1 MiB buffered | 330.7 (331) | 851.1 (851) | 1,558.9 (1,559) | 4.71x |
| 1 MiB O_DIRECT | 848.6 (849) | 1,210.0 (1,210) | 2,735.3 (2,735) | 3.22x |

4 KiB / 16 workers latency: buffered p50 180.2 us, p95 2,051.6 us, p99 3,810.0 us,
CPU 116%; O_DIRECT p50 153.5 us, p95 1,765.0 us, p99 3,914.1 us, CPU 102%.
CPU above 100% means more than one core across the threads.

Warm page-cache control (4 KiB, 16 workers): 517.9 MiB/s, 132,591 IOPS, p50 2.7 us,
p99 3,156.8 us, versus 143.3 MiB/s cold: the cold path is ~3.6x slower, so the
storage stack, not the Python/thread layer, dominates the cold numbers.

### Alignment

Relative throughput at 4 KiB, 16 workers (1.000 = the same workload at offset 0):

| variant | buffered | O_DIRECT |
|---|---|---|
| file offset 512 | 0.912 | 0.941 |
| file offset 2048 | 0.889 | not tested |
| file offset 1 | 0.961 | 0.947 |
| buffer offset 512 | n/a (buffer alignment is not meaningful for `os.pread`) | 0.972 |

At 1 MiB / 16 workers O_DIRECT: offset 512 = 0.573, offset 1 = 0.715, buffer 512 =
1.138.  The 512/1 offsets are slower because they take the buffered path, not
because of a hardware penalty; the 512-byte buffer offset is not slower.

**Direct evidence for the buffered fallback:** in the first pass (no cache drop
before O_DIRECT), 512/1-byte file offsets had p50 3.3-8.2 us, versus 77-180 us for
aligned O_DIRECT, i.e. page-cache hits.  After adding `DONTNEED` before every run,
the same 4 KiB/16-worker variants had p50 169-175 us and throughput in the
buffered range, while aligned O_DIRECT stayed at ~154 us p50.  The kernel provides no counter here to
prove the fallback, so this is a timing-based inference, but it is consistent
across sizes and worker counts.

### Boundary probe

`probe_alignment.py` tried 13 file-offset alignments x 13 buffer alignments
(1, 2, 4, ..., 4096) with O_DIRECT.  All 169 combinations returned the correct
4096 bytes and the expected file content.  The layer therefore accepts 1-byte
alignment silently; acceptance alone cannot be used to infer the hardware
boundary.  The 512-byte value comes from sysfs, and 4096 is the btrfs/OS
granularity that determines actual direct-I/O behavior.

## Correctness

240 timed runs x 200 sampled reads: **367,200 page headers checked, 4,800
full-content comparisons, 0 failures**.  Every timed operation also checked the
returned byte count.  No short reads occurred in the final passes.

## Commands and exit codes

| command | exit |
|---|---|
| `./capture_topology.sh` (read-only; output `topology.txt`) | 0 |
| `TMPDIR=/data/agent-work/tmp python3 probe_alignment.py` | 0 |
| `python3 bench_pread.py --smoke` (first harness version) | 1 (harness bug: buffer boundary at end of read; fixed) |
| `python3 bench_pread.py --smoke` (fixed) | 0 |
| `python3 bench_pread.py --target-mib 256 --repeats 2` (pass 1; buffered results kept, direct superseded) | 0 |
| `python3 bench_pread.py --target-mib 256 --repeats 2 --modes direct --outdir direct_rerun` (pass 2, cache drop fixed) | 0 |
| `python3 analyze_results.py` | 0 |

`commands.log` records the two full benchmark commands with timestamps and exit
codes.  No destructive operations were performed; the only large write is the
scratch file under `/data/agent-work/tmp`.

## Residuals and limitations

- **Host load was high:** 1-minute load average ranged 29.7-51.1 on 16 CPUs during
  the runs.  Absolute MiB/s and IOPS are depressed and noisy; compare ratios, not
  peaks.
- **Repetition spread:** median (max-min)/median throughput across the two
  repetitions was 7.3% (max 36.3%).  Small differences below that are not
  meaningful.
- **Not raw NVMe:** every number traverses dm-crypt and btrfs with `compress=zstd:3`
  on a shared filesystem.  They measure the mounted stack, as instructed.
- **NVMe Identify / LBA format unavailable** (no `nvme` CLI, no block-device
  permission).  Logical/physical sizes are from sysfs.
- **O_DIRECT fallback is inferred from timing**, not from a kernel counter.
- **Payload verification is sampled:** all page headers were checked, but full
  byte-for-byte content was checked on 1 in 10 sampled reads.
- The scratch file remains at `/data/agent-work/tmp/page-pread-data-1GiB.bin`
  (1 GiB) for reproducibility.

## Artifacts

- [`TABLES.md`](TABLES.md) - full generated tables for all sizes/workers/alignments.
- [`summary.csv`](summary.csv) - merged medians input, one row per run.
- [`raw_runs.jsonl`](raw_runs.jsonl) - every run with latency, CPU, load, verification.
- [`environment.json`](environment.json) - captured host/queue/mount facts.
- [`topology.txt`](topology.txt) - read-only topology commands and exit codes.
- [`pass1/`](pass1/) - first pass (buffered data used; direct data superseded).
- [`direct_rerun/`](direct_rerun/) - O_DIRECT pass with cache drop before every run.
