# Served constrained/copy-gate decoder: measured exact EM

Date: 2026-12-21. Worktree `wt-jepa-research`. Follow-up to
[`E2E_IMAGE_TOOL.md`](E2E_IMAGE_TOOL.md). The text/memory JEPA NO-GO is not revisited.

## 0. Verdict

**3/10 exact (0.30) on the served path, below the 0.65 gate -> the image organ is PAUSED.**
No labeled screenshot collection should start.

| path | exact-target EM | mean latency/prompt |
|---|---|---|
| raw greedy Python arm (previous run) | 0.20 (2/10) | 3,699 ms |
| **served Rust backend, canonical grammar, copy gate** | **0.30 (3/10)** | **2,157 ms** |
| pre-registered gate for the served path | >= 0.65 | - |
| composed image->CLIP->served decoder exact EM | **0.268** | 126 ms CLIP + 2,157 ms decode |
| composed latency per image | - | **~2.28 s** |

The front end is not the problem (CLIP zero-shot 0.936, 126 ms). The shipped 3.08M byte arm
still loses argument values and query content even under the served constrained decode.

## 1. Setup

- Entry point: `organ.decoder.decode(text)` from the Rebar checkout, which reports
  `backend=rust` (the Rust decoder, canonical grammar on by default, copy gate as the
  shipped arm provides it). Warm-up call excluded from timings.
- Same 10 prompts as `E2E_IMAGE_TOOL.md`, `.venv` Python, 8 CPU threads, CPU only.
- Command (exit 0):

```bash
cd /home/eclipse/Documents/GitHub/rebar
NTHREADS=8 .venv/bin/python \
  /data/agent-work/wt-jepa-research/research/jepa-rust/served_probe.py
```

## 2. Measured outputs

| # | expected | served generated | exact | ms |
|---|---|---|---|---|
| 0 | schedule a meeting with Sara on Friday at 10:00 | schedule a meeting with Sara on Friday at 10:00 | **yes** | 3,465 |
| 1 | add car wax to my shopping list | add café to my shopping list | no | 2,328 |
| 2 | what is on my shopping list | what is on my shopping list | **yes** | 1,501 |
| 3 | log my insulin dose at noon | log my insulin dose at noon | **yes** | 2,526 |
| 4 | i spent 40 dollars on diesel | i spent 40 dollars on ticket | no | 2,977 |
| 5 | add a book called The Art of Racing to my reading list | add dune to my reading list | no | 1,526 |
| 6 | remember that my wifi password is green | remember that my wifi is net5 | no | 2,447 |
| 7 | what meetings do i have on Monday | what meetings do i have | no | 1,345 |
| 8 | how much did i spend this week | how much did i spend | no | 1,645 |
| 9 | mark my bicycle as bought | mark bread as bought | no | 1,815 |

Failures are content losses, not grammar violations: the grammar guarantees a legal
command shape, and the model fills it with drifted or dropped values (café/car wax,
ticket/diesel, dune/The Art of Racing, net5/green, bread/bicycle) or truncates the query
(no "on Monday", no "this week"). The copy gate does not make the argument exact.

## 3. Composition with the bridge

CLIP zero-shot per-class accuracy is unchanged (.936 mean). With served exact flags
`[1,0,1,1,0,0,0,0,0,0]`, composed exact EM = (.98 + .82 + .88)/10 = **0.268**.
For comparison, the perfect-bridge upper bound is 0.30.

## 4. Reading and next step

- The image organ is **paused**: adding an image surface would connect a 0.936 front end
  to a 0.30 text back end.
- The blocker is the output interface of the 3.08M arm: argument fidelity and query
  completeness under the served constrained decoder. This is consistent with the known
  brief ("real-arm probes 93.4% tool family; the bottleneck is the output
  interface/representation").
- Reopen only when the served decoder's exact EM on clean, canonical prompts clears 0.65
  (e.g. a larger arm, argument-constrained decoding, or an explicit copy/verify step).
  Then rerun the composed proxy before collecting any labeled screenshots.

## 5. Measured / modeled / open

**Measured**: 3/10 exact, per-prompt latency 1,345-3,465 ms, composed 0.268, backend=rust,
CLIP 0.936/126 ms.

**Modeled**: nothing new; GPU CLIP latency remains modeled.

**Open**: whether argument-constrained decoding or a larger arm fixes values; domain
shift on screenshots; product surface. No OCR/QA is claimed.

## 6. Sources

Recent (<= 6 months from 2026-12-21), used for the JEPA organ framing only:

- 360°-JEPA, https://arxiv.org/abs/2612.22573 (14 Dec 2026).
- LeVJEPA scaling, https://arxiv.org/abs/2612.06223 (3 Dec 2026).
- SADL, https://arxiv.org/abs/2611.21596 (16 Nov 2026).
- Why JEPA and LeJEPA can fail, https://arxiv.org/abs/2612.26987 (16 Dec 2026).
- The JEPA Paradox in Language, https://arxiv.org/abs/2607.23531 (26 Jul 2026).
- Text JEPA alignment, https://arxiv.org/abs/2610.39302 (29 Oct 2026).

Older but used: CLIP, https://arxiv.org/abs/2103.00020; SigLIP,
https://arxiv.org/abs/2303.15343; DINOv3, https://arxiv.org/abs/2508.10104.
