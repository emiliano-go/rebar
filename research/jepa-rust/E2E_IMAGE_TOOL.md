# End-to-end image -> CLIP -> Rebar decoder proxy: measured result

Date: 2026-12-21. Worktree `wt-jepa-research`. Pre-registration:
[`E2E_IMAGE_TOOL_PREREG.md`](E2E_IMAGE_TOOL_PREREG.md) (written before the run).
Code: [`decoder_probe.py`](decoder_probe.py); CLIP embeddings reused from
[`IMAGE_TEXT_BRIDGE.md`](IMAGE_TEXT_BRIDGE.md). The text/memory JEPA NO-GO is not revisited.

## 0. Verdict

**NO-GO by the pre-registered rule.**

| pre-registered condition | threshold | measured | pass |
|---|---|---|---|
| decoder exact-target EM on 10 clean prompts | >= 0.65 | **0.20** (2/10) | **no** |
| end-to-end exact EM (500 queries) | >= 0.60 | **0.17** | **no** |
| total CPU latency per image | <= 350 ms | **~3,825 ms** (126 ms CLIP + 3,699 ms decode) | **no** |

The bridge is not the failure: CLIP zero-shot is 0.936. The failure is the **text-side
output interface** of the 3.08M arm under raw greedy decoding (2/10 exact, 3/10 wrong
operation or refusal), and the Python arm's generation speed (no KV cache). This is the
known bottleneck, now measured end to end.

## 1. Setup

- 500 CIFAR-10 queries (50/class), CLIP ViT-B/32 zero-shot predictions (cached).
- 10 CIFAR classes mapped to 10 Rebar prompts covering 10 tool.action pairs. **The mapping
  is arbitrary** and is a plumbing device, not a semantic claim.
- Each prompt fed to the shipped 3.08M byte arm (`models/rebar-intent-v3d.pt`) in the served
  prompt format `EOT + text + "\ntool> "`, greedy, max 80 bytes, 8 CPU threads.
- Predicted operation = exact match of the generated target to one of the 10 expected
  targets; no match = "other" (a miss). This was fixed before the run.

Command (exit 0):

```bash
cd /home/eclipse/Documents/GitHub/rebar
NTHREADS=8 .venv/bin/python /data/agent-work/wt-jepa-research/research/jepa-rust/decoder_probe.py
```

## 2. Measured decoder outputs

| class | expected canonical | generated (greedy) | exact | ms |
|---|---|---|---|---|
| airplane | schedule a meeting with Sara on Friday at 10:00 | schedule a meeting with Sam on Friday at 10:00 | no | 7,293 |
| automobile | add car wax to my shopping list | add cereal to my shopping list | no | 5,368 |
| bird | what is on my shopping list | what is on my shopping list | **yes** | 2,687 |
| cat | log my insulin dose at noon | log my insulin dose at noon | **yes** | 3,454 |
| deer | i spent 40 dollars on diesel | i spent 40 dollars on hotel | no | 4,367 |
| dog | add a book called The Art of Racing to my reading list | add middlemarch to my reading list | no | 7,554 |
| frog | remember that my wifi password is green | remember that my wifi password is net7 | no | 3,396 |
| horse | what meetings do i have on Monday | none | no | 302 |
| ship | how much did i spend this week | none | no | 133 |
| truck | mark my bicycle as bought | remember that my bike is a red trek | no | 2,435 |

Failure modes: argument values drift or are invented (Sam/Sara, cereal/car wax,
hotel/diesel, Middlemarch/The Art of Racing, net7/green) despite the values being present in
the input; two queries refuse (`none`); one prompt is routed to a different tool
(`shopping.edit` -> `facts.create`). Under the served path, grammar constraints and the copy
gate are meant to fix exactly these; raw greedy decode does not have them.

## 3. Composition

Per-class CLIP zero-shot accuracy (500 queries): airplane .98, automobile .96, bird .82,
cat .88, deer .90, dog .94, frog .90, horse 1.00, ship .98, truck 1.00; mean .936.

- Pre-registered exact EM: sum over classes of `acc_c * exact_c` = **0.17**
  (only bird and cat are exact).
- Upper bound with a perfect bridge: 0.20 (decoder exact alone).

Post-hoc, **not pre-registered**: judging tool+action semantically, 7 of 10 prompts are the
right operation (the 3 misses are horse, ship, truck), which would put composed tool+action
at about 0.638. I report it only as a softer reading; the pre-registered rule uses exact
match and fails.

## 4. Domain gap and blocker

The CIFAR -> tool mapping is arbitrary: a pass would only have shown that the plumbing
works. It did not pass. The exact blockers for a real end-to-end test are:

1. **No labeled image -> tool/action corpus** (screenshots/documents with intents).
2. **No product image surface** (upload, storage, UI).
3. **No simple runnable entry to the served constrained decoder**: the full grammar +
   copy-gate path is inside the tool system, not a CLI; this proxy used the raw arm.

## 5. Minimal design for the real test

1. Collect 300-1,000 screenshots/document images with tool/action/arg labels (or weak
   labels from the canonical text they contain).
2. Front end: CLIP/SigLIP image tower (measured 0.936 zero-shot on CIFAR, 126 ms CPU) ->
   top-k text prototypes injected into the decoder prompt.
3. Text side: the **served** Rust decoder with grammar and copy gates (KV cache), not the
   Python arm; measure raw-vs-served exact EM on the same prompts first.
4. Pre-register: tool/action EM after the floor, argument exact EM, p95 latency, and a
   matched no-image baseline (text-only from the same labels).
5. Stop rule: if the served decoder's exact EM on clean prompts is below ~0.65, fix the
   output interface before adding any image surface.

## 6. Measured / modeled / open

**Measured**: decoder exact EM 2/10; composed exact EM 0.17; CLIP 0.936 at 126 ms; Python
decode 133-7,554 ms per prompt; the failure strings above.

**Modeled**: served Rust decode latency (earlier serving report: 26-145 ms for a 64-byte
prefill), tool+action EM under the served path, GPU CLIP latency.

**Open**: served-path exact EM, argument EM, domain-shift accuracy on screenshots, product
surface. The image organ remains conditional; the text-side output interface is the
bottleneck to fix first.

## 7. Sources

Recent (<= 6 months from 2026-12-21):

- 360°-JEPA, https://arxiv.org/abs/2612.22573 (14 Dec 2026).
- LeVJEPA scaling, https://arxiv.org/abs/2612.06223 (3 Dec 2026).
- SADL, https://arxiv.org/abs/2611.21596 (16 Nov 2026).
- Why JEPA and LeJEPA can fail, https://arxiv.org/abs/2612.26987 (16 Dec 2026).
- The JEPA Paradox in Language, https://arxiv.org/abs/2607.23531 (26 Jul 2026).
- Text JEPA alignment, https://arxiv.org/abs/2610.39302 (29 Oct 2026).

Older but used:

- CLIP, https://arxiv.org/abs/2103.00020; SigLIP, https://arxiv.org/abs/2303.15343;
  DINOv3, https://arxiv.org/abs/2508.10104.
