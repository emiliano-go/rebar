# Testing finding 20 on real agent/DSH traces

**Finding:** `research/findings/2026-12/super-decode/20-idle-time-prefix-speculation.md`
**Tested:** 2026-12-21, worktree `/data/agent-work/wt-test-superdecode-idleprefetch`
(branch `test/superdecode-idle-prefetch`), CPU-only, no model server, no GPU.
**Prototype:** not built. The speculation gate below did not clear (see Verdict).

## Verdict

- **The decisive unknown is answered: next-prefix reuse on multi-turn agent
  sessions is high.** Over 1,707 DSH sessions / 314,617 model calls, the next
  prompt shares **98.03%** of its bytes with the previous prompt (per call
  p50 99.86%). This is the opposite of finding 21's single-turn result (2.9%
  previous-query LCP): finding 20's `q=0.85` premise holds for append-only
  agent sessions, not for independent queries.
- **But speculation adds almost nothing over a plain prefix cache.** Predicting
  the next prefix as *previous prompt + the assistant message just generated +
  a canonical tool-result envelope* raises reuse from 98.03% to **98.08%**
  (+0.05 pp): it covers **34.0%** of the new bytes. Once tool results have
  arrived it covers **86.3%**, but that is the end of the idle window, not the
  idle window itself.
- **Cold resume exists (19-20% of calls) but is cheap.** With a content-
  addressed block LRU cache, residency is 95.8% at 16 MB and 99.4% at 64 MB+;
  the previous call's prefix is not fully resident on 20.4% / 19.0% of calls,
  yet the re-prefill is only 113 KB/call at 16 MB and 16.9 KB/call at 64 MB+
  (p99 49 KB) - a small tail miss, not a whole-prompt miss.
- **Idle-time speculation does not pay.** Restoring the predicted prefix in the
  idle gap saves 2.2 KB/call at 16 MB (1.9% of prefill, p99 8.2% lower) with
  **45% wasted prefill**, and <60 B/call at 64 MB+ (waste ~0). The queue-empty
  gate would allow work in 62.7% of idle time; the other 37.3% is busy.
- **Recommendation: drop the speculative part; keep plain prefix caching.**
  The 98% multi-turn reuse is the win, and an ordinary prefix cache already
  captures it. Do not spend KV memory or idle CPU on prediction.

## Trace corpus and reconstruction

Saved DSH sessions, `~/.dsh/sessions/<project>/<session>/session.v4.jsonl.zstd`
(1,999 files, 1.76 GB compressed). Replayed event by event:

- prompt = system messages + tool-schema JSON + conversation messages in event
  order (`assistant/message` already contains its tool-call parts, so
  `tool/call` events are not double-counted);
- `compaction/prune` drops `shadowedSeqs`, `compaction/summary` is appended;
- reasoning parts are excluded (provider adapters do not echo them back; if one
  did, reasoning is generated once and would only add predictable prefix, so
  every reuse number here is a lower bound);
- units are UTF-8 bytes. Rebar's decoder is byte-tokenised
  (`organ/decoder.py`: prompt = EOT + bytes(text) + TOOL_PREFIX), so byte LCP is
  exact token LCP for the Rebar decoder; for a BPE provider it is a close proxy.

The provider chat template is not recorded in the trace, so the reconstruction
is content-level. It is exact for the question that matters - whether request
i+1 extends request i - because the message sequence is append-only within an
epoch and both prediction and actual are rendered the same way.

## 1. Next-prefix hit rate (`hit_rate_all.json`)

Hit = LCP(prediction, actual next prompt) / len(actual next prompt), aggregated
over calls. 1,707 sessions had a usable transition; 292 of the 1,999 files are
single-call or empty sessions and contribute nothing.

| predictor (made in the idle gap after call i) | hit rate | per-call p50 | covers new bytes |
|---|---:|---:|---:|
| stale - predict no change (plain prefix cache) | 98.03% | 99.86% | 1.7% |
| + assistant message just generated | 98.08% | 99.96% | 32.7% |
| + canonical tool-result envelope | **98.08%** | 99.97% | **34.0%** |
| + actual tool results (after tools finish) | 98.15% | 100% | 86.3% |
| oracle (upper bound) | 100% | 100% | - |

Prompt size: p50 1.26 MB, p90 6.50 MB (mean 2.57 MB). Tool-schema header:
p50 93.8 KB. New bytes per call: p50 1,675, mean 50,501. Block hit rate at
16-byte blocks is within 0.01 pp of the byte hit rate.

Reading: the reuse is real and huge, and it is almost entirely the *existing*
prefix. The assistant message is ~1/3 of the new bytes; tool results are the
other 2/3 and are unknowable before they arrive. The envelope predictor adds
0.01 pp over the assistant-only predictor.

## 2. Cache residency and cold resume (`residency_block.json`)

Content-addressed block-chain LRU prefix cache over the global call timeline
(32 KB blocks, cross-session sharing of identical prefixes, exact LRU),
315,506 calls in 1,687 sessions. Cold resume = the previous call's prefix is
not fully resident at arrival; prefill = prompt bytes not resident.

| capacity | residency | cold resume | evictions/call | re-prefill/call | spec saved/call | spec waste |
|---:|---:|---:|---:|---:|---:|---:|
| 16 MB base | 95.8% | 20.4% | 3.12 | 113.0 KB | - | - |
| 16 MB gated spec | 95.9% | 20.3% | 3.16 | 110.9 KB | 2.2 KB | 45% |
| 64 MB base | 99.4% | 19.0% | 0.18 | 16.9 KB | - | - |
| 64 MB gated spec | 99.4% | 19.0% | 0.18 | 16.9 KB | 56 B | ~0 |
| 256 MB gated spec | 99.4% | 19.0% | 0.16 | 16.8 KB | 3 B | ~0 |
| 1024 MB gated spec | 99.4% | 19.0% | 0.08 | 16.8 KB | 3 B | ~0 |

"Gated spec" = predicted prefix inserted at the end of the idle window only
when the queue was empty for >=50% of the gap. Prefill p99 proxy: 1.16 MB at
16 MB base -> 1.06 MB gated (8.2% lower); 49.5 KB -> 49.5 KB at 64 MB+.

A non-append-only transition (compaction or tool-schema change) happens on
**2.14%** of calls in the raw trace; the rest of the cold resume comes from
capacity eviction of the session-specific tail.

## 3. Queue-empty gate

Over all idle windows ([call completion, next call start], 61.2 M s total):
**62.7% queue-empty**, 37.3% with at least one other request in flight
(subagent fan-out and overlapping sessions). So a gate would be necessary if
speculation were kept - the finding's prediction 4 is directionally supported -
but it also means the long idle gaps where speculation is free are exactly the
gaps where nothing is competing for the cache. The predicted-prefix benefit
and the eviction risk are anti-correlated in these traces.

## Commands and exits

Run from `/data/agent-work/wt-test-superdecode-idleprefetch`:

```
1. TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
   research/testing/super-decode/idle-prefix-speculation/measure_hit_rate.py \
   --jobs 16 --out research/testing/super-decode/idle-prefix-speculation/hit_rate_all.json
   exit 0

2. TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
   research/testing/super-decode/idle-prefix-speculation/residency_sim.py \
   --jobs 16 --block-bytes 32768 --caps-mb 16,64,256,1024 --policies base,gated \
   --out research/testing/super-decode/idle-prefix-speculation/residency_block.json
   exit 0
```

An earlier sensitivity run with an entry-level LRU (no cross-session sharing,
`residency.json`) is kept for comparison; it is pessimistic on sharing and
reports residency ~0% at 16-64 MB, which the shared block-chain model refutes.

## Residual / not tested

- **No real decoder TTFT, throughput or parity measurement.** The parent's gate
  ("do not build spec prefill unless multi-turn/cold-resume evidence clears the
  bar") was not cleared: idle speculation saves <=2% of prefill with 45% waste,
  so no Rebar decoder run was spent. The TTFT numbers above are prefill-byte
  proxies, not latencies.
- **No gate-necessity throughput test on the decoder**; the gate claim rests on
  the measured 37.3% busy idle time.
- Trace corpus is one user's DSH sessions (single machine, subagent
  concurrency), not a multi-tenant fleet. `usage.inputTokens` in the traces is
  cache-adjusted and could not be used to calibrate absolute token counts.
- Block granularity for residency is 32 KB; cold-resume *events* at that
  granularity overstate small tail misses, which is why the re-prefill bytes
  are reported next to the fraction.
