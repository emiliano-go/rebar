# Adaptive search-loop replay (Round 24, 18 acquisition failures)

Run: bench/web_rerun/adaptive_loop_replay.py on the 18 cached dev+guard
acquisition failures, all trace events, up to 3 rounds:
  r1 original subquestion
  r2 stripped keywords (deterministic)
  r3 stuck-keyword + context entity harvested from round-1 top page
Base gate cache read-only; new observations in bench/web_cache_adaptive.
Engine-agnostic: only injected search_fn/fetch_fn; no snippets, no LLM, no APIs.

## Run
- Wall 269s (all events forced through 3 rounds; too slow vs ~150s/20-row gate
  unless gate stops early). Rounds: 123; gate_close=True on 115, False on 8
  (gate is not discriminative: wrong ideas pass).
- Gold final candidate strict/loose: 0/18.
- Gold final passage auto: rows 15,17; manual false positives:
  row15 "Amazon Rainforest" came from a non-fetched SERP title in top_text,
  row17 "Sam" came from "Sam Mendes"/same substring. Verified true: 0/18.
- Correct intermediate in top-3 (manual):
  * merged top-3: row31 Brazil ("brazil ’ s livia voigt"; country best),
    row37 Tesla (company; already in baseline candidates, not loop-created).
  * reader top-3 only: row25 "cowboy carter by beyonce" (R2), but merged top-3
    dropped it for title interleaving [beyonce, 67th Grammy, kendrick].
  * if counting any chain node: row29 Paris (R2 final reader) but target is
    party leader person; not resolved.
  -> strict clear intermediate hits = 2/18 (reader-3=3/18; chain-node=4/18),
     below pre-registered >=4 strict; no guard gate run.

## Why it failed
- Context harvest from full cleaned page picked CSS/font/nav junk:
  "Source Sans Pro-fallback", "Proxima Nova", "DejaVu Sans Mono", "Greek Pi",
  "Best Picture", "Net Worth", "MassMutual", "Pawan Kalyan" etc. Appending it
  polluted R3 (row21/12 returned NSFW/spam ranks; row37 R3 drifted to fonts).
- Closeness gate (typed + coverage) passed wrong candidates: almost every
  merged top-3 passes type/coverage, so it stops on wrong chains if enabled.
- R2 keyword reformulation occasionally got a better reader span (row25
  Cowboy Carter) but the candidate merge/top3 selection buried it; not enough
  across rows.
- Search result titles are mostly article/listing titles, not answer entities;
  interleaving title candidates actively displaced correct reader span.

## Verdict
Not accepted. Do not integrate; no production changes, no BFCL gate.
Next if continued: harvest context from ranked paragraphs only + filter font/nav,
and use a relation-aware candidate rerank (type/head noun) instead of
title interleave; else drop adaptive loop and revisit ranking/selection.
