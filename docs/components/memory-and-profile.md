# Memory, Temporal Reasoning & User Profile

**Loop Move:** `temporal_memory` in `tool_system/loop_moves/graph_organs.py`  
**Core Modules:** `organ/graph/memory_supersede.py`, `organ/graph/user_profile.py`, `organ/graph/proactive.py`

## 1. Temporal Memory (`memory_supersede.py`)
- **`TemporalMemoryStore`:** tracks time-stamped facts with superseding updates so newer facts override stale ones without losing audit history.
- **`resolve_relative_dates`:** anchors relative phrases ("yesterday", "last Friday", "two weeks ago") against conversation timestamps.
- **`query_ranked_facts` & `expand_query_aliases`:** retrieves ranked, alias-expanded facts for multi-turn QA (e.g. LoCoMo).

## 2. Per-User Online Learning (`user_profile.py`)
- Stores per-user aliases, style preferences, tool affinities, and constraints (`UserPref`) injected into `TurnGraph`.
- **`gated_online_adapt_move_head`:** adapts a tiny per-user linear head on CPU (`<30 KB` delta, zero backbone drift) gated by `proofs/RebarPersonalModelPromotion.lean`.

## 3. Proactive Engine (`proactive.py`)
- Surfaces relevant reminders, follow-ups, and workspace anomalies directly from live `TurnGraph` state.
