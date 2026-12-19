# The decoder

The decoder is the byte model used as a repair loop, never as an authority. The rules answer everything they can; the network sees only refusals, and even then it may only propose a canonical rephrasing of what the user already said. Every stage below runs in `core_py/fallback.py` (`_intent_fallback`) unless noted; the decision events ride back as `fallback_trace`, so the path is inspectable from the response itself.

## Gate order (the funnel)

1. **Eligibility.** Only abstentions with reasons `no_tool`, `no_action`, `no_subject`, `no_value`, `action_not_allowed`, `ambiguous`, or `unsupported_field` enter (and, after a long wrapper is stripped, `no_record` and `nonexistent`). (`ambiguous` here means a noun that resolved ambiguously or not at all; a true ambiguity proposes the input verbatim and is skipped downstream.)
2. **Learned repair first.** If these exact words were repaired and accepted before, the stored repair is replayed against the store as it stands now. If it no longer answers, it is forgotten and the decoder is asked. Skipped entirely when the user has corrected routing for these words: an owner's instruction outranks a learned lesson.
3. **Availability.**    `REBAR_DECODER` must be `1` and a checkpoint must load (`intent_decoder.available()`). Otherwise the turn may end in a **guess prompt**: for `no_subject`/`ambiguous`, if the words are one slip from exactly one known name, the answer becomes a question ("did you mean...") instead of a refusal.
4. **Templates and family gate.** Constrained decoding uses battery templates plus registry-derived canonical templates, cached on the controller under a fingerprint of (tool name, version, phrasing hash, fields hash) so a registry change rebuilds them. `organ/contract.py` narrows the shortlist to the deterministic tool/action family before decoding; a secret request or unknown family abstains without calling the decoder. With `REBAR_DECODER_V2=1`, decoding instead runs over an explicit prompt (`decode_prompt`): candidate specs the router shortlisted plus relevant facts, rendered by `organ/render.py`.
5. **Confidence floor.** The proposal's mean token probability is compared against `REBAR_DECODER_MIN_CONFIDENCE` (default 0.98; a malformed value falls back to the default floor rather than disabling it). Below floor, or no proposal, or a proposal identical to the input: the funnel counts it (`low_conf` / `no_proposal`), capture records `no_proposal`, and the guess prompt may still fire.
6. **Hook rewrite.** With hooks installed, `on_repair` may rewrite the proposal. A rewritten proposal is judged as written by the copy gate and is explicitly not hybrid-rescued (see below).
7. **Hybrid slot repair** (default on, `REBAR_HYBRID=0` disables; skipped for hook-rewritten proposals): a slot value the model generated but the person never wrote is re-picked as a verbatim span of the person's words, scored by the template literal that follows the slot and by proximity to the model's value (`organ/hybrid.py`). Failure here passes the proposal through untouched for the copy gate to judge.
8. **Semantic contract and copy gate** (`organ/contract.py` then `_copy_ok`): the final proposal must align uniquely to an allowed-family template, preserve numeric/time/date tokens and contain only grounded slot values (typo tolerance is shared with hybrid repair through `organ/grounding.py`); failures count `contract_rejected` and return the original refusal. The copy gate then checks numeric tokens exactly and alpha tokens within edit distance 1 (length under 6) or 2 (length 6+), both directions (substitute allowed, drop not allowed); adjacent transpositions count as one edit in both directions (`_swap_within`), and the drop direction exempts stop words, grammar tokens, and learned phrasing words (`_COPY_STOP`, `_phrasing_keep()`). Rejection counts `gate_rejected`, captures `copy_rejected`.
9. **Near-name disagreement.** Before replay, if the words are one slip from exactly one known name but the repair lands on a different name, the turn asks first (captured as `name_disagreement`) rather than writing the plausible wrong record.
10. **Claimed-tool check.** If the user's words claim one tool and the proposal claims another, the repair is refused before execution (captured as `cross_tool` with a `refused_pre_execution` replay record): executing first would already have written the wrong record while reporting the original abstention. The check runs again after a successful replay as well; a mismatch there restores the saved pending state and captures `cross_tool` with the replayed result's status and tool instead of reporting success.
11. **Replay.** The proposal re-runs `_handle` end to end (validation, confirm gates, journaling) with hybrid-repicked values trusted as named, so the novel-noun rule does not re-refuse a verbatim span as a near-miss typo. What counts is a non-abstain replay result, with one exception: a policy denial (`access_denied`) from replay is returned as the turn result (captured `rejected`) rather than restoring the original refusal, because the denial itself is the honest answer.

Funnel counters (`attempted`, `proposed`, `low_conf`, `no_proposal`, `hybrid_repaired`, `family_rejected`, `contract_rejected`, `gate_rejected`, `adopted`) live on the controller so benches can print where proposals die instead of inferring tier equality from equal scores.

## Constrained decoding

Decoding runs under a finite-state grammar (`organ/grammar.py`):

- `Grammar`: battery templates (personal tools), byte-level FSM with strict UTF-8 continuation classes; broken sequences are unrepresentable, not merely unlikely.
- `BenchGrammar`: cross-tool canonicals (`verb name handle` prefix, then any subset of fields in any order, plus an always-accepted `none`) built from tool descriptors.
- `UnionGrammar`: either shape may proceed at each byte (library type only: the serving `_fsm` never builds it).
- `SegmentedFsm` (`REBAR_GRAMMAR_SEGMENTED=1`): free derivation with constrained canonical segments, for shapes where strict constraint masks legitimate bytes (the class that once masked a capital `F` in `Friday`).

In `_slot_fill` on the extraction path, a separate **copy-only span tagger** may fill fields the deterministic parsers missed. It runs only for call-style specs (tools declaring `verbs`, which personal tools never do), only with `REBAR_SLOT=1` and an existing checkpoint (`REBAR_SLOT_CKPT`): a wrong path makes it silently inert, a measured trap documented in its suite. Filling is anchor-proximity first (a span binds to the nearest missing field whose anchor word precedes it within 40 bytes), order-based only as fallback; string spans never cross commas (the pair separator).

## Prefix snapshots and forced-run batching

Two Rust-serving mechanisms avoid repeating work, both off by default:

- **Prefix-snapshot cache** (`rb_prefix_cache_*` in `decoder-rs`, bound as `decoder_rs.PrefixCache`). A prefix's whole decoder state is encoded deterministically, split into fixed-size pages, and each page is stored under its SHA-256. Entries are keyed by `(org, owner, scope)` plus the token prefix, and pages are namespaced by tenant, so identical snapshots of two tenants are two copies - dedup never crosses a tenant. Pages carry a refcount, so evicting a leaf entry keeps pages a shared ancestor still names. With a directory the pages and a compact manifest persist on disk (`<root>/<model fingerprint>/<tenant>/pages|manifests`), with header and page checksums; a corrupt or foreign-fingerprint file is a counted miss, never a restore. A hit is validated against the prefix length, the recorded position and a geometry tag before it is applied, and the handle must end at the recorded position afterwards. Serving turns it on with `REBAR_PREFIX_CACHE_DIR` (plus `REBAR_PREFIX_CACHE_BYTES` and `REBAR_PREFIX_CACHE_DISK_BYTES` caps); the tenant comes from the `tenant` argument of `decode_prompts` or `REBAR_ORG`/`REBAR_USER`/`REBAR_SCOPE`.
- **Per-session injection** (`rb_inject_*`, [design and limits](injection.md)). Context-generated deltas (bias, FiLM, low-rank, steering) on block modules, per handle, behind `FEATURE_INJECTION`; zero is the exact baseline, and the prefix/snapshot tags include the injector identity so KV never crosses injectors.

- **Forced-run batching** (`rb_sample_masked_ex` flag `RB_MASKED_BATCH_FORCED`, `sample_masked(..., batch_forced=True)`). When the grammar state allows exactly one byte and no termination, the maximal run is collected (split at band/tile edges) and stepped in one forward pass. It is honoured only for greedy sampling, where a forced byte consumes no randomness. The contract is the emitted sequence, not the logits: a batched forward reassociates its sums, so `tool_system/prefix_cache_test.py` gates the sequence over a template grammar.

## Backends and selection rules

`organ/decoder.py:backend()` picks the arithmetic, and the serving process (`REBAR_DECODER=1`) has one answer: **Rust**, for decode, prefill and cold start.

- `REBAR_DECODER_BACKEND=rust` pins Rust. `=torch` is refused in serving with a warning (torch is the offline reference, not a serving path); `REBAR_TORCH_PARITY=1` is the explicit opt-in for an offline parity run.
- Offline (no `REBAR_DECODER=1`), the old selection is unchanged so the parity suites can still ask for the reference: Rust is chosen **only when a weights dump exists that belongs to exactly this checkpoint** (sidecar identity is file size plus mtime, the same pair the decode cache keys on; one stat instead of hashing 12 MB; the sidecar must also carry no truthy `index` value, the weights file must exist, and the dump's recorded geometry must agree with the sidecar's). A latched Rust load failure for this checkpoint identity (`_RS is False` and `_RS_ID` matches) keeps auto selection on torch; a promotion or rollback re-resolves it. Checkpoint-identity re-keying happens on the `_rust()` load path, not inside `backend()`.
- Offline auto mode still selects torch for positive sampling temperature (Best-of-N shadows are torch-only). Trace hand-off arms are no longer diverted: the hand-off is a rule over picked bytes (`_trace_handoff`), not arithmetic the port lacks, so both loops apply it and a trace arm is served by Rust like any other. The optional features an arm needs (pointer head, think mode, copy gate while `REBAR_COPYGATE` allows it, persistent index, engram, summarised carry, cross fusion when decoder-rs is built with the `cross-fusion` cargo feature) are requested as `rb_features` capability bits: a library that does not report a bit cannot serve that feature. CrossFusion itself is configured through `rb_cross_fusion_set` rather than the environment, and stays inert until `FEATURE_CROSS_FUSION` (16384) is in the active mask; the Rust parity test reads its tensors from `REBAR_CROSS_FUSION_DUMP` and `REBAR_CROSS_FUSION_EXPECT`. General per-session injection follows the same split: `FEATURE_INJECTION` (32768) is a capability, not a default, and is switched on with `rb_set_features` from the mask `rb_active_features` reports (see [Per-session injection](injection.md)).

On host A on 18/12/2026 the serving checkpoint selected the Rust stepper: `intent_decoder.backend()` printed `backend rust`. The Rust stepper (`decoder-rs` via `organ/decoder_rs.py`) is keyed by checkpoint identity on the load path, so a promotion or rollback re-resolves the stepper for the new checkpoint (subject to the latched-failure caveat above). Long prompts are not moved to torch: the Rust path refuses past its documented ceiling with a warning, and document context beyond the decoder's attention window is the organ's retrieval job, not the decoder's. Logits parity against torch is gated on a fixed battery and is an offline check.

Speculative verification (`step_all` plus snapshot/rollback in `decoder-rs`) is implemented and measured parity-identical, but not enabled in serving: prompt-lookup acceptance was too low on the repair shapes that occur.

Window honesty: two numbers, never one. The **attention window** is the reach a checkpoint was trained for: 2048 on the 2k arm (`reason_arm8w2048`), which is the default. `REBAR_WINDOW_PROFILE=2k` (or `window 2k` in the settings surface) names it explicitly, and the profile also selects the arm - a window is a property of the weights, so the two choices cannot be made separately. If the 2k checkpoint or Rust dump is missing, the profile reports the error and serving refuses; it never quietly serves the 128 shipped arm instead. 128 remains an explicit override on an arm trained at 128. A window no arm was trained at is refused unless `REBAR_ALLOW_EXTRAPOLATED_WINDOW=1`, and then every record labels it extrapolated, never trained. The **document context window** (`REBAR_DOC_CONTEXT_WINDOW=16k|32k`, default 32k) is how much document the reader may be handed: it is a retrieval budget, it does not move the attention mask, and no report calls it a reach. `core_py/window_profiles.py` owns both records; `organ/decoder.py:stats()` and the cost payload report the selected profile beside the window the loaded decoder actually reports.

## The pointer head and the copy bias

Two copy mechanisms exist in the model, both off unless a checkpoint was trained with them:

- **Pointer head** (`pointer_head=1`): the decoder state scores source positions by content (`ptr_q`, `ptr_k`); the distribution over the byte following each attended position mixes with the vocabulary distribution at a learned per-position gate (`ptr_gate`). The gate starts zeroed (a neutral 0.5 mix); an earlier biased start saturated shut or open within about 100 steps because raw hidden states are common-mode dominant. Matching is semantic, so gradient from a copied byte flows into the scores that selected it.
- **Hardwired copy bias** (`copy_ngram>0`): an exact-match induction bias over repeated n-grams (`copy_candidates`), with one learned scalar strength (initialized at 30.0) so training can turn it down where a repeated n-gram is a false friend.

The pointer head is built before load when `arm_kw` declares it (with its trained carry/win_kv geometry restored), so pointer weights load by name; the copy-bias width and summary geometry are trainer-side configuration the serving loader does not restore from `arm_kw`. Warm restarts keep graft weights instead of re-initializing them.

## Arms

Checkpoints are not tracked in the repository; the published arm is documented in [The model](model.md). The serving arm is resolved by `tool_system/distill.py` and `organ/decoder.py:_ckpt()` with one order: environment (`REBAR_INTENT_CKPT`), then the promotion pointer, then the shipped `models/rebar-intent-v3d.pt`, then the legacy `/data/ornith-byte/rebar8_intent.pt`; it is promoted only through its gate (see [Training](training.md)). An arm without a current battery row is not quoted anywhere.
## Reference: the funnel as a flowchart

```text
doorman abstain (eligible reason?)
  no  -> return refusal
  yes -> learned repair for these exact words?
           yes -> replay against current store; answers? return : forget, continue
           no  -> decoder available? (REBAR_DECODER=1 and checkpoint loads)
                    no  -> guess prompt if one-slip name exists, else refusal
                    yes -> constrained decode (grammar FSM, registry templates)
                         -> confidence >= floor (default 0.98)?
                              no  -> low_conf/no_proposal -> guess prompt or refusal
                              yes -> on_repair hook may rewrite (then gate as written)
                                   -> hybrid re-pick invented values verbatim (default on)
                                   -> copy gate (numbers exact, words within edit distance)
                                        fail -> gate_rejected -> guess prompt or refusal
                                   -> near-name disagreement? -> ask first
                                   -> claimed-tool mismatch?   -> refuse pre-execution
                                   -> replay through _handle (full pipeline)
                                        answers? -> return replay result
                                                  : keep original refusal
```

## Reference: gate table

| Stage | Question it answers | On failure | Funnel counter | Capture verdict |
|---|---|---|---|---|
| Learned repair | Have these words earned a repair before, and does it still answer? | Forget it, ask the decoder | (none) | (none) |
| Availability | Is there a decoder at all? | Guess prompt, or refusal | (none) | (none) |
| Confidence floor | Did the model score its own proposal at least 0.98 (mean token probability)? | `no_proposal` path | `low_conf` | `no_proposal` |
| Hybrid re-pick | Can each invented value be replaced by a verbatim span? | Pass proposal through untouched | `hybrid_repaired` per fix | (none) |
| Copy gate | Does the proposal only echo the user's words? | Refusal stands | `gate_rejected` | `copy_rejected` |
| Near-name check | Is the repair choosing between two plausible names? | Ask first | (none) | `name_disagreement` |
| Claimed-tool check | Do the words and the proposal claim the same tool? | Refuse pre-execution | (none) | `cross_tool` |
| Replay | Does the full pipeline accept and answer it? | Original refusal stands | `adopted` counted at copy-gate acceptance, before near-name, claimed-tool, and replay outcomes | `accepted` / `rejected` |

## Reference: the floor and backend selection as code

```python
# core_py/fallback.py, after decode (trimmed)
_conf = getattr(intent_decoder, "last_confidence", lambda: None)()
_raw_floor = os.environ.get("REBAR_DECODER_MIN_CONFIDENCE")
try:
    _floor = float(_raw_floor) if _raw_floor and _raw_floor.strip() else 0.98
except (TypeError, ValueError):
    _floor = 0.98
_low = _conf is not None and _conf < _floor
if not prop or prop.strip().lower() == text.strip().lower() or _low:
    self._funnel("low_conf" if _low else "no_proposal")
    self._capture_event(text, r.get("reason"), "no_proposal")
    ...  # guess prompt or original refusal
```

```python
# organ/decoder.py (trimmed)
def backend():
    want = os.environ.get("REBAR_DECODER_BACKEND", "").strip().lower()
    if want == "torch":
        if _torch_allowed():          # offline, or REBAR_TORCH_PARITY=1
            return "torch"
        _warn_once(...)               # serving refuses the pin
        return "rust"
    if want == "rust":
        return "rust"
    if _serving() and not _torch_parity():
        return "rust"                 # serving: Rust, never a silent fallback
    if _sample_temp() > 0:
        return "torch"   # sampling is torch-only (Best-of-N shadows)
    if _RS is False and _RS_ID == _load_key():
        return "torch"
    need = _rust_required_bits()
    if need:
        caps = _rust_caps()
        if not caps or (need & ~caps):
            return "torch"
    try:
        from . import decoder_rs
    except Exception:
        return "torch"
    try:
        ok = (decoder_rs.fresh(_ckpt(), allow_index=True)
              if need & _RS_INDEX else decoder_rs.fresh(_ckpt()))
        return "rust" if ok else "torch"
    except Exception:
        return "torch"
```

## Prefill, decode and the cold first byte

Three costs, measured separately by `tool_system/throughput_test.py`:

- **cold first byte**: process start to the first generated byte - the load, the first prefill and one decode pass. Reported with the load time, because that is what a first request pays.
- **prefill**: the prompt through one batched call (`rb_prefill`, or `rb_prefill_pick` when a grammar mask applies). Rust splits it at band and tile edges internally - the same sequence of forwards the stepper loop made - so logits and carry are identical; `decoder-rs` gates that with `prefill_matches_banded_step_exactly` and `prefill_pick_matches_banded_pick`.
- **decode**: one pass per generated byte over the carried window.

The harness warms the process before timing: the first call after a load pays page faults and the worker pool's first dispatch, and charging that to the prefill made a batched pass look no faster than decode. `decoder-rs/src/bin/bench.rs` had a second version of the same mistake - it stepped the prompt one byte at a time and labelled the result "prefill". On host A on 18/12/2026 the bench binary measured 0.516 ms/byte prefill against 0.456 ms/byte decode before the fix, and 0.120 against 0.560 after it (4.65x); `throughput_test.py` measures 5,527.6 prefill and 2,201.8 decode tokens/s at the short window, 7,324.0 and 1,850.4 at the full window, 48.0 ms to the cold first byte and 36 MB resident high-water.

## Worked example: "add mlik to my shopping list"

1. The doorman abstains: `mlik` resolves to no known item (`no_subject`), an eligible reason.
2. No learned repair exists for these exact words, so the decoder is asked. Availability passes (checkpoint loaded).
3. Constrained decode over shopping-list templates proposes `add milk to my shopping list` with confidence above 0.98.
4. Hybrid repair: `milk` is not verbatim in the input, but it is an adjacent transposition of the typed `mlik`, which the hybrid gate accepts as grounded (`_gate_passes` treats the transposition as within reach), so the proposal is left as-is rather than re-picked to `mlik`.
5. Copy gate: `milk` vs `mlik` passes via the transposition tolerance (and edit distance 1 on a 4-letter word); all other words echo.
6. Replay: `_handle` creates the pending record action exactly as if the user had typed the canonical form. If that replay abstains for any reason, the original `no_subject` refusal stands and nothing was written.

Counterpoint: "add to my shopping list" (no item typed) can propose `add milk to my shopping list`, but `milk` appears nowhere in the input: hybrid finds no span to ground it in, the copy gate rejects it as invented, and the turn ends in the guess prompt or the original refusal. (Proposing the user's own word back, even a wrong-shaped one like `zebra` when `zebra` was typed, passes the copy gate trivially; the gate screens invention, not sense.) The model can be wrong about spelling; it cannot be wrong about vocabulary it was never given.

## Environment switches for this page

| Variable | Default | Effect |
|---|---|---|
| `REBAR_DECODER` | off | Only the exact value `1` enables the repair path; anything else leaves abstentions as refusals (with the guess prompt still available). |
| `REBAR_DECODER_BACKEND` | auto | `rust` pins the port; `torch` is the offline reference and is refused in a serving process. Offline auto uses dump freshness plus checkpoint-feature rules above. |
| `REBAR_TORCH_PARITY` | off | `1` lets torch serve in a process with `REBAR_DECODER=1`, for an offline parity run only. |
| `REBAR_DECODER_MIN_CONFIDENCE` | `0.98` | Proposal floor on mean token probability; malformed values fall back to the default floor (`0.98`) rather than disabling it. |
| `REBAR_DECODER_V2` | off | `1` decodes over an explicit prompt (`decode_prompt`) with router-shortlisted candidate specs and facts. |
| `REBAR_DECODER_RS_LIB` | build output | Path to `librebar_decoder.so`. |
| `REBAR_RS_F16` | off | Only `1` (or `true`) makes the Rust port keep the weight matrices in half precision and drop the f32 copies; arithmetic stays f32, eight halves widened per `cvtph2ps`. Measured 17/12/2026 on host A by `throughput_test.py`: <!--m:decoder.rust.f16_decode_short_tok_s-->4,000.0<!--/m--> tok/s short and <!--m:decoder.rust.f16_decode_full_tok_s-->3,809.5<!--/m--> tok/s full, resident high-water <!--m:decoder.rust.f16_rss_mb-->34<!--/m--> MB, against <!--m:decode.rust.short_tok_s-->2,201.8<!--/m--> / <!--m:decode.rust.full_tok_s-->1,850.4<!--/m--> tok/s and <!--m:memory.rust_decoder_high_water_mb-->36<!--/m--> MB at f32; that run ended `THROUGHPUT-OK`. Earlier live-set and logits-drift figures are recorded, not re-measured here. Nothing below f16 is decision-safe: q8 per-row drifts ~10x the smallest margin and flips answers. |
| `REBAR_COPYGATE` | `1` | `0` disables the v7 copy-gate weights path (and with it the forced-torch rule for copy-gate checkpoints). |
| `REBAR_HYBRID` | `1` (unset defaults to `1`) | Only the exact value `1` enables hybrid slot re-picking; any other value disables it and proposals face the copy gate exactly as decoded. |
| `REBAR_SLOT` / `REBAR_SLOT_CKPT` | off | Enables the copy-only span tagger in extraction, for call-style specs only; a missing checkpoint path makes it silently inert. |
| `REBAR_GRAMMAR_TEMPLATES` | unset | Template file consulted only when the caller passes no templates (direct and bench decodes); serving always passes registry-derived templates, so the file does not affect the live path. |
## Think modes: recurrent depth at decode time

The v6 blocks can reapply themselves at inference (`model/v6.py:_tile_blocks`), and the trainer can train for a chosen regime. Four modes exist (`--think-mode`): `off` is bit-identical to every checkpoint trained without it; `naive` is plain reapplication of the blocks; `damped` and `damped_layer` are sub-stepped refinements (damped Euler integration over the block application, the layer-window variant refining only layers `think_lo` to `think_hi`, defaulting to the quarter-to-half depth window). Training-side knobs: `--think-steps K` sub-steps at serving, `--think-random` samples K per step weighted toward small values (Huginn-style, so one checkpoint serves every K it trained at, with K=1 the identity path), and `--think-anchor` beta blending the input `beta*g(x0) + (1-beta)*x_K` (0 is pure damped Euler, 1 is the plain pass). Serving consequence: the Rust stepper implements all four modes (`rb_set_think`), so an active think mode is served by Rust when the library reports the think feature; a library without that bit is refused with a named reason in serving instead of falling back to torch.

## Sampling and Best-of-N

Greedy argmax over the FSM is the serving default. `sample_decode(text, k, temp)` draws k candidates at a temperature for shadow evaluation (set `REBAR_DECODE_TEMP`); any positive temperature also forces the torch backend, since sampling is torch-only. This is a measurement surface (comparing candidates offline), not a serving mode: nothing sampled reaches a tool without the same copy gate and replay, and the shipped path stays argmax so the same input gives the same command (determinism is a tested property, not a hope).

## Trace hand-off arms

A checkpoint family exists where the model runs free over a prefix and constrained decoding takes over for the tail (the trace hand-off). The grammar stays off until the `` >> `` marker and is stepped only after it; that ordering lives in `_trace_handoff` and is applied by both decode loops, torch and Rust, because the masking is decided in Python and handed to the stepper. A trace arm is therefore served by Rust, byte-identical to torch on a battery of intent and reason rows and gated by `window_profile_test.py` at the wider profile. Trace format is recorded on the arm (`arm_kw["trace_format"]`, or forced by `REBAR_TRACE=1`), separate from v7 detection by `copy_gate.*` state-dict keys (`_ckpt_is_v7` with a `(path, mtime_ns, size)` cache): backend choice is a function of checkpoint contents, never of filenames or operator memory.
## Entry points (`organ/decoder.py`)

| Function | Signature | Used for |
|---|---|---|
| `decode` | `decode(text, max_new=200, constrain=None, templates=None)` | The serving repair: messy text in, canonical proposal (or empty) out, grammar-constrained when templates are given. |
| `decode_prompt` | `decode_prompt(prompt_ids, max_new=200, constrain=None, templates=None)` | Schema-conditioned v2 path over an explicit prompt (candidates plus facts rendered by `organ/render.py`). |
| `sample_decode` | `sample_decode(text, k=5, temp=0.7, max_new=320)` | Best-of-N shadow candidates: stepper-only torch sampling with the `temp` argument floored at 0.05 (the env temperature governs decode-path sampling instead). Measurement surface, not serving. |
| `decode_many` | `decode_many(texts, max_new=200, constrain=None, batch=32, device=None)` | Batched repair for benches and sweeps. |
| `last_confidence` | `last_confidence()` | Mean token probability of the most recent decode; drives the floor check in the fallback. |
| `last_trace` | `last_trace()` | Per-byte pick trace of the most recent decode, attached to the turn result as `trace` when narration is on. |

Backend selection runs once per checkpoint identity and is cached (`_RS`/`_RS_ID`): promoting or rolling back a checkpoint in a long-lived process re-resolves the backend for the new identity instead of reusing the old stepper. `_ckpt_is_v7` caches its state-dict scan under `(path, mtime_ns, size)`, so the copy-gate detection costs one stat per checkpoint, not one load per turn.

## Failure catalogue

| Symptom | Stage that stopped it | Where to look |
|---|---|---|
| Refusal unchanged, no trace steps past `doorman` | Decoder disabled (`REBAR_DECODER` unset) or no checkpoint loaded | `fallback_trace` ends with `intent decoder: disabled` or `no checkpoint loaded`; enable tier 1. |
| `proposal scored 0.91, below the confidence floor` | Confidence floor (default 0.98) | Lower `REBAR_DECODER_MIN_CONFIDENCE` only with a battery reason; the floor exists because low-confidence proposals are usually fluent wrong shapes. |
| `the proposal invents, drops or mangles your words` | Copy gate | The proposal is in the trace; compare it token by token with the input. Hybrid re-picking runs before this gate, so a rejection here means no verbatim span covered the invented value. |
| `asked first - the words are one slip from a name on your list...` | Near-name disagreement | Answer the question (confirm the name); the repair is held, not applied. |
| `the words point at X, and this repair would use the Y tool` | Claimed-tool check, pre-execution | Nothing was written. Rephrase toward the claimed tool, or correct routing explicitly. |
| Repair proposed but replay abstains | Replay through `_handle` | The replay abstention reason is the operative one; the trace shows the proposal that was replayed. |
| Learned repair silently forgotten | Stored repair no longer answers against the current store | Expected behaviour: lessons are replayed, not trusted. |
## Grammar internals (`organ/grammar.py`)

Templates are pre-segmented into literals and slots (`_segments`: `'add {a} to my shopping list'` becomes `[("lit", "add "), ("slot", "a"), ("lit", " to my shopping list")]`). A `Grammar` instance carries an NFA state set of `(template_id, segment_index, lit_position, slot_has_core)` tuples, one starting position per template. The two queries the decoder needs per step:

- `allowed()` returns `(byte_set, termination_allowed)`: literal positions contribute exactly their next byte; slot positions contribute the slot's byte class plus UTF-8 lead bytes (`_LEAD`: 0xC2..0xF4 filtered by `_utf8_len`, which maps lead ranges to continuation counts), and while mid-multibyte (`pos < 0`) only continuation bytes (0x80..0xBF) are allowed.
- A slot needs at least one non-space core byte (`slot_has_core`) before it may hand over to the following literal or terminate the template; a trailing value slot reaching its end sets termination. This is what stops empty values and leading-space values from satisfying a template.

Byte classes are deliberately generous for values: **all** value slots share `_SLOT_CLASS = _PROPER`, because the constraint's job is grammar tokens (verbs, suffixes, tool names), never values. The recorded reason is a bug: a narrow class once masked a capital `F` in `Friday` and broke repairs the free decode made correctly. Values are grounded by the copy gate afterwards, so the FSM does not need to guess what a name can contain.

Validation helpers exist for callers that need to check text without decoding: `feed(text)` advances the state, `walk(text)` returns the per-position `(allowed, termination)` trace for a whole string, and `accepts()` reports whether any position finished its template. `UnionGrammar` runs battery and bench grammars side by side (allowed set is the union; step advances both), and `SegmentedFsm` wraps an inner grammar to derive freely between constrained canonical segments.

## Prompt rendering for the v2 path (`organ/render.py`)

`build_prompt(query, specs=(), facts=None)` assembles byte ids in a fixed order:

```text
[EOT] (facts line + newline)? (rendered candidate specs + newline)? query TOOL_PREFIX
```

The facts line is a system-facts string (for example a date/locale line) or absent; the specs block renders only the candidate subset the deployment routed to, and an empty candidate set renders no tools block at all, which is exactly the v1 prompt shape. That is the compatibility property: v1 checkpoints see a prompt indistinguishable from their training format when no candidates are supplied.

## Batch and long-prompt paths

- `decode_many(texts, batch=32)` repairs many texts per forward pass for benches and sweeps; it is the path the battery and ablation runners measure, so batching never changes what a single decode returns.
- Long prompts stay on the torch prefill path even when the Rust backend is selected for repair shapes: the Rust stepper is measured for short repair decodes, and prefill over long prompts is where the two implementations' costs diverge most. Nothing about the gates changes with prompt length; only the arithmetic serving the forward pass does.
- `sample_decode` candidates are shadow evaluations. A sampled candidate still has to survive hybrid repair, the copy gate, and replay before it can write anything, and the serving default remains greedy argmax (determinism is gated by suites that decode the same text twice).

## What the trace contains

`last_trace()` returns the per-byte pick record of the most recent decode: which backend picked, which bytes the FSM allowed, and where the confidence mass went. The fallback attaches it to the turn result as `trace` (this is the per-byte decision trace also exposed through the API/MCP structured content when narration is enabled), and `fallback_trace` carries the gate-level narrative: doorman verdict, learned-repair verdict, decoder verdict with proposal and confidence, hybrid fixes, copy-gate verdict, replay outcome. A turn whose trace stops at a stage is a turn that stopped at that stage; there is no stage that runs unrecorded. Set `REBAR_NARRATE=1` to attach this trace to the turn result; the decode path returns a stub with an explicit reason for the Rust backend, pointer-less checkpoints, load failures, and the prompt path.
## Grammar internals, precisely (`organ/grammar.py`)

`Grammar` segments every template into literals and slots (`_segments`: `"add {a} to my shopping list"` becomes `[("lit", "add "), ("slot", "a"), ("lit", " to my shopping list")]`). One instance per decode carries an NFA state set of `(template_id, segment_index, lit_position, slot_has_core)` tuples, seeded with position 0 of every template. The decoder asks two questions per step:

- `allowed()` returns `(byte_set, termination_allowed)`. From a literal segment only the exact next byte is allowed. From a slot segment the whole slot byte class is allowed, plus UTF-8 lead bytes; while the state is mid-multibyte (`pos < 0`), only continuation bytes (0x80..0xBF) are allowed, so a multi-byte character can neither start inside a literal nor break mid-slot. Once a slot has a core byte (a non-space byte), the following literal's first byte (or termination, for a trailing slot) also becomes allowed, which is how variable-length values end.
- `accepts()` is true when any state finished its template. Termination bytes (newline, EOT) are only offered to the pick logic when `allowed()` reports termination, so a constrained decode cannot emit a truncated proposal.

Byte classes are where the last grammar bug lived, and the code says so: all value slots share one generous class (`_SLOT_CLASS = _PROPER`) because the constraint's job is grammar tokens (verbs, suffixes, tool names, fields), never values. A narrow class once masked a capital `F` in `Friday` and broke repairs the free decode made correctly; values are grounded afterwards by the copy gate, so the FSM deliberately does not guess what a name may contain. UTF-8 framing is by lead-byte ranges (`_utf8_len`: 0xC2..0xDF one continuation, 0xE0..0xEF two, 0xF0..0xF4 three), which also makes overlong and out-of-range sequences unrepresentable rather than merely improbable.

`SegmentedFsm` wraps any inner grammar for trace-format targets: until the marker `" >> "` completes, every byte (0..255 plus EOT/BOS) is allowed, like a think block; after it, the inner grammar constrains the canonical tail. The marker matcher is a small KMP-style fallback (a mismatch resets to 1 when the byte equals the marker's first byte, else 0). Plain-target models never emit the marker, so deployments opt in with `REBAR_GRAMMAR_SEGMENTED=1`; the default FSM path is unchanged without it.

## Pick semantics, as code

```python
# organ/decoder.py:_pick_raw (trimmed)
def _pick_raw(torch, lg, fsm):
    """Argmax over the grammar-allowed bytes; termination (EOT/newline) is
    only offered where the FSM sits at a template end..."""
    if fsm is None:
        masked = lg
    else:
        allow, term = fsm.allowed()
        if not allow and not term:
            return EOT
        vec = torch.full((lg.shape[-1],), -1e9)
        ids = [c for c in allow if c < lg.shape[-1]]
        if ids:
            vec[ids] = 0.0
        if term:
            vec[10] = 0.0
            vec[EOT] = 0.0
        masked = lg + vec
    temp = _sample_temp()
    if temp > 0:
        probs = torch.softmax(masked.float() / temp, dim=-1)
        return int(torch.multinomial(probs, 1).item())
    return int(masked.argmax())
```

Three consequences worth internalizing:

1. Masking is additive (`-1e9` everywhere disallowed), so constrained argmax can never pick a byte the grammar forbids; when the allowed set is empty and termination is not offered, the pick is EOT outright (a clean stop, counted downstream as no proposal rather than garbage).
2. Newline (byte 10) and EOT join the allowed set **only** at template ends. A proposal therefore always ends at a grammatical boundary or not at all.
3. Temperature sampling draws from the masked distribution, so even Best-of-N shadows cannot sample an illegal byte; `_pick` additionally records the picked byte's logprob into `_LOGPROBS`, which is what `last_confidence()` averages into the floor comparison. The logged probability is computed on the **unmasked** logits (`_pick` records `lg[pick] - logsumexp(lg)`): masking chooses the pick, and confidence measures the model's own probability for the byte the grammar allowed it to take.

## The length ceiling (`accepts` / `MAX_TEXT`)

`accepts(text)` is the decoder's door check, kept as one predicate so the ceiling can be gated at its boundary without loading a model:

```python
def accepts(text):
    """Whether a request is short enough to be the decoder's business."""
    if not text:
        return False
    raw = text if isinstance(text, (bytes, bytearray)) \
        else text.encode("utf-8", "replace")
    return len(raw) <= MAX_TEXT

MAX_TEXT = _max_text()   # REBAR_DECODER_MAX_TEXT, else 120
```

The default ceiling is 120 bytes of UTF-8 (the text is encoded with errors replaced before counting; a character count would let a short emoji string through at four bytes per character), because the shipped arm's window is 128 bytes and a request longer than the window is not what the served tier is for: refusing costs nothing, whereas inventing an answer for text the model cannot see costs an owner's trust. Raising it is a measurement decision (`REBAR_DECODER_MAX_TEXT`), never a config tweak made to silence abstentions. `_max_text()` floors at 1 and falls back to 120 on an unparsable value.

## Worked masking example

Mid-decode of `add mlik to my shopping list` against the shopping template, inside the value slot after `add ` has been emitted and `mli` is already out:

| State | Allowed next bytes include | Termination? |
|---|---|---|
| Slot, no core byte yet | slot class bytes (letters, digits, marks), UTF-8 leads | No (a slot needs a non-space core byte first) |
| Slot, core present (`mli`) | slot class bytes, plus space (first byte of the following literal `" to my..."`) | No (literal follows) |
| Slot at template end (`...list` complete) | slot class bytes (value may grow) | Yes: newline and EOT offered |
| Mid-multibyte (inside `é`) | continuation bytes 0x80..0xBF only | No |

The same machinery is why a value can never swallow the following template literal silently: the literal's first byte becomes available exactly when the slot has a core, and after that point choosing it is a grammatical choice the confidence score can see, not a leak.
## The decode loop, cache, and confidence accounting

`decode(text, ...)` is the serving entry point. Its first act is the ceiling check (`accepts`), then a cache lookup keyed by `(text, constrain, max_new, checkpoint identity, think key, template content key, sample temperature, narration, grammar environment, trace environment, copy-gate state)`: a repeated query is judged identically, restoring both the raw proposal and its confidence from cache, and the cache counters (`_STATS` hits/misses) are process-visible for benches. Misses decode under `_DECODE_LOCK`, with a second cache check inside the lock (a caller that waited may have been beaten to the same decode). Both caches are LRUs with their own bounds (`_CACHE_MAX` from `REBAR_DECODE_CACHE`, `_TRACE_MAX` from `REBAR_TRACE_CACHE`, each 512 by default, 0 disabling that cache): the coldest entry is evicted on insert, so one new answer no longer throws away every hot key.

```python
# organ/decoder.py:decode (trimmed)
key = (text, bool(constrain), int(max_new), _ckpt_id(), _think_key(),
       _templates_key(templates), _sample_temp(), narrate, _grammar_key(),
       _trace_env(), _copygate_key())
hit = _CACHE.get(key, _MISSING)
if hit is not _MISSING:
    _STATS["hits"] += 1
    raw, _LAST_CONF = hit
    return raw
with _DECODE_LOCK:
    ...
    _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                  if _LOGPROBS else None)
```

`constrain` defaults from `REBAR_CONSTRAIN` with default `"1"`: only the exact string `"1"` enables constrained decoding when the caller passes nothing. Trace-trained checkpoints emit derivation steps before the canonical (`tool shopping | item milk >> add milk to my shopping list`); the proposal is the tail after the **last** `" >> "` marker, and a plain-target checkpoint emits no marker, so the whole line is the proposal. One parser serves both formats, and constrained decoding is only valid for plain-target checkpoints (a trace model constrained to the canonical grammar could never emit its trace prefix).

`decode_prompt(prompt_ids, ...)` is the same contract over an explicit prompt: the user-text ceiling does not apply (the prompt carries rendered specs), but a hard 8192-byte prompt cap returns no proposal instead of overflowing any window the organ was built with. Its cache key is `(("prompt", tuple(prompt_ids)), ...)` with the same constrain/lock/confidence accounting.

`sample_decode(text, k=5, temp=0.7, max_new=320)` is the self-consistency pool: k raw decodes (trace plus tail) through the KV stepper path, callers filter and vote. It is stepper-only by design: a copy-gate (v7), index, or think-config checkpoint returns `[]` rather than silently sampling a different distribution, the temperature is floored at 0.05, special ids above the byte range are zeroed except EOT's own mass (the stop signal), the distribution is renormalised, and it honors the same 120-byte ceiling and decode lock as `decode`. `last_confidence()` is the geometric mean of the picked bytes' probabilities for the most recent decode (restored from cache on a hit, `None` after a batched decode), which is the number the fallback floor compares against.

## Checkpoint loading and think configuration

Loading (`_load`/`_load_now`) resolves the checkpoint through the shared order (environment (`REBAR_INTENT_CKPT`), then the promotion pointer, then the shipped `models/rebar-intent-v3d.pt`, then the legacy `/data/ornith-byte/rebar8_intent.pt`; see [Configuration](../setup/configuration.md)), reads arm flags out of the state dict (pointer head present, trace format, v7 `copy_gate.*` keys), and derives the effective think configuration (`_think_cfg`, `_arm_think`, `_effective_think`, `_think_key`): an arm recorded with think settings serves with them applied without any env var, and the think key is part of every cache key, so the same text under two think depths never collides in cache. The `_ckpt_id()` identity (path plus stat fingerprint) keys both the cache and the Rust stepper instance, which is what makes promotion and rollback safe inside a long-lived server process: the next decode after a promotion re-resolves backend, templates identity, and stepper together.

## What a constrained decode can and cannot emit

| Situation | Behaviour |
|---|---|
| FSM allowed set empty, termination not offered | Pick returns EOT immediately; downstream counts `no_proposal`, never garbage bytes. |
| Slot at template end | Newline and EOT join the allowed set; the model may grow the value or end the proposal. |
| Mid-multibyte character | Only continuation bytes (0x80..0xBF) allowed until the character completes. |
| Template literal in progress | Exactly one byte allowed (the literal's next byte); the model has no choice to get wrong. |
| Free prefix under `SegmentedFsm` | All 256 bytes plus EOT/BOS allowed until `" >> "` completes; the inner grammar constrains only the tail. |
| `REBAR_CONSTRAIN=0` | Plain argmax over the full vocabulary (free-form), still copy-gated and replayed afterwards. |
## Loading anatomy (`_load` / `_load_now`)

Loading is lazy (torch import happens inside `_load_now`, CPU-only by design) and double-checked under `_LOAD_LOCK`: the warm-up thread and the first abstain turn can arrive together at boot, and without the lock both would build a model and throw one away after paying for it. The cache identity is `_ckpt_id()`, so a pointer promotion in a running process loads the new checkpoint once, under the same lock.

```python
# organ/decoder.py:_load_now (trimmed)
ck = torch.load(ckpt, map_location="cpu", weights_only=True)
use_ix = "index_state" in ck
arm_kw = ck.get("arm_kw") if isinstance(ck.get("arm_kw"), dict) else {}
trained = int(arm_kw.get("window", 128))
window = window_provider(trained) if window_provider else trained
kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
          moe=True, zp=True, window=window)
for _k in ("levels", "gdn2", "exact_every", "moe", "zp", "tile"):
    if _k in arm_kw:
        kw[_k] = arm_kw[_k]
if int(arm_kw.get("pointer_head", 0) or 0):
    kw["pointer_head"] = 1     # build it, or strict=False silently drops ptr_*
_is_v7 = any(str(k).startswith("copy_gate.") for k in ck.get("model", {}))
m = (Rebar7 if _is_v7 else Rebar6)(d=int(arm_kw.get("d", 128)),
                                   layers=int(arm_kw.get("layers", 8)), **kw)
```

Load-bearing details, each from a measured failure:

- **Window is built in, not tuned later.** The arm records the window it was trained with; the deployment may inject a wider window (env or user settings through a window provider), and that is extrapolation, logged as such wherever it matters. The organ itself only knows the trained default.
- **Pointer geometry rides along.** When the checkpoint carries a pointer head, `carry` and `win_kv` are restored from `arm_kw`; without `win_kv` the tile join truncates the carry to the 128 default and the pointer attends over a stub of the document.
- **Trace format is recorded on the arm** (`trace_format=1`, or `REBAR_TRACE=1`), and think configuration is applied from the effective config (env first, else the arm's recorded think settings, including naive-mode `n_passes`).
- **Gates open from the checkpoint**: trained graft gate values in `ck["gates"]` are applied by name (`gates.open_`), so a gate the checkpoint never trained stays at its default rather than inheriting another arm's values.
- **The index ships cloned.** Index-model checkpoints carry `index_state`; the loader builds a fresh `PersistentIndex`, clones table/seen (and fp/pos/age when present; older checkpoints lack them and their entries simply never fingerprint-hit, degrading to index-less instead of matching wrongly), and keeps a pristine `base_state` clone that every decode resets from first, because a decode mutates the index.
- Parameters are frozen (`requires_grad_(False)`, `eval()`) before the model is published to other threads.

## decode(): cache, lock, tail parsing

`decode` strips the text, applies the `accepts` ceiling, resolves `constrain` (`REBAR_CONSTRAIN`, default on), and keys its cache on `(text, constrain, max_new, checkpoint identity, think key, template content key, sample temperature, narration, grammar environment, trace environment, copy-gate state)`. The template key is a content identity (`_templates_key`), never `id(templates)`: an id is reusable after garbage collection and blind to a mutated list, so an id-keyed cache could answer a different grammar's question with the previous grammar's bytes. The fallback still caches its template list on the controller and rebuilds it only under a registry fingerprint change. Hits restore both the raw proposal and its confidence, so a repeated query is judged identically to the first (the floor check cannot flap between repeats). Misses take `_DECODE_LOCK` and re-check the cache inside it (a caller that waited may have been beaten by the same decode). Both caches are LRUs (`_TRACE_CACHE` and the proposal cache), each bounded by its own environment variable and evicting the coldest entry.

Confidence is `exp(mean(_LOGPROBS))`, the geometric mean of picked-byte probabilities recorded by `_pick`; with no picks it is `None`, which the floor treats as no evidence rather than zero. Trace-format parsing happens on return: the proposal is the tail after the last `" >> "` marker, and a plain-target output (no marker) is its own proposal. For trace checkpoints the constraint itself hands off at that marker: bytes before it are free, bytes after it are grammar-constrained (see SegmentedFsm). `decode_prompt` shares the cache, lock, and accounting over an explicit prompt, with the 8192-byte hard prompt cap replacing the text ceiling (the prompt carries rendered specs, so the user-text ceiling would be meaningless there).

## sample_decode: the stepper-only pool

`sample_decode(text, k=5, temp=0.7, max_new=320)` returns k raw decodes (trace plus tail) for caller-side filtering and voting (self-consistency). It is stepper-only by design: when the loaded state carries an index (`base_state is not None`) or the model has `copy_gate`, it returns `[]` rather than sampling a silently different distribution. Each sample builds a fresh `SlowStepper` at the model's window, prefills the prompt (`[EOT] + bytes + TOOL_PREFIX`), then samples byte by byte with probabilities restricted to bytes below 256 (control ids above the byte range are zeroed), temperature floored at 0.05, stopping at EOT or newline, all under `_DECODE_LOCK` and the same `accepts` ceiling as `decode`.
## decode_many: batched rows, same contract

`decode_many(texts, max_new=200, constrain=None, batch=32, device=None)` exists because serving is one row at a time while benches are not:

| Property | Behaviour |
|---|---|
| Contract | Same parser, same stop bytes, same cache, same ceiling refusal as `decode()`, byte-for-byte identical output per row. |
| Why it exists | At batch 1 this 3.08M checkpoint measured 0.9x the CPU on a GPU (`training/device_batch_test.py`; recorded, not re-measured on 17/12/2026): a single request under 120 bytes cannot fill a card. Rows share one forward pass instead. |
| Padding safety | Rows are right-padded; a causal model's logits at position p read only positions at or before p, so a longer row's trailing bytes cannot reach a shorter row's cursor. That is checked, not assumed: `batch_decode_test.py` compares emitted tokens against `decode()` row by row. |
| Early stop | A row that stops early keeps its cursor and is skipped for the rest of the chunk; its written bytes are never read again (`_decode_chunk`). |
| Fallbacks | Trace checkpoints or positive sampling temperature skip the batched path entirely and decode per-row (no marker hand-off or sampling in batch). |
| Device | `device=None` reads `REBAR_DECODER_DEVICE` (default cpu); `"cuda"` takes the private model copy `_model_on` describes. |
| Confidence | Batched results cache `(proposal, None)`: no per-row confidence score exists, so `last_confidence()` is `None` after a batched decode and the floor treats it as no evidence. |
| Overhead note | Batching shares per-row Python overhead (about 30 decode steps per row at batch 1); it does not make a slow stepper fast. |

Cache keys in the batched path omit templates identity and temperature (batched decode has no sampling and its templates come from the caller-fixed path), and rows failing `accepts` keep their preset empty string without entering the work list. Chunking is by `batch` over the work list under `_DECODE_LOCK`, in input order, so output order always matches input order regardless of which rows hit cache.

## Recorded arms (in-tree history, not current measurements)

| Arm | Role | Recorded result (from the repository's own arm notes) |
|---|---|---|
| `rebar8_intent_v3d.pt` | Battery arm, personal tools; the published release arm | 154/162 at 18/18 precision on the frozen battery. |
| `rebar8_intent_x.pt` | Cross-tool arm (BFCL/SNIPS canonicals) | BFCL action 23.1%, SNIPS action 28.7% (the args wall, see [Consumer and resolution](consumer.md)). |
| `rebar8_intent_v4z.pt` | 201-family cross-tool dataset | Undertrained at 3,000 steps (val exact 0.300). |
| `rebar8_intent_v3e.pt` | Accented-value coverage (facts, items, names) plus expense-query canonicals | First bake used the 800-step default and was undertrained (decodes `none` on battery-shaped ASCII repairs); a 4,000-step retrain was in flight to match the v3d recipe. |

These rows are history, kept so old logs remain interpretable; the serving arm is whatever `distill.serve()` resolves now (see [Training](training.md)), and current numbers live in the battery reports, not in this table.
## Prompt assembly

Every decode path builds the same prompt shape. The plain path (`decode`, and each row of `decode_many`) is `[EOT] + utf8(text) + TOOL_PREFIX`, where `TOOL_PREFIX` is the literal byte string `"\ntool> "`: the model was trained on EOT-delimited packed streams ending in that marker, so the prompt is the training stream's own shape, not a chat template invented at serving time. The v2 path (`decode_prompt`) instead consumes caller-built ids from `organ/render.py:build_prompt` (facts line and candidate specs rendered before the query, per [Prompt rendering](#prompt-rendering-for-the-v2-path-organrenderpy) above), subject to the 8192-byte hard cap.

`_decode(text, max_new, constrain, prompt_ids=None, templates=None)` is the shared core both entry points call (the templates kwarg is passed only when supplied, so older fixed-signature fakes in tests keep working). The batched variant (`_decode_chunk`) builds the same per-row prompts, right-pads to the chunk's longest row, and decodes in lockstep: a row that stops early keeps its cursor frozen and is skipped for the rest of the chunk, which is safe exactly because causal logits at position p read only positions at or before p, and it is verified row-by-row against `decode()` by `batch_decode_test.py` rather than assumed.
## Cache counters and eviction

| Counter / bound | Behaviour |
|---|---|
| `_STATS["hits"]` / `_STATS["misses"]` | Incremented on every `decode()` cache lookup, including the batched path's per-row lookup; the second check inside `_DECODE_LOCK` counts a hit for a caller that waited. |
| `_CACHE_MAX` | The proposal cache's LRU bound (`REBAR_DECODE_CACHE`, default 512). On insert past the bound the coldest entry is evicted; `0` disables the cache. |
| `_TRACE_CACHE` | Per-key narration traces, an LRU with its own bound (`_TRACE_MAX`, `REBAR_TRACE_CACHE`, default 512; 0 disables it), filled on insert after a traced decode. |
| Batched entries | Stored as `(proposal, None)`: the confidence slot is empty by construction, so a later single `decode()` of the same text restores `None` confidence from a batched entry rather than recomputing. |

These bounds are deliberately small. The cache exists to make repeated identical repairs (retries, benches, sweep replays) free and deterministic, not to be a general memoization layer; LRU eviction keeps its worst case bounded while retaining the hot keys a clear would discard.
