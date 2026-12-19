# Fusion and injection experiments: what was rejected

These mechanisms were built, measured and not promoted. They are removed from
the tree; the record below and the git history before the removal commit are
the evidence. Nothing here is a production flag, ABI entry point or default.

## Residual memory rows (`REBAR_FUSION` modes `fields`, `memory`)

The organ embedded typed fields in the prefill and an adapter turned each field
into a residual row at its absolute position (`decoder-rs/src/fusion.rs`,
`organ/fusion_adapter.py`). Measured 19/12/2026 through the Rust decoder
(`fusion_bench.py`), QA single-slot repair: baseline 6/21, `fields` 5/21,
`memory` 6/21, `fields,memory,grammar,trace` 11/21 against `grammar` alone
12/21. Neither mode beat the baseline and the combined arm was below grammar
alone. `REBAR_FUSION_AT` (head/tail), `REBAR_FUSION_GAIN` and the adapter
checkpoint switch existed only for this path.

## Per-hop retrieval (`hops`, `REBAR_FUSION_HOPS`, `REBAR_FUSION_CHAIN`)

`organ/fused_context.HopChain` and `fused_decode.chain_decode` bridged each
grounded value into a fresh organ query and excluded spent sources; the
fallback decoder ran the same chain behind `REBAR_FUSION_CHAIN` with
`REBAR_FUSION_CHAIN_HOPS`. At the context layer on all 500 LME rows,
answer-session recall was .860 one-shot against .961 per-hop and gold kept
.064 against .114; synthetic multi-hop chains reached 1.0 recall/answer
against .333/0.0. But no product caller passed a retriever into
`decode`/`decode_prompt`, each hop is another decode, and the LME harness pins
`REBAR_DECODER=0`, so end-to-end LME EM/F1 did not move. The chain was never
promoted.

## Learned fusion adapter (`REBAR_FUSED_ADAPTER`, `organ/fused_adapter_v1.json`)

The fused-core selector could read weights from a JSON file
(`fused_core_adapter.LinearAdapter`, trained by
`tool_system/fused_adapter_train.py`). On the 500 LME rows the fused core
scored `tool` .172 accuracy, and every fused arm was equal except `joint` at
.160: no fused-core encoding was a default candidate on that evidence, and the
adapter suite was saturated. The deterministic hand-set prior remains; the
learned weights, their loader, the artifact and the fitting code are gone.

## CrossFusion (`cross_fusion.rs`, feature bit 16384)

Gated cross-attention from block hidden states to organ memory tokens, behind
the `cross-fusion` cargo feature and `rb_cross_fusion_set/clear/rows/digest`.
No production caller installed an injector, so it could not become a default.
Its Python bindings, the parity dumps (`REBAR_CROSS_FUSION_DUMP`/`_EXPECT`) and
the `training/fusion` study around it are removed.

## Per-session weight injection (`injection.rs`, `abi_inject.rs`, RBIJ)

Runtime deltas on block modules - bias, FiLM, low-rank, steering - negotiated
through `FEATURE_INJECTION`, exported as RBIJ v1 checkpoints and materialized
into dense affine rows. Measured cost on the shipped arm (256-token prefill +
32 decoded tokens): bias on `out` in the noise, low-rank r8 +2%, r32 +11%,
r64 on `w2` +28%. No trained delta was ever measured on the fusion task, so
the serving mechanism had no quality claim. The Rust module, ABI, checkpoint
format and golden fixture, Python bindings, `injectbench`, the docs page, and
the `inject_export`/`weight_inject` training code are removed.

## Answer policy modes `shape` and `canon`

On the held-out split, `canon` raised exact EM but dropped declared-alt EM
(.2771 -> .2048) and F1; `shape` added nothing on EM and lost judge
(.3373 -> .3253). Both were lossy rewrites of a correct answer's own words.
`verify`, `render` and `trace` are the measured default that remains
(`docs/architecture/fusion-defaults.md`).
