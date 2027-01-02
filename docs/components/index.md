# REBAR Components: Organs, Heads, and Support NNs

Every neural head, deterministic organ, and runtime subsystem in REBAR has a dedicated page below.

## Core Neural Heads & Writer
- [Shared Graph-JEPA (`SharedJEPAOrgans`)](shared-jepa.md): `<1M` graph encoder over `TurnGraph` state.
- [Trained Support Heads](support-heads.md): `CodeHead` (149K), `PRMHead` (49K), `SemanticRerankHead` (148K), and `RecoveryHead` (50K).
- [Graph-Bound Writer & `decoder-rs`](graph-bound-writer.md): 350M CQ3 writer, Lean scope masks, and pure-Rust AVX2/F16C CPU inference.

## Specialist Organs & Deterministic Subsystems
- [Coding Stack](coding-stack.md): `coding_move`, `CodeEngram`, `HybridCodeIndex` (BM25 + Dense Vector + PageRank), `surgical_patch`, `regression_gate`, and `compiler_diagnostics`.
- [Math & Formal Proofs](math-and-proofs.md): `math_organ`, `math_proof_loop`, `mcts_search`, and SymPy/Lean verification.
- [Analyst, Business & Verification](analyst-and-business.md): `analyst_organ`, `business_report`, `report_verifier`, and `perturbation_gate`.
- [Memory, Temporal Reasoning & User Profile](memory-and-profile.md): `temporal_memory`, `memory_supersede`, `user_profile` online `<30 KB` CPU adaptation, and `proactive`.
- [Web Research & Multimodal Organs](web-and-multimodal.md): `web_multihop` (IRCoT + cross-encoder), `vision_tower`, `dfine`/`owlv2`, `htr-rs`, `audio_organ`, `video_stream`, and `mesh_physics`.
