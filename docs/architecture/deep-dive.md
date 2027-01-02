# REBAR Architecture Deep-Dive

## What REBAR Is (and What the Name Means)

**REBAR is not a wrapper or an "answer engine" — it is an AI model built on a different architecture: a Mixture of Organs.**

Just as steel **rebar** gives **concrete** its structural strength, REBAR provides the deterministic skeleton, formal verification, and structured memory that make small specialist neural networks reliable on everyday CPU and RAM (and pairs natively with the **Concrete** harness).

Instead of cramming world knowledge, arithmetic, code execution, and reasoning into one 70B+ parameter monolith, REBAR splits intelligence into:
- **Deterministic organelles** for everything exact (arithmetic, symbolic algebra, logic/CSP solving, AST parsing, table formulas, ledger math).
- **Small specialist neural heads** (`SharedJEPAOrgans` + 8 tiny support NNs) for ambiguity, routing, localization, reranking, and recovery.
- **One Graph-Bound Writer** that only emits fluent glue tokens and live `TurnGraph` node IDs under a Lean-verified scope mask.
- **One transactional loop (`big_loop`)** with zero silent fallbacks: every step either commits verified evidence to `TurnGraph` or rewinds.

## Interactive Architecture Map

<div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:20px;margin:20px 0;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;overflow-x:auto;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;border-bottom:1px solid #1e293b;padding-bottom:10px;">
    <div>
      <strong style="font-size:1.1rem;color:#f8fafc;letter-spacing:0.04em;">REBAR — Mixture-of-Organs Model Architecture</strong>
      <div style="font-size:0.82rem;color:#94a3b8;">Single Transactional Loop · Deterministic Organelles + Specialist NNs · Pure-Rust CPU Runtime</div>
    </div>
    <span style="font-size:0.75rem;background:#1e3a8a;color:#bfdbfe;padding:4px 10px;border-radius:999px;">Zero Silent Fallbacks</span>
  </div>

  <!-- Entry Row -->
  <div style="display:grid;grid-template-columns:1fr 1.6fr 1fr;gap:12px;margin-bottom:12px;">
    <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:10px 12px;">
      <div style="font-size:0.72rem;color:#38bdf8;font-weight:700;text-transform:uppercase;">Per-User Profile</div>
      <div style="font-size:0.82rem;color:#cbd5e1;margin-top:4px;">Aliases, style, tool affinities, online CPU head delta</div>
    </div>
    <div style="background:#172554;border:1px solid #3b82f6;border-radius:10px;padding:10px 12px;text-align:center;">
      <div style="font-size:0.72rem;color:#93c5fd;font-weight:700;text-transform:uppercase;">Entry Surface</div>
      <div style="font-size:0.9rem;color:#f8fafc;font-weight:600;margin-top:2px;">Concrete · OpenAI SDK · MCP · ModelAPI</div>
      <div style="font-size:0.78rem;color:#bfdbfe;">Typed turn intake into Big Loop</div>
    </div>
    <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:10px 12px;">
      <div style="font-size:0.72rem;color:#a78bfa;font-weight:700;text-transform:uppercase;">Multimodal Intake</div>
      <div style="font-size:0.82rem;color:#cbd5e1;margin-top:4px;">VisionLayoutHead · vision_tower · dfine/owlv2 · htr-rs · audio · mesh_physics</div>
    </div>
  </div>

  <div style="text-align:center;color:#64748b;font-size:0.9rem;margin:4px 0;">▼</div>

  <!-- Big Loop + Organs -->
  <div style="background:#111827;border:1px solid #334155;border-radius:12px;padding:14px;margin-bottom:12px;">
    <div style="font-size:0.78rem;color:#f8fafc;font-weight:700;text-transform:uppercase;margin-bottom:10px;">Big Loop — Specialist Organs &amp; Internals</div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;">
      <div style="background:#1e293b;border-left:3px solid #38bdf8;border-radius:8px;padding:10px;">
        <strong style="font-size:0.85rem;color:#f8fafc;">Coding Organ</strong>
        <div style="font-size:0.76rem;color:#94a3b8;margin-top:4px;">CodeHead · EditLocatorHead · CodeEngram · HybridCodeIndex (BM25 + Vector + PageRank) · Surgical Patch · Regression Gate</div>
      </div>
      <div style="background:#1e293b;border-left:3px solid #34d399;border-radius:8px;padding:10px;">
        <strong style="font-size:0.85rem;color:#f8fafc;">Math &amp; Logic Organs</strong>
        <div style="font-size:0.76rem;color:#94a3b8;margin-top:4px;">LogicHead · PRMHead · SymPy algebra · CSP/SMT constraint solver · MCTS · Lean proof checks</div>
      </div>
      <div style="background:#1e293b;border-left:3px solid #fbbf24;border-radius:8px;padding:10px;">
        <strong style="font-size:0.85rem;color:#f8fafc;">Analyst &amp; Business</strong>
        <div style="font-size:0.76rem;color:#94a3b8;margin-top:4px;">Table schema reconciliation · Constrained formulas · Ledger reconciliation · Auditable SVG charts</div>
      </div>
      <div style="background:#1e293b;border-left:3px solid #f472b6;border-radius:8px;padding:10px;">
        <strong style="font-size:0.85rem;color:#f8fafc;">Memory &amp; Web Research</strong>
        <div style="font-size:0.76rem;color:#94a3b8;margin-top:4px;">TemporalMemoryStore · Relative date resolution · IRCoT multi-hop web · SemanticRerankHead · MCP-only external tools</div>
      </div>
    </div>
  </div>

  <div style="text-align:center;color:#64748b;font-size:0.9rem;margin:4px 0;">▼ reads &amp; writes live nodes</div>

  <!-- TurnGraph + Heads -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px;">
    <div style="background:#1e293b;border:1px solid #475569;border-radius:10px;padding:12px;">
      <div style="font-size:0.75rem;color:#34d399;font-weight:700;text-transform:uppercase;">Append-Only CompactTurnGraph</div>
      <div style="font-size:0.8rem;color:#cbd5e1;margin-top:4px;">Git-like commit graph (request, call, evidence, value, miss, change, reply) with transactional rollback and Lean-proven live-node visibility.</div>
    </div>
    <div style="background:#1e293b;border:1px solid #475569;border-radius:10px;padding:12px;">
      <div style="font-size:0.75rem;color:#60a5fa;font-weight:700;text-transform:uppercase;">Shared Graph-JEPA + Support NNs</div>
      <div style="font-size:0.8rem;color:#cbd5e1;margin-top:4px;">One compact graph encoder powering readiness, move scoring, RecoveryHead, and AbstentionCalibratorHead.</div>
    </div>
  </div>

  <div style="text-align:center;color:#64748b;font-size:0.9rem;margin:4px 0;">▼</div>

  <!-- Verification + Pure Rust Writer -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
    <div style="background:#1c1917;border:1px solid #f59e0b;border-radius:10px;padding:12px;">
      <div style="font-size:0.75rem;color:#fbbf24;font-weight:700;text-transform:uppercase;">Verification &amp; Attestation Gate</div>
      <div style="font-size:0.8rem;color:#fde68a;margin-top:4px;">attest · NLI check · Perturbation Gate · Sandbox -> <strong>Commit</strong> or <strong>Rewind &amp; Loop</strong></div>
    </div>
    <div style="background:#0c4a6e;border:1px solid #38bdf8;border-radius:10px;padding:12px;">
      <div style="font-size:0.75rem;color:#7dd3fc;font-weight:700;text-transform:uppercase;">Pure-Rust CPU Writer (decoder-rs)</div>
      <div style="font-size:0.8rem;color:#e0f2fe;margin-top:4px;">Graph-Bound CQ3 Writer + Lean-verified scope &amp; grammar mask (ANSWER, COMPUTE, CODE, BASH) -> Grounded Answer, Patch, Proof, or Named Abstention.</div>
    </div>
  </div>
</div>

## How a Turn Works at a High Level

1. **Inject Context:** Active per-user preferences and prior turns join the append-only `TurnGraph`.
2. **Plan and Gather:** `big_loop` wakes only the specialist organs needed for the turn (coding, math/logic, analyst, temporal memory, web, vision/HTR, or MCP tools) and writes attested evidence nodes to `TurnGraph`.
3. **Score and Verify:** `SharedJEPAOrgans` and the tiny support NNs score readiness, localize edits, or trigger structured recovery; `attest`, NLI, and sandboxes verify every claim and patch.
4. **Write Under Scope Mask:** `decoder-rs` renders the final answer, code patch, or proof while mathematically blocking any token or citation not backed by a live `TurnGraph` node.

## Component Reference

Every organ, head, and support NN has a dedicated page in [Components Overview](../components/index.md).
