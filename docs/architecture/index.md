<!-- description: The REBAR architecture: CPU + RAM native Mixture of Organs, TurnGraph (State.known), big_loop.py, <1M Graph-JEPA encoder, Graph-Bound Writer, and Lean 4 proofs. -->

# Architecture

REBAR is a CPU + RAM native Mixture of Organs AI model. It starts as a blank slate with MCP-only external tools, records every observation in an append-only `TurnGraph` (`State.known`), and emits grounded output through a Graph-Bound Writer.

Every organ and organelle is listed on the [organ map](organ-map.md).

## How a request flows

<div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:20px;margin:20px 0;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;overflow-x:auto;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;border-bottom:1px solid #1e293b;padding-bottom:10px;">
    <div>
      <strong style="font-size:1.1rem;color:#f8fafc;letter-spacing:0.04em;">REBAR — Mixture-of-Organs Model Architecture</strong>
      <div style="font-size:0.82rem;color:#94a3b8;">Single Transactional Loop · Deterministic Organelles + Specialist NNs · Pure-Rust CPU Runtime</div>
    </div>
    <span style="font-size:0.75rem;background:#1e3a8a;color:#bfdbfe;padding:4px 10px;border-radius:999px;">Zero Silent Fallbacks</span>
  </div>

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

| Stage | What happens |
|---|---|
| Server | Accepts the request, identifies the user, and sets the reply language. |
| User profile (`user_profile.py`) | Applies per-user context-injection and CPU online head adaptation. |
| `big_loop.py` | Runs the Mixture of Organs over the append-only `TurnGraph` (`State.known`). |
| Graph-JEPA (`jepa_organs.py`) | Shared `<1M` parameter encoder that embeds `State.known` for organs and heads. |
| Organs and MCP tools | Gather evidence from local state, files, images, or MCP-only external tools and append to `State.known`. |
| Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) | Generates `ANSWER`, `COMPUTE`, `CODE`, or `BASH` using CQ3/CQ4 quantization and `llguidance` grammar masks. |

Every decision and call along the way is written to the trace and the journal.

See [Graph gates](graph-gates.md) and [Replies and languages](replies.md).

## The model and writer

- **Shared Graph-JEPA encoder (`jepa_organs.py`)**: A `<1M` parameter encoder operating on `TurnGraph` (`State.known`) on CPU.
- **Per-user adaptation (`user_profile.py`)**: Context-injection and CPU online head adaptation personalize head behavior per user without modifying shared base weights.
- **Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`)**: Quantized Rust inference (`CQ3`/`CQ4`) paired with `llguidance` grammar masks constrains every generated token to valid `ANSWER`, `COMPUTE`, `CODE`, or `BASH` forms grounded in `State.known`.

See [The model](model.md) and [The Body](../body/index.md).

## Formal verification

Core loop termination, append-only `TurnGraph` monotonicity, and writer grounding invariants are proved in Lean 4:

- `RebarLoop.lean`: loop state transitions and `State.known` append-only invariants.
- `RebarWriter.lean`: grammar-masked writer binding and abstention invariants.

## Where the work lives

| Path | Responsibility |
|---|---|
| `organ/` | Organs and organelles: document/consumer QA, visual, tool support, memory, `jepa_organs.py`, `jepa_writer.py`. |
| `core_py/` | Engine core: `big_loop.py`, `TurnGraph` (`State.known`), `user_profile.py`, routing, gates, policy, guards. |
| `model/` | Neural model definitions, heads, tokenizers, and loaders. |
| `decoder-rs/` | Rust inference runtime (`CQ3`/`CQ4` quantization and `llguidance` grammar masks). |
| `organ-rs/` | Rust document archive and retrieval. |
| `core-rs/` | Rust routing and binding fast paths. |
| `calc/` | Exact arithmetic and symbolic calculation. |
| `training/` | Offline training and the optional Songe sleep cycle. |
| `tool_system/` | HTTP API, MCP server, harness adapters, and test campaigns. |

## Surfaces

- **HTTP API** (`tool_system/rebar_api.py`): question answering, verification, reranking, vision, capabilities, and chat completion.
- **`rebar-code` MCP server** (`tool_system/rebar_mcp.py`): stdio JSON-RPC for IDE and agent harnesses. External tools enter exclusively through MCP.
- **`dsh-rebar` UI**: workspace dashboard for records, citations, and visual queries.

## Deeper pages

- [The model](model.md): Graph-JEPA, heads, and Graph-Bound Writer.
- [Input head](input-head.md): free phrasing to a typed request.
- [Graph gates](graph-gates.md): assistant questions, memory, and schedule.
- [The graph loop](loop.md): `big_loop.py`, `TurnGraph`, and exit gates.
- [Reading long text](reading-long-text.md): many looks and carried state.
- [Replies and languages](replies.md): catalogs and the reply voice.
- [Tool-decision heads](tool-heads.md): conversation type, method choice, clause scope, reference source.
- [Actionability head](actionability-head.md): schema-conditioned call/no-call/missing-capability gate.
- [The body](../body/index.md): heads, organs, and organelles.
- [Organ retrieval](organ-retrieval.md): archive channels and scopes.
- [Consumer and resolution](consumer.md): document answer paths.
- [Memory and records](memory.md): facts, documents, and state.
- [Tools and policy](tools-and-policy.md): MCP-only external tools and gates.
- [The Rust boundary](rust-boundary.md): Rust crates (`decoder-rs`, `organ-rs`, `core-rs`) and the serving path.
- [Limits](limits.md): explicit boundaries.
