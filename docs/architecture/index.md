<!-- description: The REBAR architecture: CPU + RAM native Mixture of Organs, TurnGraph (State.known), big_loop.py, <1M Graph-JEPA encoder, Graph-Bound Writer, and Lean 4 proofs. -->

# Architecture

REBAR is a CPU + RAM native Mixture of Organs AI model. It starts as a blank slate with MCP-only external tools, records every observation in an append-only `TurnGraph` (`State.known`), and emits grounded output through a Graph-Bound Writer.

Every organ and organelle is listed on the [organ map](organ-map.md).

## How a request flows

<style>
.rebar-arch-wrap {
  --ra-bg: #ffffff;
  --ra-border: #cbd5e1;
  --ra-panel: #f8fafc;
  --ra-card: #ffffff;
  --ra-accent-bg: #eef2ff;
  --ra-accent-border: #6366f1;
  --ra-pill-bg: #0f172a;
  --ra-pill-fg: #ffffff;
  --ra-fg: #0f172a;
  --ra-muted: #475569;
  --ra-line: #94a3b8;
  --ra-red-bg: #fef2f2;
  --ra-red-border: #fca5a5;
  --ra-red-fg: #b91c1c;
  --ra-blue-bg: #eef2ff;
  --ra-blue-border: #a5b4fc;
  --ra-blue-fg: #3730a3;
  --ra-green-bg: #f0fdf4;
  --ra-green-border: #86efac;
  --ra-green-fg: #15803d;
  background: var(--ra-bg);
  border: 1px solid var(--ra-border);
  border-radius: 14px;
  padding: 14px;
  margin: 18px 0;
}
[data-md-color-scheme="slate"] .rebar-arch-wrap {
  --ra-bg: #0f172a;
  --ra-border: #334155;
  --ra-panel: #111827;
  --ra-card: #1e293b;
  --ra-accent-bg: #1e1b4b;
  --ra-accent-border: #818cf8;
  --ra-pill-bg: #3b82f6;
  --ra-pill-fg: #ffffff;
  --ra-fg: #f8fafc;
  --ra-muted: #cbd5e1;
  --ra-line: #64748b;
  --ra-red-bg: #450a0a;
  --ra-red-border: #f87171;
  --ra-red-fg: #fecaca;
  --ra-blue-bg: #1e1b4b;
  --ra-blue-border: #818cf8;
  --ra-blue-fg: #e0e7ff;
  --ra-green-bg: #052e16;
  --ra-green-border: #4ade80;
  --ra-green-fg: #bbf7d0;
}
.rebar-arch-wrap svg {
  display: block;
  width: 100%;
  height: auto;
  font-family: Ubuntu, system-ui, -apple-system, sans-serif;
}
</style>
<div class="rebar-arch-wrap">
<svg viewBox="0 0 840 600" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ra-line)"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#6366f1"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e"/>
    </marker>
  </defs>

  <!-- Row 1: External Harnesses -->
  <rect x="305" y="10" width="230" height="36" rx="9" fill="var(--ra-pill-bg)"/>
  <text x="420" y="33" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-pill-fg)">External Harnesses</text>

  <!-- Row 2: Per-User Profile | Entry | Multimodal Intake -->
  <rect x="30" y="68" width="180" height="42" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="120" y="94" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--ra-fg)">Per-User Profile</text>

  <rect x="285" y="66" width="270" height="46" rx="10" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.6"/>
  <text x="420" y="94" text-anchor="middle" font-size="14.5" font-weight="700" fill="var(--ra-fg)">Entry</text>

  <rect x="630" y="68" width="180" height="42" rx="9" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.4"/>
  <text x="720" y="94" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--ra-fg)">Multimodal Intake</text>

  <!-- Row 3: Big Loop -->
  <rect x="295" y="136" width="250" height="40" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="420" y="161" text-anchor="middle" font-size="14.5" font-weight="700" fill="var(--ra-fg)">Big Loop</text>

  <!-- Row 4: Specialist Organs Container -->
  <rect x="30" y="198" width="780" height="126" rx="12" fill="var(--ra-panel)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="46" y="218" font-size="11" font-weight="700" fill="var(--ra-muted)" letter-spacing="0.06em">SPECIALIST ORGANS &amp; SUPPORT NNs</text>

  <rect x="46" y="228" width="176" height="38" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="134" y="252" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Coding Organ</text>

  <rect x="236" y="228" width="176" height="38" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="324" y="252" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Math &amp; Logic</text>

  <rect x="426" y="228" width="176" height="38" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="514" y="252" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Analyst &amp; Business</text>

  <rect x="616" y="228" width="178" height="38" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="705" y="252" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Temporal Memory</text>

  <rect x="46" y="276" width="240" height="36" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="166" y="299" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Web Multi-Hop</text>

  <rect x="300" y="276" width="240" height="36" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="420" y="299" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Vision · HTR · Audio · 3D</text>

  <rect x="554" y="276" width="240" height="36" rx="8" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="674" y="299" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">MCP-Only Tools</text>

  <!-- Row 5: TurnGraph -->
  <rect x="295" y="346" width="250" height="38" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="420" y="370" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-fg)">CompactTurnGraph</text>

  <!-- Row 6: Shared Graph-JEPA & Support NNs -->
  <rect x="230" y="402" width="380" height="48" rx="9" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.5"/>
  <text x="420" y="422" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-fg)">Shared Graph-JEPA + 8 Support NNs</text>
  <text x="420" y="440" text-anchor="middle" font-size="10.2" fill="var(--ra-muted)">Code · EditLocator · Logic · PRM · Rerank · VisionLayout · Recovery · Abstention</text>

  <!-- Row 7: Verification Gate -->
  <rect x="295" y="468" width="250" height="38" rx="9" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.5"/>
  <text x="420" y="492" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-fg)">Verification Gate</text>

  <!-- Row 8: Writer + Side Boxes -->
  <rect x="30" y="528" width="210" height="38" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.3"/>
  <text x="135" y="552" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Storage &amp; Lean Proofs</text>

  <rect x="275" y="526" width="290" height="42" rx="9" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.6"/>
  <text x="420" y="552" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-fg)">Pure-Rust Graph-Bound Writer</text>

  <rect x="600" y="528" width="210" height="38" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.3"/>
  <text x="705" y="552" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Pure-Rust CPU Runtime</text>

  <!-- Bottom Dark Pill -->
  <rect x="285" y="576" width="270" height="22" rx="6" fill="var(--ra-pill-bg)"/>
  <text x="420" y="591" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ra-pill-fg)">Grounded Answer, Patch, or Proof</text>

  <!-- Connectors -->
  <line x1="420" y1="46" x2="420" y2="64" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="210" y1="89" x2="283" y2="89" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="630" y1="89" x2="557" y2="89" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <path d="M 535 28 L 720 28 L 720 66" fill="none" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>

  <line x1="420" y1="112" x2="420" y2="134" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="420" y1="176" x2="420" y2="196" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="420" y1="324" x2="420" y2="344" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="420" y1="384" x2="420" y2="404" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="420" y1="446" x2="420" y2="466" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="420" y1="506" x2="420" y2="524" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>

  <!-- Red Rewind Loop -->
  <path d="M 295 487 L 155 487 L 155 326" fill="none" stroke="#ef4444" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <path d="M 155 198 L 155 156 L 293 156" fill="none" stroke="#ef4444" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <rect x="114" y="400" width="82" height="22" rx="11" fill="var(--ra-red-bg)" stroke="var(--ra-red-border)"/>
  <text x="155" y="415" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ra-red-fg)">Rewind</text>

  <!-- Blue Commit Loop -->
  <path d="M 545 487 L 685 487 L 685 326" fill="none" stroke="#6366f1" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <path d="M 685 198 L 685 156 L 547 156" fill="none" stroke="#6366f1" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <rect x="644" y="400" width="82" height="22" rx="11" fill="var(--ra-blue-bg)" stroke="var(--ra-blue-border)"/>
  <text x="685" y="415" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ra-blue-fg)">Commit</text>

  <!-- Green Per-User Profile Loop -->
  <path d="M 295 365 L 14 365 L 14 89 L 28 89" fill="none" stroke="#22c55e" stroke-width="1.5" marker-end="url(#arr-green)"/>

  <!-- Storage & Runtime Dashed Connectors -->
  <path d="M 80 528 L 80 326" fill="none" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-start="url(#arr-gray)" marker-end="url(#arr-gray)"/>
  <line x1="240" y1="547" x2="273" y2="547" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>
  <path d="M 760 528 L 760 326" fill="none" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>
  <line x1="600" y1="547" x2="567" y2="547" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>
</svg>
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
