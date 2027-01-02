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
  --ra-pill-sub: #94a3b8;
  --ra-fg: #0f172a;
  --ra-muted: #475569;
  --ra-accent-fg: #3730a3;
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
  padding: 18px;
  margin: 20px -16px;
  overflow-x: auto;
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
  --ra-pill-sub: #dbeafe;
  --ra-fg: #f8fafc;
  --ra-muted: #cbd5e1;
  --ra-accent-fg: #c7d2fe;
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
  min-width: 880px;
  height: auto;
  font-family: Ubuntu, system-ui, -apple-system, sans-serif;
}
</style>
<div class="rebar-arch-wrap">
<svg viewBox="0 0 1120 790" xmlns="http://www.w3.org/2000/svg">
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

  <text x="28" y="34" font-size="22" font-weight="700" fill="var(--ra-fg)">REBAR</text>
  <text x="28" y="54" font-size="12.5" fill="var(--ra-muted)">Mixture-of-Organs AI Model · Single Loop, Zero Silent Fallbacks</text>

  <rect x="430" y="14" width="260" height="46" rx="10" fill="var(--ra-pill-bg)"/>
  <text x="560" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--ra-pill-fg)">External Harnesses</text>
  <text x="560" y="50" text-anchor="middle" font-size="10.5" fill="var(--ra-pill-sub)">Concrete · OpenAI SDK · IDEs · MCP</text>

  <rect x="36" y="88" width="228" height="60" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="150" y="113" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Per-User Profile</text>
  <text x="150" y="132" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">online CPU head delta · habits · style</text>

  <rect x="382" y="82" width="356" height="72" rx="11" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.7"/>
  <text x="560" y="102" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--ra-accent-fg)" letter-spacing="0.06em">ENTRY</text>
  <text x="560" y="122" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ra-fg)">rebar_api.py / ModelAPI</text>
  <text x="560" y="140" text-anchor="middle" font-size="11" fill="var(--ra-muted)">typed turn intake · strict contract · zero silent fallbacks</text>

  <rect x="852" y="88" width="232" height="60" rx="10" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.5"/>
  <text x="968" y="109" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ra-fg)">MULTIMODAL INTAKE</text>
  <text x="968" y="126" text-anchor="middle" font-size="10" fill="var(--ra-muted)">VisionLayoutHead · vision_tower</text>
  <text x="968" y="139" text-anchor="middle" font-size="10" fill="var(--ra-muted)">dfine/owlv2 · htr-rs · audio · mesh</text>

  <rect x="386" y="180" width="348" height="52" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="560" y="202" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--ra-fg)">Big Loop (Single Loop, Zero Silent Fallbacks)</text>
  <text x="560" y="220" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">reads TurnGraph · dispatches specialist organs &amp; moves</text>

  <rect x="28" y="256" width="1064" height="168" rx="14" fill="var(--ra-panel)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="44" y="278" font-size="11" font-weight="700" fill="var(--ra-muted)" letter-spacing="0.05em">SPECIALIST ORGANS &amp; SUPPORT NNs</text>

  <rect x="44" y="290" width="248" height="56" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="168" y="310" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Coding Organ</text>
  <text x="168" y="326" text-anchor="middle" font-size="10" fill="var(--ra-muted)">CodeHead · EditLocatorHead · CodeEngram</text>
  <text x="168" y="339" text-anchor="middle" font-size="10" fill="var(--ra-muted)">HybridCodeIndex · Surgical Patch · Gate</text>

  <rect x="306" y="290" width="248" height="56" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="430" y="310" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Math &amp; Logic Organs</text>
  <text x="430" y="326" text-anchor="middle" font-size="10" fill="var(--ra-muted)">LogicHead · PRMHead · SymPy</text>
  <text x="430" y="339" text-anchor="middle" font-size="10" fill="var(--ra-muted)">CSP/SMT Solver · MCTS · Lean Proofs</text>

  <rect x="568" y="290" width="248" height="56" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="692" y="310" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Analyst &amp; Business</text>
  <text x="692" y="326" text-anchor="middle" font-size="10" fill="var(--ra-muted)">Table Reconciliation · Constrained Formulas</text>
  <text x="692" y="339" text-anchor="middle" font-size="10" fill="var(--ra-muted)">Ledger Audit · Attestation · SVG Charts</text>

  <rect x="830" y="290" width="248" height="56" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="954" y="310" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Temporal Memory</text>
  <text x="954" y="326" text-anchor="middle" font-size="10" fill="var(--ra-muted)">TemporalMemoryStore · Date Anchoring</text>
  <text x="954" y="339" text-anchor="middle" font-size="10" fill="var(--ra-muted)">Superseding Facts · Episodic Recall</text>

  <rect x="44" y="358" width="330" height="52" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="209" y="380" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Web Multi-Hop Research</text>
  <text x="209" y="398" text-anchor="middle" font-size="10" fill="var(--ra-muted)">IRCoT · SemanticRerankHead · Cross-Encoder</text>

  <rect x="394" y="358" width="332" height="52" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="560" y="380" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">Multimodal &amp; Perception</text>
  <text x="560" y="398" text-anchor="middle" font-size="10" fill="var(--ra-muted)">VisionLayoutHead · htr-rs · audio · video · mesh</text>

  <rect x="746" y="358" width="332" height="52" rx="9" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.2"/>
  <text x="912" y="380" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">MCP-Only External Tools</text>
  <text x="912" y="398" text-anchor="middle" font-size="10" fill="var(--ra-muted)">Blank slate · Runtime schema learning · Files · DB · Shell</text>

  <rect x="400" y="452" width="320" height="50" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.4"/>
  <text x="560" y="474" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--ra-fg)">Append-Only CompactTurnGraph</text>
  <text x="560" y="491" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">this turn + past turns · live-mask invariant proven in Lean</text>

  <rect x="376" y="528" width="368" height="56" rx="10" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.5"/>
  <text x="560" y="551" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Shared Graph-JEPA &amp; Trained Support Heads</text>
  <text x="560" y="569" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">Readiness · Move Scoring · RecoveryHead · AbstentionCalibratorHead</text>

  <rect x="400" y="610" width="320" height="52" rx="10" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.5"/>
  <text x="560" y="633" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">VERIFICATION GATE</text>
  <text x="560" y="650" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">attest · NLI · Perturbation Gate · Sandbox → Commit or Rewind</text>

  <rect x="30" y="694" width="290" height="54" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.3"/>
  <text x="175" y="717" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Compact Storage &amp; Audit</text>
  <text x="175" y="735" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">CompactTurnGraph · CodeEngram · Lean Proofs</text>

  <rect x="368" y="690" width="384" height="58" rx="10" fill="var(--ra-accent-bg)" stroke="var(--ra-accent-border)" stroke-width="1.6"/>
  <text x="560" y="711" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ra-fg)">PURE-RUST CPU WRITER · decoder-rs</text>
  <text x="560" y="728" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">Graph-Bound CQ3 Writer + Lean-Verified Scope &amp; Grammar Mask</text>
  <text x="560" y="742" text-anchor="middle" font-size="10" fill="var(--ra-muted)">ANSWER · COMPUTE · CODE · BASH (Zero PyTorch / Zero GPU)</text>

  <rect x="800" y="694" width="290" height="54" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)" stroke-width="1.3"/>
  <text x="945" y="717" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ra-fg)">Pure-Rust CPU Runtime</text>
  <text x="945" y="735" text-anchor="middle" font-size="10.5" fill="var(--ra-muted)">organ-rs · encoder-rs · htr-rs · decoder-rs</text>

  <rect x="348" y="758" width="424" height="28" rx="7" fill="var(--ra-pill-bg)"/>
  <text x="560" y="776" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ra-pill-fg)">Verified Output: Grounded Answer, Patch, Proof, or Named Abstention</text>

  <line x1="560" y1="60" x2="560" y2="80" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="264" y1="118" x2="380" y2="118" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="852" y1="118" x2="740" y2="118" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <path d="M 690 38 L 968 38 L 968 86" fill="none" stroke="var(--ra-line)" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>
  <rect x="765" y="28" width="136" height="20" rx="10" fill="var(--ra-card)" stroke="var(--ra-border)"/>
  <text x="833" y="42" text-anchor="middle" font-size="10" fill="var(--ra-muted)">images · audio · docs · 3D</text>

  <line x1="560" y1="154" x2="560" y2="178" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="232" x2="560" y2="254" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="424" x2="560" y2="450" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="502" x2="560" y2="526" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="584" x2="560" y2="608" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="662" x2="560" y2="688" stroke="var(--ra-line)" stroke-width="1.5" marker-end="url(#arr-gray)"/>

  <path d="M 400 636 L 218 636 L 218 426" fill="none" stroke="#ef4444" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <path d="M 218 256 L 218 206 L 384 206" fill="none" stroke="#ef4444" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <rect x="130" y="518" width="172" height="23" rx="11" fill="var(--ra-red-bg)" stroke="var(--ra-red-border)"/>
  <text x="216" y="533" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ra-red-fg)">Rewind: failed or missing</text>

  <path d="M 720 636 L 902 636 L 902 426" fill="none" stroke="#6366f1" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <path d="M 902 256 L 902 206 L 736 206" fill="none" stroke="#6366f1" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <rect x="832" y="518" width="140" height="23" rx="11" fill="var(--ra-blue-bg)" stroke="var(--ra-blue-border)"/>
  <text x="902" y="533" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ra-blue-fg)">Commit: next step</text>

  <path d="M 400 477 L 14 477 L 14 118 L 34 118" fill="none" stroke="#22c55e" stroke-width="1.5" marker-end="url(#arr-green)"/>
  <rect x="18" y="432" width="122" height="21" rx="10" fill="var(--ra-green-bg)" stroke="var(--ra-green-border)"/>
  <text x="79" y="446" text-anchor="middle" font-size="9.8" font-weight="600" fill="var(--ra-green-fg)">kept after every turn</text>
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
