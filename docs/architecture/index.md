<!-- description: The REBAR architecture: CPU + RAM native Mixture of Organs, TurnGraph (State.known), big_loop.py, <1M Graph-JEPA encoder, Graph-Bound Writer, and Lean 4 proofs. -->

# Architecture

REBAR is a CPU + RAM native Mixture of Organs AI model. It starts as a blank slate with MCP-only external tools, records every observation in an append-only `TurnGraph` (`State.known`), and emits grounded output through a Graph-Bound Writer.

Every organ and organelle is listed on the [organ map](organ-map.md).

## How a request flows

<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:16px;margin:20px 0;overflow-x:auto;">
<svg viewBox="0 0 1120 790" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Ubuntu,system-ui,-apple-system,sans-serif;display:block;max-width:1120px;margin:0 auto;">
  <defs>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/>
    </marker>
  </defs>

  <!-- Title -->
  <text x="28" y="34" font-size="20" font-weight="700" fill="#0f172a">REBAR</text>
  <text x="28" y="54" font-size="11.5" fill="#64748b">Mixture-of-Organs AI Model · Single Loop, Zero Silent Fallbacks</text>

  <!-- Top Dark Pill: External Harnesses -->
  <rect x="445" y="16" width="230" height="44" rx="10" fill="#0f172a"/>
  <text x="560" y="35" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">External Harnesses</text>
  <text x="560" y="50" text-anchor="middle" font-size="10" fill="#94a3b8">Concrete · OpenAI SDK · IDEs · MCP</text>

  <!-- Row 2: Per-User Profile | Entry | Multimodal Intake -->
  <rect x="36" y="88" width="225" height="58" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="148" y="112" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Per-User Profile</text>
  <text x="148" y="130" text-anchor="middle" font-size="10" fill="#64748b">online CPU head delta · habits · style</text>

  <rect x="385" y="82" width="350" height="70" rx="11" fill="#eef2ff" stroke="#6366f1" stroke-width="1.6"/>
  <text x="560" y="102" text-anchor="middle" font-size="10" font-weight="700" fill="#4f46e5" letter-spacing="0.06em">ENTRY</text>
  <text x="560" y="121" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">rebar_api.py / ModelAPI</text>
  <text x="560" y="138" text-anchor="middle" font-size="10.5" fill="#475569">typed turn intake · strict contract · zero silent fallbacks</text>

  <rect x="855" y="88" width="228" height="58" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.4"/>
  <text x="969" y="108" text-anchor="middle" font-size="11" font-weight="700" fill="#1e1b4b">MULTIMODAL INTAKE</text>
  <text x="969" y="124" text-anchor="middle" font-size="9.5" fill="#475569">VisionLayoutHead · vision_tower</text>
  <text x="969" y="137" text-anchor="middle" font-size="9.5" fill="#475569">dfine/owlv2 · htr-rs · audio · mesh</text>

  <!-- Row 3: Big Loop -->
  <rect x="392" y="180" width="336" height="50" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="201" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">Big Loop (Single Loop, Zero Silent Fallbacks)</text>
  <text x="560" y="218" text-anchor="middle" font-size="10" fill="#64748b">reads TurnGraph · dispatches specialist organs &amp; moves</text>

  <!-- Row 4: Specialist Organs Container -->
  <rect x="28" y="256" width="1064" height="168" rx="14" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.4"/>
  <text x="44" y="277" font-size="10.5" font-weight="700" fill="#64748b" letter-spacing="0.05em">SPECIALIST ORGANS &amp; SUPPORT NNs</text>

  <!-- Organs Top Row (4 boxes) -->
  <rect x="44" y="290" width="248" height="56" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="168" y="310" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Coding Organ (coding_move)</text>
  <text x="168" y="325" text-anchor="middle" font-size="9.5" fill="#64748b">CodeHead · EditLocatorHead · CodeEngram</text>
  <text x="168" y="338" text-anchor="middle" font-size="9.5" fill="#64748b">HybridCodeIndex · Surgical Patch · Gate</text>

  <rect x="306" y="290" width="248" height="56" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="430" y="310" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Math &amp; Logic Organs</text>
  <text x="430" y="325" text-anchor="middle" font-size="9.5" fill="#64748b">LogicHead · PRMHead · SymPy</text>
  <text x="430" y="338" text-anchor="middle" font-size="9.5" fill="#64748b">CSP/SMT Solver · MCTS · Lean Proofs</text>

  <rect x="568" y="290" width="248" height="56" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="692" y="310" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Analyst &amp; Business</text>
  <text x="692" y="325" text-anchor="middle" font-size="9.5" fill="#64748b">Table Reconciliation · Constrained Formulas</text>
  <text x="692" y="338" text-anchor="middle" font-size="9.5" fill="#64748b">Ledger Audit · Attestation · SVG Charts</text>

  <rect x="830" y="290" width="248" height="56" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="954" y="310" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Temporal Memory</text>
  <text x="954" y="325" text-anchor="middle" font-size="9.5" fill="#64748b">TemporalMemoryStore · Date Anchoring</text>
  <text x="954" y="338" text-anchor="middle" font-size="9.5" fill="#64748b">Superseding Facts · Episodic Recall</text>

  <!-- Organs Bottom Row (3 boxes) -->
  <rect x="44" y="358" width="330" height="52" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="209" y="379" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Web Multi-Hop Research</text>
  <text x="209" y="396" text-anchor="middle" font-size="9.5" fill="#64748b">IRCoT · SemanticRerankHead · Cross-Encoder</text>

  <rect x="394" y="358" width="332" height="52" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="560" y="379" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Multimodal &amp; Perception</text>
  <text x="560" y="396" text-anchor="middle" font-size="9.5" fill="#64748b">VisionLayoutHead · htr-rs · audio · video · mesh_physics</text>

  <rect x="746" y="358" width="332" height="52" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="912" y="379" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">MCP-Only External Tools</text>
  <text x="912" y="396" text-anchor="middle" font-size="9.5" fill="#64748b">Blank slate · Runtime schema learning · Files · DB · Shell</text>

  <!-- Row 5: TurnGraph -->
  <rect x="405" y="452" width="310" height="50" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="473" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">Append-Only CompactTurnGraph</text>
  <text x="560" y="490" text-anchor="middle" font-size="10" fill="#64748b">this turn + past turns · live-mask invariant proven in Lean</text>

  <!-- Row 6: Shared Graph-JEPA & Support Heads -->
  <rect x="382" y="528" width="356" height="56" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.5"/>
  <text x="560" y="550" text-anchor="middle" font-size="12" font-weight="700" fill="#1e1b4b">Shared Graph-JEPA &amp; Trained Support Heads</text>
  <text x="560" y="568" text-anchor="middle" font-size="9.8" fill="#475569">Readiness · Move Scoring · RecoveryHead · AbstentionCalibratorHead</text>

  <!-- Row 7: Verification Gate -->
  <rect x="405" y="610" width="310" height="52" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.5"/>
  <text x="560" y="632" text-anchor="middle" font-size="12" font-weight="700" fill="#1e1b4b">VERIFICATION GATE</text>
  <text x="560" y="649" text-anchor="middle" font-size="10" fill="#475569">attest · NLI · Perturbation Gate · Sandbox → Commit or Rewind</text>

  <!-- Row 8: Pure-Rust CPU Writer + Side Boxes -->
  <rect x="30" y="694" width="290" height="54" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="175" y="716" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Compact Storage &amp; Audit</text>
  <text x="175" y="733" text-anchor="middle" font-size="10" fill="#64748b">CompactTurnGraph · CodeEngram · Lean Proofs</text>

  <rect x="372" y="690" width="376" height="58" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.6"/>
  <text x="560" y="711" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e1b4b">PURE-RUST CPU WRITER · decoder-rs</text>
  <text x="560" y="727" text-anchor="middle" font-size="10" fill="#475569">Graph-Bound CQ3 Writer + Lean-Verified Scope &amp; Grammar Mask</text>
  <text x="560" y="741" text-anchor="middle" font-size="9.5" fill="#64748b">ANSWER · COMPUTE · CODE · BASH (Zero PyTorch / Zero GPU)</text>

  <rect x="800" y="694" width="290" height="54" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="945" y="716" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Pure-Rust CPU Runtime</text>
  <text x="945" y="733" text-anchor="middle" font-size="10" fill="#64748b">organ-rs · encoder-rs · htr-rs · decoder-rs</text>

  <!-- Bottom Dark Pill -->
  <rect x="358" y="758" width="404" height="28" rx="7" fill="#0f172a"/>
  <text x="560" y="776" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">Verified Output: Grounded Answer, Patch, Proof, or Named Abstention</text>

  <!-- Orthogonal Connectors -->
  <line x1="560" y1="60" x2="560" y2="80" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="261" y1="117" x2="383" y2="117" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="855" y1="117" x2="737" y2="117" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <path d="M 675 38 L 969 38 L 969 86" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5,4" marker-end="url(#arr-gray)"/>
  <rect x="765" y="28" width="128" height="19" rx="9" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="829" y="41" text-anchor="middle" font-size="9.5" fill="#64748b">images · audio · docs · 3D</text>

  <line x1="560" y1="152" x2="560" y2="178" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="230" x2="560" y2="254" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="424" x2="560" y2="450" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="502" x2="560" y2="526" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="584" x2="560" y2="608" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="560" y1="662" x2="560" y2="688" stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr-gray)"/>

  <!-- Red Rewind Loop (left) -->
  <path d="M 405 636 L 218 636 L 218 426" fill="none" stroke="#dc2626" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <path d="M 218 256 L 218 205 L 390 205" fill="none" stroke="#dc2626" stroke-width="1.6" marker-end="url(#arr-red)"/>
  <rect x="132" y="518" width="166" height="22" rx="11" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="215" y="532" text-anchor="middle" font-size="9.5" font-weight="600" fill="#b91c1c">Rewind: failed or missing</text>

  <!-- Blue Commit Loop (right) -->
  <path d="M 715 636 L 902 636 L 902 426" fill="none" stroke="#4f46e5" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <path d="M 902 256 L 902 205 L 730 205" fill="none" stroke="#4f46e5" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <rect x="836" y="518" width="132" height="22" rx="11" fill="#eef2ff" stroke="#a5b4fc"/>
  <text x="902" y="532" text-anchor="middle" font-size="9.5" font-weight="600" fill="#3730a3">Commit: next step</text>

  <!-- Green Per-User Profile Loop (far left) -->
  <path d="M 405 477 L 14 477 L 14 117 L 34 117" fill="none" stroke="#16a34a" stroke-width="1.5" marker-end="url(#arr-green)"/>
  <rect x="18" y="432" width="114" height="20" rx="10" fill="#f0fdf4" stroke="#86efac"/>
  <text x="75" y="445" text-anchor="middle" font-size="9.2" font-weight="600" fill="#15803d">kept after every turn</text>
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
