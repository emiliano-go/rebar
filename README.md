<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="Rebar" width="380" height="152">
  </picture>
</p>

<p align="center">
  <em>A model that learns at runtime.</em>
</p>

<p align="center">
  <sub>The weights stay fixed; what grows is the runtime. Taught names, accepted repairs,
  routines, records, documents and memories are stored as data and read on the next turn,
  so the system gets more specific with use without retraining, while staying fast on
  ordinary hardware.
  <a href="docs/start-here/learns-at-runtime.md">What that means</a>.</sub>
</p>

<p align="center">
  <a href="https://rebar.emiliano-go.com/">
    <img src="https://img.shields.io/badge/Docs-rebar.emiliano-go.com-2C7BE5?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge" alt="License">
  </a>
</p>

<p align="center">
  <strong><a href="https://rebar.emiliano-go.com/">Full documentation</a></strong>
  &nbsp;|&nbsp;
  <strong><a href="https://github.com/emiliano-go/rebar">Source Code</a></strong>
</p>

---

Rebar answers questions about what you actually have on file: what you spent, who you met, what you were told, which pages you kept. It runs on your own computer, against your own files, with no account to sign into and no service holding a copy.

The answers are computed rather than guessed. A deterministic rules layer routes each request by grammar and vocabulary, validates it against typed record tools, and writes a value only when that value appears in your own words. A <!--m:model.parameters-->3,079,826<!--/m-->-parameter byte-level network repairs only the requests the rules cannot parse, and never answers in their place. The retrieval organ and the decoder both have Rust implementations; records and rules run without Rust, document questions need the organ. The weights are <!--m:model.weights_mb-->11.8<!--/m--> MiB (<!--m:model.checkpoint_bytes-->12,364,092<!--/m--> bytes), CPU only, MIT.

When it cannot answer, it names the step that stopped it instead of producing something plausible. That is what owning the layer rather than renting it buys you: you can read what it did, and every claim behind the answer is enforced by a gate that can fail.

---

## Why own the layer?

A rented assistant holds a copy of your records, answers from a context window you cannot inspect, and fills gaps fluently when the evidence runs out. Rebar inverts each of those: the corpus stays on disk, retrieval returns exact spans with provenance, values are copied rather than generated, and a refusal is a named reason (`no_value`, `tool_ambiguous`, `access_denied`) instead of a plausible paragraph. The small attention window (<!--m:window.attention.default_bytes-->128<!--/m--> bytes on the shipped arm, <!--m:window.attention.trained_bytes-->2,048<!--/m--> on the default long profile) is a measurement, not a limitation being hidden: the archive is outside the window by design, and larger windows are labelled extrapolated wherever they appear.

[Read the full argument](https://rebar.emiliano-go.com/start-here/why-rebar/)

---

## Setup

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh   # venv, Rust crates (organ-rs, decoder-rs; core-rs builds separately), decoder weights dump
```

Then follow the [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/) for a first answer. Requires Python 3.10+ and a Rust toolchain for the organ and the decoder; records and rules run without it, decoder repairs and document questions do not. Torch is the offline reference (parity, training, the optional semantic router), not a serving dependency.

The intent arm's release asset currently returns 404, so bootstrap needs `models/rebar-intent-v3d.pt` placed by hand; the demo, API and suites can instead use `REBAR_INTENT_CKPT`. The Quickstart has both workarounds.

---

## What it can answer, and what it cannot

| It can | How |
|---|---|
| Record facts, items, expenses, schedules, contacts | Typed tools with required-field gates; a value is written only from your words |
| Answer possessive questions from memory | The facts store answers "my ..." questions first; the document archive never does |
| Find the passage that defines something | Proof-of-definition over retrieved sections, with citations and a conflict abstention |
| Aggregate over your files | Sums and counts computed over retrieved spans, with the spans named so the arithmetic can be repeated |
| Answer across sources | Entity resolution over files, databases, and ingested spreadsheets, with labelled rationale |
| Say why it stopped | Every abstention carries the reason that names the step |

| It cannot | Why |
|---|---|
| Invent a value it was not given | Values are copied from your words (copy gate) or computed over spans; there is no route for invention |
| Answer possessive questions from documents | "My" questions are memory territory; a typo must not become a document citation |
| Replace a refusal with a repair of its own choosing | The decoder proposes within grammar and the proposal replays through the same gates |
| Hold a multi-turn hidden state | Each turn is journaled and decidable from the record; the only state is journaled and named (pendings, plans, session subject), never latent |
| Claim a trained 32K attention window | The shipped arm's attention window is <!--m:window.attention.default_bytes-->128<!--/m--> bytes and the default long profile is <!--m:window.attention.trained_bytes-->2,048<!--/m-->; 16k/32k belongs to the document context window, and wider attention settings are labelled extrapolated |

The full statement, component by component, is the [Limits page](https://rebar.emiliano-go.com/architecture/limits/).

---

## How a turn works

1. **Route.** The deterministic router scores the request against the tool registry by grammar and vocabulary. Ties abstain.
2. **Retrieve.** If the turn needs documents, the Rust organ returns ranked spans with provenance, scoped to what the turn may cite.
3. **Repair (only on abstention).** The byte network proposes a canonical rephrasing under a grammar FSM; the copy gate checks every value against your words.
4. **Replay.** The proposal re-runs validators, confirm gates, and the journal. A blocked proposal keeps the original refusal.
5. **Answer or abstain.** The answer is computed from the assembled evidence package, or the turn returns the named reason it stopped.

### The four layers

| Layer | Holds | Implemented in |
|---|---|---|
| 1. Persistent source of truth | Original documents (immutable, versioned), records, tables, provenance | Record store (SQLite `rebar.db`); Rust organ archive |
| 2. Organ retrieval | Indexes that locate the relevant passage, cell, or table | `organ-rs`: BM25, exact, field, date, and byte-trigram channels, RRF fusion |
| 3. Compressed memory | Recurrent summaries carried across tiles; guides retrieval, never replaces evidence | Model slow path; Rust decoder slow state |
| 4. Active context | The bounded working set for one operation, with verification flags | Typed `ContextPackage`; the Python consumer's span assembly |

The organ and the model's active context are separate systems on purpose. Increasing the model's window does not load the archive into it, and the archive can grow to hundreds of megabytes while the working set stays small.

### Measured performance (headline figures)

Measured on a bare-metal AMD Ryzen 7 5800X host: 8 cores / 16 threads, up to 4.85 GHz, 32 GB RAM, Linux 7.3.5-arch1-1 (x86_64), CPython 3.14.10. The figures use the processor only; no GPU runtime is linked. The second machine (Intel Core i5-4210U) and per-window tables are in [Inference tiers](https://rebar.emiliano-go.com/architecture/tiers/).

| Corpus | Rust ingest | Rust search | Python search |
|---|---|---|---|
| 11 MB | <!--m:retrieval.11mb.rust_ingest_s|unit-->0.16 s<!--/m--> | <!--m:retrieval.11mb.rust_search_us|unit-->307 µs<!--/m--> | <!--m:retrieval.11mb.python_search_us|unit-->38,952 µs<!--/m--> |
| 114 MB | <!--m:retrieval.114mb.rust_ingest_s|unit-->0.68 s<!--/m--> | about <!--m:retrieval.114mb.rust_search_ms|unit-->1.1 ms<!--/m--> | <!--m:retrieval.114mb.python_search_us|unit-->410,552 µs<!--/m--> |

These are recorded figures from the organ and decoder measurement tables; the source tables and the commits behind them are in [Organ retrieval](https://rebar.emiliano-go.com/architecture/organ-retrieval/) and [Inference tiers](https://rebar.emiliano-go.com/architecture/tiers/). Decoder repair decode at the trained 128-byte window records <!--m:decode.rust.full_tok_s|unit-->1,850.4 tok/s<!--/m--> on the AMD Ryzen 7 5800X (Rust backend, full window; <!--m:decode.rust.short_tok_s|unit-->2,201.8 tok/s<!--/m--> at a short window), measured 18/12/2026 by `tool_system/throughput_test.py`. The earlier 857 tok/s claim had no recorded run behind it and is withdrawn. Full tables and the Intel Core i5-4210U figures are in the [Tiers page](https://rebar.emiliano-go.com/architecture/tiers/).

---

## License

MIT

---

## Documentation hub

| Section | Description |
|---|---|
| [Overview](https://rebar.emiliano-go.com/) | Why rebar, quickstart, and a turn end to end |
| [Setup](https://rebar.emiliano-go.com/setup/) | Install rebar yourself, integrate a harness (dsh-rebar example), operate and configure it |
| [Architecture](https://rebar.emiliano-go.com/architecture/) | Layers, router, retrieval, decoder, memory, policy, training, limits |
| [Workflows](https://rebar.emiliano-go.com/workflows/) | Task guides and operations |
| [Reference](https://rebar.emiliano-go.com/reference/) | Tools, CLI, settings, environment variables, API, reasons, suites (generated from the code) |
| [Reports](https://rebar.emiliano-go.com/changelog/) | The commit history snapshot through 2026-12-14 |
| [Contributing](https://rebar.emiliano-go.com/contributing/) | Development setup, testing discipline, releasing |
