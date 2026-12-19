# Consumer and resolution

The consumer (`organ/consumer/`) turns retrieval into answers over documents. Its dispatcher (`consumer_extract.answer`) folds the question, classifies its shape, and runs at most one handler; outcomes include fall-through `None` to the caller, `conflict` results, answers with no span or with spans attached, and abstentions naming why. The record-tool turns (expenses, meetings, facts) run in the engine core instead; this page owns the document side and the cross-source resolution that runs before routing.

Paths beginning `tools/` below name modules in the rebar-mcp repository, which owns the tool implementations; this checkout holds the rules layer (`core_py/`) they call.

## Retrieval into the consumer

`ranked_spans(query, L, ctx, k=10)` is the only retrieval path: it calls the Rust organ through `ctx["rust"]`, scoped to `ctx["rust_doc_ids"]`, and re-wraps hits in the Python span shape (`### <filename> (text)` header plus stored text) so downstream body handling is unchanged. No Rust organ, or any Rust failure, means an empty result and then an abstention: there is no Python fallback index.

After retrieval, and only for the handlers that follow it in the dispatcher, two gates use the local stem vocabulary (`stemvocab(ctx)`, pre-populated from Rust `py_stems` at ingest and lazily recomputed from the corpus text when absent). The ident/doc/list/diagram short-circuits return before retrieval, and verify/choice return before these gates:

- **Stem presence.** Anchor stems must substantially exist in the archive: with no overlap, or with fewer than half the stems present, the turn abstains `subject not in archive: ...`. Half-stems-present proceeds; zero does not.
- **Join gate.** For multi-stem questions outside the exempt shapes (`diff`, `sum`, `verify`, `count`), `join_on_record` must find the stem combination on record together, in at least one span of the archive. Failure abstains `subject combination not on record: ...` instead of answering from whichever half matched; on failure the gate first retries with only the present stems (`join_on_record(present, ctx)`) before abstaining.

## The dispatcher

`answer(q, L, ctx)` folds whitespace and case, applies typo rewrites, and short-circuits in this order (each step may abstain or answer before retrieval ever runs):

1. **Arithmetic-only** questions abstain here: the archive quotes, it does not compute, and the serving engine's calculator tool owns pure arithmetic before the archive is consulted (`tools/calculator_cmd.py`; see [Pure arithmetic](#pure-arithmetic-the-calculator-computes-the-archive-refuses)). (Carrying operands does not by itself route to verify: the text still needs a verify marker (`supported`, `which of these`, `is it true`).)
2. **What-is with a bare number** resolves the number against the archive first (rule identifiers such as `H064` compare zero-padding-free, so `q12` and `q012` are the same subject).
3. **Ident and document shapes** (`doc`, `diagram`) answer from the defining section directly: the span whose heading defines the identifier outranks topical retrieval. `_answer_doc` prefers actual definitions (`def name(`, class headers) over usage sites, including the Rust `find_definition` lookup for underscored symbols and filename-topic reordering.
4. **Lists** (`_answer_list`) handle enumeration shapes before retrieval.
5. Retrieval (`k=20`), then by question type: `verify`, `choice` (temporal), `diff`, `date`, `money`, `count`, `sum`, `expire`, `name`, `whatis`; anything else abstains `unknown question type`.

Handlers worth naming individually:

- **Withheld-question and what-is machinery** (`consumer_answer.py`): renames, dispositions, and ask-backs when the defining section itself redirects; answers quote the section text, trimmed to a character budget (420 characters normally, 1400 at depth (character-counted keep-sentences, then capped/reformatted at 520 chars with meta bullets)), never a paraphrase.
- **Diagrams** return a diagram envelope (mermaid) rather than prose describing structure.
- **Choice (temporal).** `_answer_choice` collects dated candidate sections (`_section_date`, `_choice_candidates`) and answers over the dated set instead of blending conflicting dates.
- **Money, expire, name, date** read the value only from spans that also carry the anchor stems, so a number in an unrelated section of the same retrieved document is not evidence.

## Aggregates and their guards

Record-side aggregates (`handle_exec.py`, `aggregate_plan`) always compute money sum fields for queries, and report the aggregate kind on the result only when an aggregate was asked (`aggregate_plan` matched). Document-side aggregates (`_answer_sum`, `_answer_count`) compute over spans with two guards that exist because the failure mode is a confident wrong total:

- **All retrieved documents contribute**, not just the top-ranked: the second item can rank below the top 8, and summing the visible subset would understate the total while looking complete.
- **A one-item total is refused.** "In total" implies plurality; a single amount is more likely a missed document than a real total, and presenting a partial sum as the total is a confident, unverifiable wrong answer. The abstention says exactly that.
- Bare aggregates with no topic noun ("how much did everyone pay in total") take every amount in the retrieved spans as the subject.
- The answer lists its addends (`sum of 30 + 12`), so anyone can repeat the arithmetic; the `verify` endpoint recomputes it server-side.

Counts count mentions: sections whose stem set covers the topic stems, reported as `N mentions`, abstaining when no section carries the topic.

## Resolution before routing

Resolution runs in `handle()` (`core_py/handle_core.py`) in a fixed order, after the hostile screen and before clause splitting:

1. **Multihop sales walk** (`tools/learn_cmd.py:_multihop_answer`): questions shaped "the sales|revenue|turnover|income of X's provider" (an optional lead-in such as "give me" is allowed, and the bare `sales of X` form matches too) resolve as a facts graph walk. Possessive titles in facts (`Solar's provider is Solaris LTD`) are relation edges; plain titles are alias edges. Relation synonyms fold (`vendor`, `supplier`, `seller` all mean `provider`; `owner` means `parent`) both when stored and when asked. At most eight relations are walked; cycles abstain naming the cycle; a link recorded two ways abstains as ambiguous rather than coin flipping. File evidence merges into the same edge list through the unified source reader (`tools/multisource.scan`: CSV, JSON, Markdown, text, PDF, SQLite under the documents tree), so a fact and a file disagreeing is ambiguous, and sales rows from files sum alongside invoice records with per-source counts and citations in the rationale. An untaught final entity can still resolve by name similarity (distinctive token prefix or one/two-slip match, corporate suffixes ignored, unique best candidate required; ties abstain naming the rivals), and inferred hops are labelled `inferred` in the rationale, never recorded as facts. The final sum matches invoice records naming the resolved entity in any string field, and the rationale states how many records summed to what, per source.
2. **General context resolution** (`_resolve_context`, only with `REBAR_RESOLVE=1`): expands aliases and possessive chains (provider/owner/parent/supplier relations and provider-of only) from the facts store, then record vocabulary (battery-template words plus expenses/shopping/invoices values), before routing. Steps are named (`fact: Solar -> Solaris LTD`) and attached to the result as `resolved` plus a note. **Teaching turns are never rewritten**: a turn starting with remember/note/save stores the user's own words, or every later lookup keyed on the alias as taught would break. Unresolved aliases stay untouched; nothing is invented.
3. **Clause splitting**, then routing per clause (see [Router](router.md)).

Corrections cross this machinery visibly: when the owner has corrected where a question belongs, the answer carries `corrected_tool` and a note saying which lesson it is going by, even on paths that never reach the router.
## Reference: dispatcher flowchart

```text
answer(q, L, ctx)
  fold whitespace/case, typo rewrites
  arithmetic-only?            -> abstain (the calculator owns it upstream)
  whatis + bare number?       -> resolve number first (may abstain)
  ident/doc/diagram shape?    -> _answer_ident (defining section wins)
  doc shape?                  -> _answer_doc (definitions over usages)
  list shape?                 -> _answer_list
  diagram shape?              -> _answer_diagram (envelope, not prose)
  spans = ranked_spans(k=20); empty -> abstain "no document retrieved"
  verify / choice             -> specialised handlers over spans
  stem gate: present*2 >= stems (or in exempt shapes) else abstain
  join gate (multi-stem, non-exempt): on record together? else abstain
  by qtype: diff | date | money | count | sum | expire | name | whatis
  otherwise                   -> abstain "unknown question type"
```

## Question shapes in priority order (`qtype`)

Order is load-bearing: a "when" question owns its interrogative before money can claim it, and definition lookup is deliberately last.

| # | Shape | Trigger (paraphrased from `rebar_lang` phrase sets) | Handler |
|---|---|---|---|
| 1 | `doc` | named-document phrasing | ident flow, then `_answer_doc` |
| 2 | `verify` | "is it true that..." | `_answer_verify` (recompute + compare) |
| 3 | `diff` | difference phrasing | `_answer_diff` |
| 4 | `expire` | expiry phrasing | `_answer_expire` |
| 5 | `count` | "how many times", "number of times", "how often", "mentions of" | `_answer_count` |
| 6 | `choice` | first/earliest/latest/... plus leading which/what | `_answer_choice` (dated candidates) |
| 7 | `date` | date interrogatives ("when...") | `_answer_date` |
| 8 | `sum` / `money` | money phrasing; sum when a total word is present | `_answer_sum` / `_answer_money` |
| 9 | `name` | name interrogatives | `_answer_name` |
| 10 | `date` again | weaker date phrasing | `_answer_date` |
| 11 | `diagram` | diagram noun ("architecture") anywhere | `_answer_diagram` |
| 12 | `whatis` | what/who is/are patterns | `_answer_whatis` |
| 13 | `diagram` late | draw/sketch verbs | `_answer_diagram` |
| fallback | `unknown` | nothing matched | abstain `unknown question type` |

Ident questions (`H064`, rule ids) bypass qtype order for `doc`/`diagram`: the span whose heading defines the ident outranks topical retrieval, so "H064 architecture" answers from H064's own page instead of the system architecture page that matches the topic word alone. Ident comparison is zero-padding-free.

## Reference: the sum guard as code

```python
# organ/consumer/consumer_answer.py:_answer_sum (trimmed)
for tx, hdr in spans:  # ALL retrieved docs: the second item can rank below the top 8
    pos = anchor_positions(tx, stems)
    if not pos:
        continue
    moneys.update(int(m.replace(",", "")) for m in near(tx, MONEY, pos))
if not moneys:
    return ("abstain", "no amounts found near the topic", None)
uq = sorted(moneys)
# 'in total' implies plurality: a one-item total is more likely a missed
# document than a real total... Refuse instead.
if len(uq) == 1:
    return ("abstain", "only one item found for a total; aggregation may be incomplete", None)
return ("answer", "%d dollars (sum of %s)" % (sum(uq), " + ".join(str(x) for x in uq)), spans)
```

## Resolution rationale, as emitted

Multihop answers carry every hop as a rationale string citing its record; these are the actual formats (`tools/learn_cmd.py`):

```text
Solar's provider is Solaris LTD (your record: 'Solar's provider')
inferred: Solar ≈ Solaris LTD (name similarity; no taught record)
Helios Energy: 2 record(s) for Helios Energy, summed = 4200
invoices for Helios Energy: 3 record(s) in your files, summed = 4200
```

Abstention steps are equally explicit: `Solar matches several names: ...`, `no record of Solar's provider`, `the reference chain cycles at ...`, `Solar's provider is recorded two ways: ...`. General resolution (`REBAR_RESOLVE=1`) attaches steps in the same spirit (`fact: Solar -> Solaris LTD`, then `fact: Solaris LTD provider -> Helios Energy`) and surfaces them on the result as `resolved` plus a `note`, so a caller can audit what was rewritten before routing ever saw it.
## The remaining handlers, concretely

- **Verify** checks each claim as a verbatim substring of the retrieved spans and answers only when exactly one is supported (details below); the HTTP `/v1/rebar/verify` endpoint separately recomputes a receipt's arithmetic for answers produced elsewhere. A claim the spans do not support verbatim abstains rather than siding with the earlier answer.
- **Expire** parses a stated duration near the anchors (`valid for 2 years` from a stated date yields the expiry date; an explicit expiry date pattern is the fallback when the duration and date are not both present), abstaining when neither exists in an anchored span. It is the only handler that manufactures a date by arithmetic, and the answer is only the computed date.
- **Name** answers identity questions from the anchored spans (`what is the name of my vet` stays a name question even though it contains "what is"; qtype order protects it from the what-is handler).
- **What-is machinery** handles renames, dispositions, and ask-backs before quoting: a section that says an entity was renamed or disposed answers with that fact and the successor, not with a stale definition. Quoted text is trimmed by a character budget (420 characters at normal depth, 1400 at depth; character-counted keep-sentences, then capped/reformatted at 520 chars with meta bullets) at sentence boundaries (`_sentences`, `ident_sentence`), so the citation width is a policy, not a truncation accident.
- **Money** (non-sum) answers the single amount near the anchors; plurality is forced into the sum shape with its one-item refusal.
- **Date** answers the anchored date (first dated span carrying the stems), with `when` questions protected from money rerouting by qtype priority.

## Localization is a setting, not a branch

Question-shape phrases come from a language module (`rebar_lang`, selected by `REBAR_LANG`), while the shapes and their priority order are fixed in code. That split is deliberate: an install speaks one language (English command templates are the trained surface for the decoder; other languages work at the byte level for retrieval and rules but are not trained for repair), and no answer path knows which language it is serving. Adding a language means adding phrase sets, not touching handlers.

## Worked examples

**Refused total.** "How much did I pay the dentist in total?" retrieves two notes, but only one carries a money amount near the anchor stems. `_answer_sum` finds one distinct amount and abstains: `only one item found for a total; aggregation may be incomplete`. The refusal is the correct behaviour: presenting a partial sum as the total would be a confident, unverifiable wrong answer, and the missing second note is a retrieval fact the user can act on (file the other note, in scope terms).

**Defining section wins.** "H064 architecture" classifies as `doc`, so `_answer_ident` runs before topical retrieval and answers from H064's own section. Without the short-circuit, the topic word `architecture` would retrieve the system architecture page and outrank the rule's own text.

**Bare aggregate.** "How much did everyone pay in total?" has no topic noun by construction, so every amount in the retrieved spans is the subject (the one-item plurality guard still applies). The answer lists its addends, so the total can be rechecked by eye.
## Verify, diff, and choice handlers in detail

**Verify** (`_answer_verify`): the claim is the text after the first colon, with a leading "is it true (that)" stripped as question syntax (measured: four repo verifies matched nothing while their claims sat verbatim in the files). Claims split on `, or` / ` or`; support is a **verbatim substring** test against the whitespace-normalized concatenation of retrieved spans. Exactly one supported claim answers with that claim text; both supported returns the distinct `conflict` outcome (`both supported`, first two spans); none abstains `neither claim found verbatim`. Verbatim is the point: paraphrase support would make the check circular.

**Diff** (`_answer_diff`): needs two anchored candidate sections. If the fused top-k holds fewer than two (a version pair can fall outside it purely by tile-boundary dilution, both versions in one tile ranked by their neighbours), the handler widens to the whole archive (`ctx["spans"]` ranges over `ctx["doc"]`) before giving up. Version order is **document position**, never retrieval rank: the earlier occurrence in the document is read as the earlier version. Numbers are compared pairwise; unequal number counts abstain `versions differ in shape (N vs M numbers)` with the first span attached as evidence, and zero numbers abstains `no numbers to compare`.

**Choice** (`_answer_choice` over `_choice_candidates` and `_section_date`): candidates are extracted in order: quoted strings (2 to 60 chars), capitalized name runs, and only if fewer than two result, the last content-word run on each side of an `or` ("the bike or the car?"). Section dates parse from the first three lines only: ISO `YYYY-MM-DD` or `DD/MM/YYYY` (two-digit years are read as 2000s), with an optional `HH:MM` time. The handler answers over the dated candidate set (earliest/latest/first as asked) rather than blending.

## The consumer context contract

Handlers receive one `ctx` dict assembled at ingest. Keys the handlers actually read:

| Key | Contents |
|---|---|
| `rust` | The `RustOrgan` over the persistent archive (or `None`, which forces abstention on retrieval paths). |
| `rust_doc_ids` | Document ids this consumer instance may cite (the hard scope). |
| `rust_filemap` | Archive doc id to display filename, for span headers. |
| `doc` | The joined corpus bytes (latin-1 decoded on use) that `spans` ranges index into; used by diff widening. |
| `spans` | `(start, end, header)` ranges into `doc` for the local span tables. |
| `_stemvocab` | Archive stem set pre-populated from Rust `py_stems` at ingest (the stem-presence gate). |
| `_spanstems` | Per-span stem cache, filled lazily by `spanstems(ctx)`. |
| `sections` | Section list when the caller provides one (tests and benches). |

`ranked_spans` re-wraps each Rust hit as `("### <filename> (text)\n<stored text>", <filename>)`, preserving the header-line convention the older body parsing (`body_of`, `_file_header`, `_whatis_section`) still expects. The Rust hit text is truncated at 2000 characters by the daemon JSON layer (`truncated` flag), which is why exact-span work goes through `fetch`/`sections` instead of search payloads when the full section matters.
## Handler details: verify, diff, date, money, name

**Verify** (`_answer_verify`): the claim text is everything after the first colon (or the whole question), with a leading "is it true (that)" stripped as question syntax. Claims split on `, or` / ` or`. Support is a **verbatim substring** test: the whitespace-normalized claim must appear in the whitespace-normalized concatenation of retrieved span texts. One supported claim answers with the claim and the first span; both supported is the distinct `conflict` outcome carrying the first two spans; none abstains `neither claim found verbatim`. There is no fuzzy support tier, by design: a paraphrase match would make the checker circular.

**Diff** (`_answer_diff`): requires at least two anchored candidate sections. If the fused top-k holds fewer than two (a version pair can fall outside it purely by tile-boundary dilution, both versions inside one tile ranked by their neighbours), the handler widens to the whole archive by scanning `ctx["spans"]` ranges over `ctx["doc"]` for anchored sections not already collected. Version order is **document byte position**, never retrieval rank: the earlier occurrence in the document is the earlier version (unknown offsets sort first and are harmless when both are unknown). Numbers are then compared pairwise (`numbers_in` over `body_of`): zero numbers abstains `no numbers to compare`, unequal counts abstain `versions differ in shape (N vs M numbers)` with the first span attached, otherwise the changed numbers are reported in order.

**Date** (`_answer_date`): scans the first six spans, anchors only, and prefers a full `dd/mm/yy` token at radius 140 from an anchor; the bare-year fallback (`YEARCTX`) demands radius 90 because years are ambient in prose (copyright pages, prefaces) while a full date is a self-contained token. Measured trap recorded in the code: at radius 140 a year fallback once answered a neighbouring sentence's year (`constant can reach 1823` answered with the previous sentence's 1987). Hits dedup and sort; times attach from `near(..., TIME, ...)`.

**Money** (`_answer_money`): the first anchored span with money near its anchors answers, but only when exactly one distinct amount is present near the anchor; several amounts in one span abstain `several amounts in <header>` with that span attached as evidence, and no anchored amount abstains `no money near anchor`. Plurality questions go to `sum` instead (qtype decides), where the one-item refusal applies.

**Name** (`_answer_name`): first `NAME` regex match in the first anchored span, else `no name stated for the anchor`. **Expire** parses a duration near anchors plus a stated date (or an explicit expiry-date pattern) and does the one sanctioned piece of date arithmetic in the consumer, showing both inputs.

## Question folding and typo rewrites

Before qtype classification, `answer()` folds the question to ASCII (`_fold`: NFKD decomposition with combining marks dropped) and applies a word-level typo map (`TYPO_Q`) plus a rule-id compaction (`H 064` to `H064`). The fold exists because Spanish questions arrive with accents in any mix (`qué es una derivada`): triggers and stems are ASCII byte patterns, and without folding `qué` tokenizes to the junk stem `qu`. Folding the question side also matches the document side, because the archive is latin-1 bytes where an accented word already splits into ASCII runs. Folding is question-side only; stored bytes are never rewritten.

## Lazy documents (`VirtualDoc`)

The consumer's in-memory document view is lazy: `organ/consumer/rust_organ.py:VirtualDoc` wraps organ section chunks and materializes bytes on demand. It implements the sequence/bytes surface the handlers expect (`find`, `index`, `count`, `__contains__`, slicing, `decode`) by fetching chunk bytes from the archive as ranges are touched, so `ctx["doc"]` behaves like the whole corpus in memory while only touched ranges cross the daemon. Offset-based widening (diff) and latin-1 decoding in handlers work unchanged over this view; what changed is only where bytes come from, not what any handler sees.

## List questions

`_answer_list`/`q_list` parse enumeration shapes into `(family_letter, subject, explain, count)`: list questions render as lists (thing first, day as a day), a depth follow-up on a list forces the explained form, and count-shaped lists report the count alongside. The family letter selects the rendering shape; subject extraction reuses the anchor-stem machinery, so list answers obey the same stem-presence gate as other handlers. Superlative shapes speak the aggregate the question asked for (extreme instead of sum where asked), with a named refusal when the shape is unsupported, rather than a silently different statistic.
## Verify, diff, date, money, name: the fine print

**Verify** (`_answer_verify`): the claim is the text after the first colon, with a leading "is it true (that)" stripped as question syntax (measured: four repo verifies matched nothing while their claims sat verbatim in the files). Claims split on `, or` / ` or`. Support is a **verbatim substring** test against the whitespace-normalized concatenation of retrieved spans. One supported claim answers with the claim text and the first span; both supported returns the distinct `conflict` outcome (`both supported`, first two spans); none abstains `neither claim found verbatim`. There is no fuzzy tier: paraphrase support would make the checker circular.

**Diff** (`_answer_diff`): needs two anchored candidates. If the fused top-k holds fewer than two (a version pair can fall outside it purely by tile-boundary dilution, both versions in one tile ranked by their neighbours), it widens to the whole archive by scanning `ctx["spans"]` ranges over `ctx["doc"]` for anchored sections not already collected, deduplicated on the first 64 bytes. Version order is **document byte position**, never retrieval rank: the earlier occurrence in the document is the earlier version (both-unknown offsets sort first and harmlessly skip the swap). Numbers from `numbers_in(body_of(...))` must exist in both and match in count, else abstentions `no numbers to compare` / `versions differ in shape (N vs M numbers)` (the latter attaches the first span as evidence). Changed numbers are then reported pairwise in order.

**Date** (`_answer_date`): scans at most the first six spans, anchors only. A full `dd/mm/yy` token matches at radius 140 from an anchor (`closest(body, DATE, pos)`); the bare-year fallback (`YEARCTX`) demands radius 90, because years are ambient in prose while a full date is a self-contained token. The measured trap is recorded in the code: at radius 140 a year fallback once answered the previous sentence's year (1987) for a text whose own number was 1823. Distinct dates dedup and sort; a time near the anchor attaches when present.

**Money** (`_answer_money`): first anchored span (of the first six) with money near its anchors answers, but only with exactly one distinct amount; several amounts abstain `several amounts in <header>` with the span attached, none abstains `no money near anchor`. Plurality phrasing routes to `sum` instead (qtype), where the one-item refusal applies.

**Name** (`_answer_name`): first `NAME` pattern match in the first anchored span, else `no name stated for the anchor`. **Expire** (`_answer_expire`): a duration pattern near the anchors plus a stated date yields the computed expiry; a duration plus the first DATE in an anchored span wins first, an explicit expiry pattern is the fallback, and the answer is only the computed date; neither abstains `no start date or stated expiry found`. It is the only handler that manufactures a date by arithmetic, and the answer is only the computed date.

## List questions in detail

`_answer_list` parses via `q_list` into `(letter, subject, explain, count)`; a depth follow-up forces the explained form and clears count. It scans `ctx["spans"]` lines for definition headings matching `^#{1,6}\\s+([A-Z]\\d{1,4})\\s*[:\\-]?\\s*(.+)$`, skipping: bare anchor stubs (empty title after stripping `{#id}`), discussion headings whose title starts with "and/or/vs/why" (they talk about ids, they do not define them), file-header lines, and ids not starting with the requested series letter. Results sort by `(letter, numeric part)`. Rendering caps at 60 plain items or 30 explained items (each explained item gets its definition paragraph via `_explain_prose`), then `...and N more`, plus a `defined in <files>` footer naming at most six source files. Count-only asks answer with just the head line (`<letter>-series <noun> (N defined)`). No matches abstain `no <letter>-series ids are defined in the archive`.

## Folding and typo rewrites before classification

`answer()` normalizes the question before `qtype` runs: whitespace collapse, `_fold` (NFKD ASCII fold, combining marks dropped), rule-id compaction (`H 064` to `H064` via the capital-letter/digits pattern), and per-word typo rewrites (`TYPO_Q`). The fold exists because Spanish questions arrive with accents in any mix (`qué es una derivada`): triggers and stems are ASCII byte patterns, and without folding `qué` tokenizes to the junk stem `qu`. Folding the question side also matches the doc side, because the archive is latin-1 bytes where an accented word already splits into ASCII runs (`función` becomes `funcion` + `n`). Folding is question-side only; stored bytes are never rewritten, and quoted citations keep original bytes.

## Arithmetic-only questions

A question that is only arithmetic (`_arith_only`) abstains with `arithmetic is not something the archive can do; it needs a calculator tool`, before retrieval. In a serving turn the engine's calculator answers it first (`tools/calculator_cmd.py`), so this abstention is the archive's own last word, not the user's. The shape matters: with operands stated ("is 2+2=4 in the notes" style claims route to `verify`), the archive is the right place to check; pure computation is routed to tools, and the abstention says so instead of retrieving passages about numbers and guessing.
## What-is machinery: definitions, mentions, and history

`_answer_whatis` splits the question into idents (tokens containing a digit) and content stems. With idents present, each is widened only to its `zfill(3)`, `zfill(2)`, and zero-stripped forms (`h59` and `h059` are one subject, and `h0059` widens to `h59` as well, since the padded and stripped forms are all tried). Candidates rank in a strict evidence order, document order breaking ties:

1. **Strong heading**: a heading line naming the term with title text beyond the id (`title_beyond`). This is a definition.
2. **Bare heading**: a heading naming the term with nothing beyond it (a stub; weaker, still structural).
3. **Prose sentence**: a complete sentence naming the term (`ident_sentence`). Tables, comments, code, and "see" stubs never define anything: a term that lives only in a weights-table row is a mention, not a definition.

Changelog spans are excluded from the prose-sentence fallback (a changelog is a temporal record), although a changelog heading naming the term can still win as a strong or bare heading during the scan: ("R087 read a host list only, so ... never was"), and citing it for what a thing **is** misdates the statement. Changelog sentences are kept separately and answered as framed history when nothing defines the term. Without idents, what-is falls back to stem evidence over the retrieved spans with the same strong-to-prose ordering. Renames and dispositions are handled before quoting (a section that redirects answers with the redirect), and quoted prose is trimmed at sentence boundaries to a character budget (420 characters at normal depth, 1400 at depth), the citation width is policy, not truncation.

## Diagram answers: structure only, or refusal

`diagram_answer` (`consumer_arch.py`) builds a mermaid picture **only** from structure the archive shows, and refuses otherwise; it never invents a picture:

| Asked for | Built from | Refusal when |
|---|---|---|
| Steps/process | Ordered steps in retrieved spans, as a flowchart | No ordered steps attested |
| Mapping/relations | Explicit mapping pairs in spans, as edges | No explicit pairs |
| Timeline | Dated events, in date order | The user named a timeline and no dated events attest |
| Architecture/blueprint | One graph composed from component relations scattered across **all** files (`_arch_answer`) | No component relations found |

Attestation is topic-based, not question-based: retrieved spans only count when the topic's stems actually occur in them (the same attestation the date branch uses). The recorded failure this prevents: "diagram the teapot" happily drew the delivery dates of whatever BM25 returned first, because retrieval alone was treated as relevance. Topic stems come from the question minus filler/structure words, so "diagram the delivery timeline" attests on `delivery` even though the question-side anchor extraction treats it as structure.

## Process explanations: steps plus a diagram

A question shaped "how does X work", "explain the login flow", "walk me through
the dispatcher" or "what happens when a job fails" is classified `process`
before the definition lookup. `process_answer` (`consumer_process.py`) retrieves
the spans for the subject, keeps only spans that attest the topic's stems, and
reads one span at a time for ordered steps, messages, state transitions or dated
events. With enough structure it answers as a short walk-through plus a
validated Mermaid diagram, citing the source. With too little - a simple
definition, an unattested subject - it returns `None` and the ordinary what-is
path answers, so a picture is never forced onto a one-line answer. The diagram
families, the usefulness gate and the measured quality are in
[Diagrams in explanations](diagrams.md).

## List answers in detail

`_answer_list` parses the question with `q_list` into `(letter, subject, explain, count)`. A depth follow-up on a list forces the explained form and clears count. It scans `ctx["spans"]` lines for definition headings matching `^#{1,6}\\s+([A-Z]\\d{1,4})\\s*[:\\-]?\\s*(.+)$`, skipping bare anchor stubs (title empty after stripping `{#id}` markers, because a stub points at the definition elsewhere), discussion headings whose titles start with "and/or/vs/why" (they talk about ids, they do not define them), file-header lines, and ids not starting with the requested series letter. Results sort by `(letter, numeric part)`. Rendering: count-only asks answer with just the head line (`<letter>-series <noun> (N defined)`); plain lists cap at 60 items (`- **R001**: title`), explained lists at 30 (each with its definition paragraph via `_explain_prose`), then `...and N more`, plus a footer naming at most six source files (`defined in ...`) when the ids span files. No matches abstain `no <letter>-series ids are defined in the archive`.
## What-is fallbacks: disposition, history, mentions

When no definition page exists for the subject, `_answer_whatis` does not stop at empty-handed: it answers from whatever the archive does record, in this order:

1. **Disposition.** `disposition_answer` looks for a rename row in an Old-to-New mapping table or a prose disposition sentence ("removed", "retired", "reserved"...). A disposition answers directly; when it names a successor that is itself defined (`defined_in`), the answer appends a follow-up offer (`Want to know about **<successor>**?`).
2. **Framed history.** When mentions exist only in a changelog, the answer is framed as history, not definition: `<idents> is not defined in the archive. *<file>* records: <sentence>`, citing the changelog sentence that was kept aside during the scan (changelog sentences are collected separately precisely so they can serve here without ever being cited as definitions).
3. **Mention abstention.** Otherwise: `<idents> is mentioned (<first three files>) but never defined in the archive`.
4. **Absence.** No mentions at all: `subject not in archive: <idents>`.

When a definition **is** found, the answer is multi-source by construction: the primary section's prose (trimmed at sentence boundaries, 420 characters at normal depth / 1400 at depth), then up to two (four at depth) explanatory sentences from **other** files mentioning the term, each cited (`- From *<file>*: <sentence>`), excluding changelog files (temporal records, not definitions; citing one for what a thing is misdates the statement), excluding fragments and id-lists (`extra_ok` rejects sentences that cite nothing), and deduplicated on the first 40 characters against both the primary paragraph and already-collected extras. Finally, if the defining heading is a `#` heading, the handler counts capital-letter identifiers (`[A-Z]\\d+`, lowercase `v1` excluded as a version token) in the defining section and appends an ask-back to the most frequent one **only when that term is itself defined somewhere** (`defined_in`), so follow-ups never dead-end at stubs.

Without idents (word anchors only), a later heading anchor replaces an earlier prose pick (never the reverse); when none of the first six spans carries an anchor, the scan widens to all spans, TOC lines never win while a prose anchor exists (a TOC pick is kept only as a fallback), and the answer comes from `best_line` around the anchor position.

## Diagram composition rules (`_arch_answer`)

Architecture questions compose one graph from component relations stated across **all** files, not one retrieved span: edges are extracted per span (`_arch_span_edges`), deduplicated on `(source, verb, target)` lowercased, with the set of files each edge was seen in recorded. Only code-named components with enough evidenced relations become blocks; prose nouns stay leaves inside them. The rendering is per-component first, then the big picture as a composition of blocks; a sparse archive (too few evidenced relations) falls back to the flat picture instead of inventing block structure. Naming a component in the question narrows the graph to its one-hop neighbourhood. Every edge is a real cited sentence; the diagram handler's founding rule is that no structure means refusal, never an invented picture (the topic-attestation gate in [diagram answers](#diagram-answers-structure-only-or-refusal) applies before any of this composing starts).
## Dispositions: what the archive says happened to a term

`disposition_answer(d, ctx, want, idents)` runs when no definition page exists. It scans every `ctx["spans"]` range for two evidence shapes, in document order:

- **Rename rows.** Table lines that `want` matches are read through `_table_roles`/`_row_cells`: a cell matching the term in an `old`-role column whose next cell sits in a `new`-role column answers `<idents> has no definition page in the archive - it was renamed to <new>.`; the mirror case (term in the `new` column, previous cell `old`) answers `it is the new id for <old>.` The returned span plus the successor ident drive the follow-up offer in `_answer_whatis`.
- **Disposition sentences.** Other lines are cleaned with `md_clean`, skipping file headers and lines starting `see ` (stubs point elsewhere and say nothing about the term), then split into sentences; a sentence naming the term and matching a disposition verb (removed, retired, reserved, skipped, replaced, deprecated, and family) answers `<idents> has no definition page in the archive - <sentence>`.

Returns are `(value, span, cta_ident)` triples; `None` means the archive genuinely says nothing, and `_answer_whatis` falls through to framed history (changelog sentences kept aside during the definition scan) and then to the mention/absence abstentions. The point of the ordering: a rename is a stronger claim than a mention, and a disposition sentence is stronger than a changelog trace, so the handler never upgrades weak evidence into a definition-shaped answer.

## ident_sentence: what counts as a prose definition

`ident_sentence(tx, want)` returns the first **complete prose sentence** naming any variant of the term, with a strict exclusion list learned from false positives: fenced code blocks are skipped entirely (fence toggling per line); heading, table, and HTML-comment lines are skipped; lines containing characters at or above U+2000 (emoji and symbol/dingbat runs) are skipped; file-header lines and `see ` stubs are skipped; and a line carrying more than two rule-id patterns in its first 60 characters is treated as an index, not prose (citing a table row as a definition answers with the wrong artifact). Bullets are their own paragraph (checked immediately, with wrapped-bullet continuations skipped as fragments), while plain paragraph lines accumulate and flush on a blank line or at end of text; a wrapped continuation joins only when the previous line lacks terminal punctuation: a sentence wrapped across lines ("...reads history and" / "keeps the count") is kept whole, because citing a fragment as the definition would misstate it. `md_prose` cleans each line for display (headings/links/anchors/comments neutralized) while preserving inline code spans and emphasis, on the stated grounds that code is meaning: stripping it turns code into broken prose.

## Diagram composition (`_arch_answer`)

Architecture/blueprint questions compose edges from **all** files' spans (`ctx["spans"]`), deduplicated on `(source.lower(), verb, target.lower())` with the set of files each edge was seen in (`hdrs`). Only code-named components with enough evidenced relations become blocks; prose nouns stay leaves inside the blocks that mention them. Rendering is per-component first, then the big picture as a composition of blocks. A sparse archive falls back to the flat picture rather than inventing block structure, and naming a component in the question narrows the output to that component's one-hop neighbourhood. Every edge is a real cited sentence; the topic-attestation gate described in [diagram answers](#diagram-answers-structure-only-or-refusal) runs before composition, so a diagram is only ever drawn about what was asked.
## Harness-provided sources in resolution

Resolution consumes three evidence universes, merged into one edge list per question (`tools/learn_cmd.py:_multihop_answer`): taught facts (possessive titles as relation edges, plain titles as alias edges), invoice records (the final sum), and file/database evidence from `tools/multisource.scan(data_dir, databases)`, where `databases` is the controller's own `DatabaseLayer` (`getattr(self, "databases", None)` at the call site). That last parameter is the harness seam: whoever embeds or configures the controller decides which databases exist as descriptors; resolution only reads them.

Descriptor normalization (`multisource._db_entries`) accepts a DatabaseLayer-like object (its `.dbs` manifest dict of `{name: {"path": ...}}`), a plain `{name: path-or-spec}` dict, or pairs/dicts/paths in an iterable, always absolutized. The scan then reads documents-tree files first (sorted walk, extensions `.csv .json .md .markdown .txt .rst .pdf .db .sqlite .sqlite3`, caps of 200 files, 5 MB per file, 10,000 rows per table for CSV/JSON/SQLite readers (text/PDF rows have no row cap; filenames sort per directory, directories walk in OS order)), recording each file's realpath; harness databases are read afterwards as SQLite rows under their label and skipped when their realpath was already scanned as a file, so pointing the harness at a database that also lives in the documents tree never double-reads or double-sums it.

Extraction is classification, not inference. Structured rows (CSV/JSON/SQLite/Markdown tables) map columns by header role (entity/relation/money column name sets in `multisource.py`); a row with an entity column and relation columns emits one edge per relation column present, cited as `<cite> row: <entity> | <relation>=<value>`, and a row with entity plus money columns emits a priced sales entry carrying every string value in the row as its texts. Prose contributes only two line shapes: explicit relations (`X's provider is Y`, `X provider: Y`) and explicit priced lines (`X sales was 70`). Names for similarity resolution come from the same entity/relation columns plus prose relation endpoints.

Merging rules at the walk: file/database edges append into the same per-`(entity, relation)` candidate lists as fact edges, so a disagreement between a taught fact and a file does not resolve by source prestige; two distinct values for one hop abstain as ambiguous, naming both. Sales from files sum alongside invoice records, grouped by citation in the rationale (a sale duplicated across two sources shows in both counts, visible rather than silently merged or dropped). The final entity's invoice match is by substring over every string field of the record, and the rationale states the count, so a stray mention inflating a sum is visible in the answer's own accounting.
## Resolution ordering exceptions and correction visibility

The resolution order in `handle()` has four exceptions worth knowing. First, the hostile screen is skipped while a write is pending, so a hijacked confirm still reports its drop instead of a screen refusal. Second, a multihop hit suppresses general context resolution for that turn (the walk already paid for its hops). Third, multihop runs twice on the compound path: once on the whole text before splitting, then again on the single clause when the split produced one clause and the first attempt missed. Fourth, on the multi-clause early return the attached resolution steps are dropped, so `resolved` notes only appear on single-turn results. The correction annotation has the same shape: multi-clause top-level returns and early hostile returns bypass it, so `corrected_tool` appears on ordinary single turns (including possessive turns answered from facts before routing) but not on those two early exits. Conflict outcomes are also first-class results, not abstentions: verify returns `conflict` when both claims are supported, date and choice handlers return conflict when distinct values disagree, and stemless handler calls abstain `no anchor term` before touching spans.
## Pure arithmetic: the calculator computes, the archive refuses

The archive has no math mode and no expression evaluator, so pure arithmetic questions are refused there by construction, and the refusal is a measured behaviour, not a missing feature. The serving engine does have a calculator (`tools/calculator_cmd.py`, a `CalculatorMixin` on `ToolCtl`, routed in `_handle_early` before the docs, record and database owners; an explicit web request still wins): the owner asked for plain arithmetic to be answered, and no retrieval owner can compute.

`_arith_only(q)` (`organ/consumer/consumer_text.py`) is true when the folded question contains at least one operator word from `_ARITH_OP` (`plus`, `minus`, `times`, `multiplied`, `divided`, `over`, `squared`, `cubed`, `mas`, `menos`), at least one digit token, and every token is a digit, an operator, or question grammar (`STOPQ`/`STRIP`). The dispatcher checks it first and abstains: "arithmetic is not something the archive can do; it needs a calculator tool". The docstring records the measurement behind it (06/12/26, on the math books): the what-is path once answered "what is 17 plus 26" by quoting "Gaussian elimination plus back-substitution", a coincidental quote, which is fabrication wearing retrieval's clothes. Refusing costs one abstention; quoting costs trust. The calculator is what makes the refusal a boundary rather than a gap: it normalises words and symbols ("17 plus 26" and "17 + 26" are one string), parses with `ast`, and walks only numeric nodes - no names, calls or attributes - with the exponent bounded at 100 and results bounded at 200 digits, so typed text can never execute or ask for unbounded work. A malformed expression, a division by zero or a bound hit refuses as `bad_expression` with the reason named.

Arithmetic rebar **does** own, deterministically and over named evidence:

| Shape | Where it runs | Guard |
|---|---|---|
| Plain arithmetic | `tools/calculator_cmd.py` (`CalculatorMixin._calculator_command`, `calculation`) | `ast` whitelist of numeric nodes only (never `eval`); exponent <= 100; result <= 200 digits; division by zero named; malformed input refuses `bad_expression` |
| Record money aggregates | Engine (`aggregate_plan` in `core_py/shared_words.py`, re-exported by `core_py/shared.py`; `group_rows` in `core_py/shared.py`: “the grouping is the question's, the arithmetic is the engine's”, each group carrying its record count) | Sums always computed for money queries; totals refuse on incomplete populations at the consumer layer. |
| Database aggregates | `DatabaseLayer.ask` (`_ask_total`, `_ask_compare`, `_ask_growth`, `_ask_single` over manifest-declared dimension/measure/date roles) | Read-only connections, bound parameters, write verbs refused pre-parse. |
| Document sums/counts | `_answer_sum`, `_answer_count` over retrieved spans | Amounts only near anchors; one-item totals refused; addends listed. |
| Expiry dates | `_answer_expire` | Duration near anchors plus a stated date; the answer is the computed date. |
| Receipt verification | `tool_system/verify.py` (shapes `sum`, `count`, `min`, `max`, `group`; money tolerance 0.005) | Repeats the arithmetic from the rows the answer carries, sharing no code with the answer path; a receipt it cannot repeat is reported unverified, never fine. Exposed at `POST /v1/rebar/verify`. |

So the split is ownership, not capability: expressions belong to the calculator tool (`tools/calculator_cmd.py`), figures over your records belong to the engine, and every figure stated can be rechecked from its rows by a stranger. Currency conversion stays a separate owner with its own dated rate table: the calculator does arithmetic on numbers and never invents a currency.
## Business arithmetic (`calc/`) and proofs (`rebar-math`): the ownership split

The consumer refuses pure arithmetic because quotations are not computations. The computations those questions need live in two places outside the serving turn path, and the boundary is documented in both repositories:

| Answer shape | Owner | Mechanism |
|---|---|---|
| A number over a table (roi, margin, profit, revenue, expenses, roas) | `calc/` in this repository | Question read into a written-down catalogue (roi, margin, markup, profit, revenue, expenses, roas, break-even roas, expense ratio, share, growth, conversion, cost per lead, CAC, active customers, purchase frequency, median/percentile, cumulative, churn/retention/GRR/NRR, LTV/payback/LTV:CAC, GMROI/turnover/DIO, sell-through/UPT/net price, win rate, NPS, target achievement, burn, runway); headers matched by normalized role words; exact decimal; ratio-of-sums; inclusive windows echoed in the answer; unknown words refused by name; malformed cells refused by row and role, never a traceback. |
| A figure over records/databases/documents | Engine aggregates (above) | Sums/counts/groups over named rows, rechecked by `verify.py` receipts. |
| A proof that one tactic closes | `rebar-math` search leaf | Tactic ladder rung, oracle-checked. |
| A multi-step proof under search | `rebar-math` | Ladder, then retrieved-name templates, then library search, all Lean-judged. |

`calc/` itself is a CLI and importable library over loose CSV files (`python3 calc/business.py --table ... --ask ...`, `--dir` for multi-table questions via `calc/sources.py`, which indexes headers/dates/row-counts first and parses only the winning table; two winning tables refuse by name with both listed). Its catalogue is also wired into serving turns: `DatabaseLayer.ask` (`tools/db_tool.py`) parses the same questions with the same reader and computes the same formulas in exact decimal over connected tables, including group-value filters (“roi for acme in november”), cost-base switching (“roi on ad spend”), share, growth (equal previous window or year-over-year), conversion/CPL/CAC (first-seen identities, censoring printed), active customers, purchase frequency, median/percentile, cumulative series, churn/retention/GRR/NRR cohorts, LTV/payback/LTV:CAC (measured churn, assumptions printed), GMROI/turnover/DIO, sell-through/UPT/net price, win rate, NPS, target achievement (named target amount), burn and runway (cash named in the question), with refusals naming the missing column when a table cannot serve the metric. The database side fetches bounded rows (500,000 cap, named in refusals) into calc's table shape and delegates the arithmetic to `calc.answer`, so both front ends compute identically. Its measured scale (calc/README.md): four-table scan 0.21 s at 200,000 rows/table, answer peak 234 MB (1M rows: 0.90 s scan, 1.1 GB peak; streaming is future work past a few million rows). Inside a live turn, the equivalent questions over connected databases go through the DatabaseLayer aggregates instead.

`rebar-math` consumes this repository through one seam (`model/core.py` in the rebar-math checkout): `REBAR_HOME` overrides, otherwise the base repo pinned as the `vendor/rebar` submodule is preferred, falling back to a sibling `../rebar` checkout, recording which checkout was used (`REBAR_SOURCE`) and which were skipped and why (`REBAR_SKIPPED`). Its measured negative result bounds what docs may claim: the byte model contributes zero compiled proofs (81 attempts, 0 compiled, 0 improved by repair rounds, on `models/rebar8_v7.pt`); the deterministic ladder (27/28 core statements) and search stage (hard bench 6 to 11 of 14; pairs 47 of 47) do the closing, with `sorry`/`admit` refused by the oracle as no proof at all.

## Fused-answer policy (`organ/fused_answer.py`)

The deep-fusion path crosses typed fields into the decoder, but a document turn is answered before a decoder exists: the consumer's value goes straight to the person. The fused-answer policy is that crossing for the docs lane. It is a policy, not an answer source: its only inputs are the question, the answer the consumer produced, the cited span text and the archive context the turn already holds. It never looks an answer up, never trains on a benchmark and never replaces a value from a hidden source.

Its fields come from three bounded sources - the archive's typed ledger rows that share words with the question, the ledger's matching claim sentences, and the exact cited span - each keeping its source id so a trace can say which row supported or missed the answer. Every field passes `fused_context.verify_field` (grounding, staleness, date and unit verdicts). The same isolation rules are re-checked in this lane rather than assumed: a ledger or claim row whose owner is not the turn's user is dropped, a credential-shaped field is dropped, and the policy reads its own copy of the ledger rows so a read cannot mutate the archive context.

`REBAR_FUSION_ANSWER` is a comma list of modes. The core `verify,render,trace` is mandatory and always runs; `0`/`off` is a no-op and the variable only adds optional modes:

| Mode | What it does |
|---|---|
| `verify` | Refuses an answer whose shape the question did not ask for: prose where a count/duration was asked, a unit disagreement (asked hours, answered days), or a zero no field states. |
| `render` | Removes page furniture, a leading article and a bullet head; completes an asked head noun only when the completed phrase is grounded in the cited span. |
| `canon` | The lossy rewrites: drops a unit the question asked for and a trailing "ago"/date tail. Measured separately because they change a correct answer's own words. |
| `trace` | Records the bounded verdict (modes, field count, verified count, matched/missed source ids, fingerprint, expected vs answer type, units, candidates, reason, before/after) on the result. |

A refusal is a structured abstain (`status: abstain`, `reason: fused_answer`, `detail` and the trace), not a bare `None`: the docs layer's verdict travels back with its evidence instead of being lost on the way to the pipeline. A consumer abstain that the policy did not cause still falls through to the rest of the pipeline. The policy cannot be switched off; if it raises, the docs layer keeps the consumer's answer and writes the error to stderr, which is the only remaining fallback. Preference questions are exempt from the shape checks: their answer is prose by nature and a rubric is the only gold, so refusing one for "not being a count" would discard the only answer the question can have.
## Bi-temporal validity organ and session-complete assembly

A memory question is often not one span: the fact was stated in one session and corrected in another, and "what is true now" and "what did I believe then" are different questions over the same evidence. The validity organ answers both from one claim log instead of re-reading the archive.

The core is `ValidityLedger` in `organ-rs/src/validity.rs`, generic over key and value so the LME prototype's numeric ledger and the production string claim log share one implementation. A claim carries `valid_from`/`valid_to` (valid time), `observed_at` (when Rebar learned it), `superseded_by` and `revoked`. A newer value for the same `(owner, subject, relation)` closes the older claim at the newer claim's `valid_from`; it is never deleted, so an as-of read can still return it. Two different values claiming the same instant stay open and are reported as a conflict: the read side refuses to choose rather than returning the last one written. Keys are normalized script-neutrally (Unicode case folding, punctuation to space, combining marks kept), so Cyrillic, Greek, Han and accented Latin keys compare by their own letters.

`ValidityStore` is the durable, owner-scoped sidecar the `rebar-organ serve` daemon exposes: an append-only JSONL journal under `<archive>/validity/claims.jsonl`, replayed on open (a torn final line is ignored and counted) and compacted atomically with `validity-compact`. Every mutation is fsynced before the reply, so an acknowledged claim survives a crash. Owner scope is part of the key: `as_of`, `chain`, `conflicts` and `claim_revoke` take an owner, and an id belonging to another owner is answered exactly like an unknown id - an id is not a capability.

Daemon operations: `claim_ingest`, `as_of` (one key or the whole as-of scope), `chain`, `conflicts`, `claim_revoke`, `validity_stats`, `validity_compact`, plus `search_batch` (several searches in one round trip) and `sessions`/`sessions_for` (every section of the named documents, so a multi-hop turn assembles complete sessions instead of top-k windows). The Python adapter exposes them as `RustOrgan.claim_ingest/as_of/chain/conflicts/claim_revoke/search_batch/sessions_for`; an older binary without the ops degrades to the in-memory ledger instead of failing.

`LedgerIndex.validity_sync` pushes the extracted claim log into the organ after ingest (behind `REBAR_VALIDITY`), `validity_scope` reads the as-of view, and `covered_operands` reports which plan operands the memory covers and which are undetermined by a conflict. With `REBAR_OPERAND_VERIFY`, the plan verifier abstains on an uncovered operand and refuses to pick between conflicting ones; a lookup that retrieved nothing gets one relaxed retry first. Both switches are off by default, so the shipped path is byte-identical until a paired run measures the change. Measured on the oracle slice (2026-12-19, this checkout, `qa_bench.py --workers 6`): baseline EM .2340 / F1 .3262; with `REBAR_VALIDITY=1 REBAR_OPERAND_VERIFY=1` EM .2340 / F1 .3262, 0 wins / 0 losses over 500 paired cases, heldout 85 identical. A looser retry (relaxed stems, or retrying enumerations) was measured at -2 EM and was removed; the switches stay off until a change moves the score.

## Typed temporal plans (`organ/consumer/synthesis.py`)

The turn reader answers with one window; a question whose answer is a computation over several turns ("how many days between X and Y", "which did I do first") needs operands, not a window. The synthesis organ turns such a question into a typed plan over the ledger's dated statements, executes it, and lets the answer out only when every operand is grounded in a cited sentence.

- Plans are data (`plan_for`): `diff_days` (two named events to a calendar-day difference in the asked unit) and `order` (two named events to the earlier or later one). A plan records the event phrases it must find, so a failure is attributable (no row / wrong row / wrong plan / wrong render) instead of "the answer was wrong".
- Grounding is verified, not trusted (`verify`): a support row must be one of the input rows; a text operand must be a literal substring of a support sentence; a date operand must be the day its support row resolves to (the row may write "February 1st", not ISO). A derived number keeps every operand so the arithmetic can be replayed.
- Ambiguity abstains: mentions of one event on several days resolve to the earliest (the first report), two events on one day are not an interval, and an unparsed date is no anchor at all.
- Deterministic: the resolution rules are stated, not tie-broken by row order; permuting the rows cannot change an outcome (pinned by `tool_system/synthesis_test.py`).
- Bounded: at most 4000 rows are scanned and 8 may support one answer; rows are adapted once per case and cached on the context.

`REBAR_SYNTHESIS` gates it with the fused-answer grammar (`override`, `fallback`, `trace`); unset uses the measured default `override`, and `0`/`off` disables it. A trust table decides per plan: `diff_days` may override the turn reader, while `order` is only a fallback after every existing reader and ledger arm abstained. Measured on the 500-case oracle run: EM 0.2340 to 0.2362 (+0.0021), F1 0.3282 to 0.3289, no case lost and one temporal case gained; the paired heldout run (85 cases) went from EM 0.1807 to 0.1928 (+0.0120) with the gate passing. Counting and latest-value plans were prototyped and are not shipped: a count over stated quantities preempted correct ledger answers (8 cases lost, 1 won on the same run) and answered 4 of the 30 unanswerable cases, because its operands are not yet distinct item identities.
