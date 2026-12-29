# Loop stages run by the engine (handle / _handle_turn / _handle_inner)

Scope: every stage that `handle()` (core_py/handle_core.py:550), `_handle_turn()`
(:768), `_handle()` / `_handle_wrapped()` (:1044-1072) and `_handle_inner()`
(:1101) can run, plus the gates and lanes they call in core_py/handle_gates.py,
core_py/handle_exec_parts/, core_py/safe_bash_turn.py and core_py/elaboration.py.
Order is the order of execution. "Writes" means the stage changes the user's
store, the archive, settings or the pending gate; session-only bookkeeping
(referents, last-ask, cited-material stash) is listed as "session" and is not a
store write.

Today the whole sequence sits behind one loop move: `engine`
(tool_system/loop_moves/records.py), which calls `turn.engine(...)` = `handle()`.
The target is that each stage below becomes its own loop move (or joins an
existing organ move) and the `engine` move is deleted.

Target move names are taken from tool_system/loop_moves/__init__.py. Existing
owners: `input_head`, `latex`, `plans`, `business`, `planner`, `assistant`,
`memory`, `schedule`, `documents`, `engine_lanes` (shell, code, document_commands,
research, claim, evidence, explain), `records`, `web`, `vision`, `confirm`
(base/input_head). Names listed in PLAIN with no owning module today: `math`,
`reason`, `figure`, `linked`, `who` (`math`/`reason`/`who`/`linked` are only
declared in plans.py/web.py). Those are noted as "new move" below.

## A. Front door: `handle()` (core_py/handle_core.py:550)

| # | Stage (function, file:line) | Trigger | Writes | Target move |
|---|---|---|---|---|
| A1 | `DROP_PENDING` sentinel (:571) | caller passes the drop sentinel | yes: clears `self.pending` | confirm |
| A2 | thousands-separator fold `_THOUSANDS` (:575) | text matches `_RECORD_WRITE` | no (text rewrite) | records (pre-step) |
| A3 | `_control_char_response` (:587) | control characters in input | no, returns an answer | input_head |
| A4 | `payload.detach(text)` (:593) | every turn (not a branch) | session (`_TURN_TLS.payload`) | input_head |
| A5 | `_hostile_screen` on whole turn (:601) | no pending gate armed | no, refuses | input_head |
| A6 | `_strip_polite_wrapper` (:611) | text has a polite wrapper | no (text rewrite) | input_head |
| A7 | `_multihop_answer` early (:620) | sales/context-dependent question | no | records / planner |
| A8 | `_resolve_context` (:629) | not a teaching turn; REBAR_RESOLVE=1 | no (rewrite, with rationale) | planner |
| A9 | clause split `_split_commands` / `_one_conditional` / `_one_callable_whole` (:640-653) | a compound sentence | no | planner (fan-out) |
| A10 | `_handle_parts` (:342) | more than one clause | per clause (see B) | planner (fan-out) |

## B. Turn body: `_handle_turn` (core_py/handle_core.py:768), inside `_turn_scope`

| # | Stage | Trigger | Writes | Target move |
|---|---|---|---|---|
| B1 | `_docs_receive(files)` (:784) | uploaded files on the turn | yes: files filed to the documents inbox | documents |
| B2 | `_ctx_answer` copy task (:~790) | turn supplies its own passage and question | no | documents |
| B3 | question memory for pronoun binding (:~795) | turn ends in `?` or question shape | session | records (referents) |
| B4 | `_autoweb_cmd` (:~803) | "auto web on/off" text | yes: settings | confirm/settings (new move) |
| B5 | `_window_cmd`, `_doc_window_cmd`, `_docwindow_cmd` (:~808-818) | window commands | yes: session window settings | documents |
| B6 | structured QA over loaded archive, on original wording (:~822-858) | archive loaded (`_docs_manifest_path` exists) | no; may reload manifest | documents |
| B7 | `r = self._handle(text)` (:~862) | always, if B6 did not answer | see C | (C) |
| B8 | `_ask_documents`, `_intent_fallback`, `_definition_rescue` (:~863-870) | after B7 | no | documents / explain |
| B9 | "last grounded resort" dead-end abstention (:~873) | `looped` not set and abstain | no | explain |
| B10 | yes/no factual premise verify, documentary or web (:~878-884) | abstain on an ordinary false question | yes if web lookup records | evidence / web |
| B11 | personal-history docs answer `_docs_answer(memory_only=True)` (:~886-893) | abstain on my/our question, archive loaded | no | documents |
| B12 | `tool` name recorded for correction next turn (:~896) | result has `tool` | session | records |
| B13 | received-file honest ack (:~900-910) | pending files and no other answer | yes: file in inbox (already written in B1) | documents |
| B14 | Tier-1 CQ semantic fallback (`_cq_res`) (:~913-920) | abstain, `looped` not set | no | evidence |
| B15 | REBAR_AUTO_WEB last resort (:~923-935) | abstain, personal ask, web allowed | no (cited, read-only) | web |
| B16 | access refusal `access_denied` to abstain (:~955-960) | policy refusal | yes: consumes pending (fail-closed) | confirm |
| B17 | definition offer `_definition_turn(web_only=True)` (:~963-975) | auto-web off and not done | no (offer) | web / explain |
| B18 | auto-web for question-shaped remark (:~978-1000) | auto-web on; question-shaped | yes if web result stored | web |
| B19 | `_verify` then `_with_evidence` (:~785 via handle) | every answer | no | evidence |

## C. Dispatcher: `_handle` / `_handle_wrapped` / `_handle_inner`

`_handle` (:1044) wraps `_handle_wrapped` (:1072), which fires hooks
(`on_turn_start`, `on_error`, `on_turn_end`) and calls `_handle_inner` (:1101).
`_handle_inner` runs these in order; the first non-None result ends the turn.

| # | Stage (file:line) | Trigger | Writes | Target move |
|---|---|---|---|---|
| C1 | control char `_control_char_response` (handle_core:~1104-1105) | control chars | no | input_head |
| C2 | `_handle_machine(text, low)` (handle_gates:329) | machine-mode command | depends on command | planner |
| C3 | `_undo_command` (handle_gates:215) | "undo", "undo that", "revert the last change" | yes: reverts last write | records (undo) |
| C4 | `_pending_gate` (handle_gates:484-684) | a write is armed; "confirm", "yes", "cancel", "no", pick, job/learn confirms | yes: executes or drops the pending write; also jobs and learn confirms | confirm |
| C5 | `_hostile_screen` again (handle_gates:~ via core:1115) | no pending | no | input_head |
| C6 | `_negation_screen` (handle_gates) | negated request | no, may rewrite text | input_head |
| C7 | `_declared_call_only` then `_execute_route` (handle_core:497-535) | tool declared for this call only | yes if the tool writes | records |
| C8 | `_safe_bash_host_turn` (core_py/safe_bash_turn.py:15) | host shell-DSL turn | yes if the command writes (gated) | shell |
| C9 | `_handle_early` (handle_gates:887-1028) | any other turn, main router; see D | see D | see D |
| C10 | `_web_offer_gate` (handle_gates:685) | "web" reply after an offer | yes: web lookup stored if it answers | web |
| C11 | `_askback_gate` (handle_gates:719) | an ask-back is waiting | no | planner |
| C12 | `_handle_stock` (handle_gates:335) | stock/share question | no reads | business |
| C13 | `_elaboration_turn` (core_py/elaboration.py:255) | "more detail", "an example", "simpler", "#2" | no (reads last material) | engine_lanes / explain |
| C14 | `_handle_rewrites` (handle_gates:760) | always after C13 | no (text rewrite) | planner |
| C15 | `_definition_turn` (core_py/handle_exec_parts/definition.py:40) | "what is X", "define X" | no unless web | explain |
| C16 | `_safe_bash_turn` (core_py/safe_bash_turn.py:10) | shell-shaped request: read, list, run | yes if write, gated by pending | shell |
| C17 | `_handle_models` (handle_gates:1319 -> _handle_models_b:1029) | model-owned lanes | depends | assistant |
| C18 | `_execute_route` (handle_core:502) | declared tool route | yes for create | records |

`_execute_route` sub-stages (handle_core:502-535):

| # | Stage | Trigger | Writes | Target move |
|---|---|---|---|---|
| R1 | `_handle_route` | route to a declared tool | no | records |
| R2 | `_handle_extract` | fields extracted for the action | no | records |
| R3 | `_handle_create` | action == "create" | yes: record create (may arm pending) | records |
| R4 | `_handle_query_tail` | query action | no | records |
| R5 | `_handle_final` | everything else, final answer | no or yes (update/delete arms pending) | records |

## D. Main router: `_handle_early` (core_py/handle_gates.py:887-1028)

In order, first non-None wins. Each is a candidate for its own move.

| # | Stage | Trigger | Writes | Target move |
|---|---|---|---|---|
| D1 | structured QA over archive (`_structured_qa`) | archive loaded | no | documents |
| D2 | summarize (`summarize` lane) | names a readable source (paste, file, URL, diff, last bash output) | no | documents / engine_lanes (research) |
| D3 | `HELP_RE` -> `_help_card` | "help" | no | assistant |
| D4 | `STATUS_RE` -> `_status_card` | "status" | no | assistant |
| D5 | small talk `registry_talk` / fixed steering reply | bare greeting, thanks, bye, who are you, what can you do | no | assistant |
| D6 | web lookup `WEB_RE` -> `_web_answer` | explicit "search the web", "google X", "find X online" | no (nothing recorded) | web |
| D7 | plan model `_plan_turn` (if not `_in_plan`) | plan commands, sequencing, date offset | yes (plan steps run through `_handle` with gates) | plans |
| D8 | docs layer (ingest, forget, document commands, consumer QA) | archive commands; QA when loaded | yes for ingest/forget | documents / engine_lanes (document_commands) |
| D9 | calculator (2.8) | plain arithmetic | no | math (new move) |
| D10 | currency conversion (2.9) | conversion sentence with bundled rates | no | math (new move) |
| D11 | business file answers (3.1) | received data file can answer | no | business |
| D12 | record/database layer | connected table or records | depends | records |
| D13 | shell-DSL read (`_read_received` etc.) | file path or received file | no | shell |
| D14 | `_handle_models_a` (core_py/fallback.py:91) | model-owned answer | depends | assistant |
| D15 | knowledge/claim lanes (`claim`, `evidence`, `explain`) | claim or explanation question | no | engine_lanes |

The `_handle_early` second half (handle_gates:1000-1028 and _handle_models_b,
handle_gates:1029-1318) owns the unsupported-verb abstain list, the "no tool"
abstain, and the code lane (`_code_mode`, `_local_code`, handle_gates:252-282).

## E. After the turn (wrapping `_handle_turn` and `handle`)

| # | Stage | Trigger | Writes | Target move |
|---|---|---|---|---|
| E1 | `_multihop_answer` on single clause (handle_core:~ `_mh`) | rewritten single clause | no | planner |
| E2 | `_verify` then `_with_evidence` (handle_core:~1050) | every result | no | evidence |
| E3 | `_cited.record_from_stash(user, text, r)` (handle_core:~1055) | docs/web stashed material | session (cited-material memory) | memory |
| E4 | `r.setdefault("source_text"/"evidence")` for docs lane | docs result | no | evidence |
| E5 | `_corrected_tool` annotation | a correction covers this question | no (annotates) | records |
| E6 | `_turn_trace` attach (REBAR_NARRATE=1) | narration on | no | engine_lanes / explain |
| E7 | `referents.observe(self, r)` (handle_core:~1080) | every result | session | records |
| E8 | `_prev_turn` bookkeeping (handle_core:~1085-1090) | every result | session | records |

## F. The loop move that wraps all of it

`tool_system/loop_moves/records.py` defines the `engine` move. Its pipeline
calls `turn.engine(turn.messages(part) or turn.original)`, wraps it in
`web_turn_begin` / `web_turn_end`, and turns a result with `status != "done"`
plus a web query into a `missing` observation with `wants: web`. This is the
only place the whole list above runs as one move, so deleting it means every
stage above has to be reachable from the loop by its own move first.

## Next steps (not done here)

1. Give each row a move, in the order of its target column, under the existing PLAIN / ENGINE_PLAIN tuples.
2. Create the missing `math`, `reason`, `figure`, `linked`, `who` moves or fold them.
3. Re-run tests/parity/run_parity.py --check after each move. Any diff is a regression.
4. Delete the `engine` move and handle_core `handle` only after parity holds on all groups.
