"""Part of rebar_api: TurnRoutes."""
from core_py.loud import fell_back as _fell_back
from api_text import (COMPACTION_MARK, DSH_NOTICE_RE, SYS_REM_RE,  # noqa: E402,F401
                      _diagram_envelope, _kv_md, _normalize, _say,
                      _since, compaction_checkpoint, extract_user_images,
                      extract_user_text, json_body_problem,
                      reject_json_constant, session_id_of,
                      strip_answer_scaffolding, ui_metadata)
from trace_render import (LAST_TRACE, TRACE_FOOTER,  # noqa: E402,F401
                          build_trace_document, compose_trace,
                          format_event_line, format_trace)
from api_mcp_turn import (MCP_TOOLS,  # noqa: E402,F401
                          mcp_can_own_turn, mcp_client)
from api_views import (_note_turn, _usage_block, _receipt, _recall, _recall_expand, _memory_is_past, _tier_payload)  # noqa: E402,F401
from core_py.answer_render import (build_card, card_affordances,  # noqa: E402
                                   render_card)
from core_py.voice_lines import say  # noqa: E402
import session_context as _sc  # noqa: E402  (turn carry-over, referents, store)
import json
import os
import rebar_ops  # noqa: E402  (own module, after the path is set)
import time
from api_core import (
    FILE_HANDLE_RE,
    IDEM,
    METRICS,
    WHY_RE,
    _content_chunks,
    render,
    verified_file_handles)  # noqa: E402

"""Part of rebar_api: TurnRoutes.

Split out of the HTTP surface; every method
here is mixed into the one Handler class in rebar_api.
"""

from api_core import *  # noqa: F401,F403  (shared names)
class TurnRoutes:
    def _loop_session(self, req):
        messages = req.get("messages")
        return session_id_of(messages) or _sc.session_id_for(self.headers, messages)

    def _record_loop_turn(self, req, chat, out, result):
        """The session's history gets the request as asked and the reply as sent, once."""
        original = extract_user_text(req.get("messages"))
        try:
            _sc.record_turn(chat, original, out,
                            tool=(result.get("tool") if isinstance(result, dict) else None),
                            subject=_sc.subject_from_result(result, original), user=self._auth_user())
        except Exception:
            _fell_back()

    def _finish_turn(self, req, stream, model, sse, live_parts,
                     emit_reasoning, cid, created, out, r, text,
                     ptok, t0, events=None):
        # `events` is this turn's own trace. The global LAST_TRACE is only
        # the last decision and two concurrent turns overwrite it, so a
        # response that read it could carry another request's steps (and
        # another user's text) in its reasoning. Callers that have the
        # composed list pass it; the default keeps the old single-turn
        # callers (tests, direct use) working.
        if events is None:
            events = LAST_TRACE.get("events", [])
        # The answer text is finished before its affordances are: a card adds
        # its own Next chips, and those chips are part of the same turn.
        out = _diagram_envelope(strip_answer_scaffolding(out))
        ui = ui_metadata(r, text) if isinstance(r, dict) else []
        card = build_card(out, r, text, arrange=False) \
            if isinstance(r, dict) else None
        if card is not None:
            out = render_card(card)
            # A chip whose command is already a button would ask the same
            # thing twice; the existing affordance wins.
            seen = {item.get("send") for item in ui
                    if isinstance(item, dict) and item.get("send")}
            for item in card_affordances(card):
                send = item.get("send")
                if send not in seen:
                    seen.add(send)
                    ui.append(item)
        # The citations the answer was built from travel with the answer. The
        # internal result has carried them for a while, and until now the
        # served body dropped them, so a value arrived looking confident and
        # unchecked. They ride the payload rather than the prose: the text a
        # person reads is unchanged, and verify_answer.py can check the body
        # as it stands, which is the whole point of a digest.
        evidence = (r.get("evidence") or []) if isinstance(r, dict) else []
        receipt = _receipt(r)
        if ui:
            # cite chips: resolve a bare file name against the loaded
            # archive so the harness gets an openable path
            try:
                dfiles = (self._turn_ctl().docs or {}).get("files") or []
            except Exception:
                _fell_back()
                dfiles = []
            for it in ui:
                if (it.get("kind") == "cite" and it.get("path")
                        and not os.path.isabs(str(it["path"]))):
                    for f in dfiles:
                        if os.path.basename(str(f)) == str(it["path"]):
                            it["path"] = f
                            break
        # The wire counts bytes. usage reports the bytes the model actually
        # processed this turn (the user's text and the reply), not the wire
        # size of the re-sent conversation history. The reasoning this turn
        # emits is part of its completion, so it is counted below, once the
        # reasoning text exists; the wall time is taken here, before it.
        wall_ms = (time.time() - t0) * 1000.0
        # The decision pipeline rides reasoning_content: readable text first
        # (any OpenAI consumer shows it as thinking), then a fenced
        # ```rebar-trace JSON block with the structured events and UI
        # affordances a native harness renders as a flowchart, cites, and
        # gate buttons. Nothing is hidden; the trace IS the thinking.
        # The document is the same turn at a person's altitude: goal,
        # steps with status, evidence, assumptions, uncertainty,
        # verification, answer. Merged beside the flat events so an old
        # consumer keeps reading exactly what it read before.
        # a direct caller (tests, embedded use) may not be a handler; the
        # document is still worth building, just without a user to scope
        _user = self._auth_user() if hasattr(self, "_auth_user") else None
        document = build_trace_document(
            events, r, text, ui, user=_user)
        # the why-turn reads the last decision back; keeping the document
        # beside its events means it explains the same turn, not a newer one
        LAST_TRACE["document"] = document
        payload = {"events": events,
                   "ui": [u for u in ui if isinstance(u, dict)]}
        payload.update(document)
        fence = ("\n```rebar-trace\n"
                 + json.dumps(payload, ensure_ascii=False) + "\n```")
        reasoning = format_trace(events, document) + fence
        # The reasoning the response carries, counted as it leaves: a stream
        # has already sent its live deltas (live_parts) and sends the footer
        # and fence now; a non-stream reply carries the whole reasoning once.
        if sse is not None and live_parts:
            sent = "".join(live_parts) + "\n" + TRACE_FOOTER + fence
        else:
            sent = reasoning
        # engine or decoder, decided by whether the decoder's counters moved;
        # whether the answer was shaped by the decoder is a separate fact it
        # carries itself
        usage, ctok = _usage_block(ptok, out, sent)
        _note_turn(None, ptok, ctok, wall_ms,
                   proposed=bool(isinstance(r, dict) and r.get("proposed_by")))
        if sse is not None and live_parts:
            # the live deltas already carried the readable trace lines;
            # close the reasoning channel with the footer + the fence
            emit_reasoning("\n" + TRACE_FOOTER)
            emit_reasoning(fence)
        elif sse is not None:
            # why / compaction / error turns carry no live events: the
            # full readable trace + fence leave as one delta
            emit_reasoning(reasoning)
        if not stream:
            payload = {
                "id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": out,
                                         "ui": ui,
                                         "evidence": evidence,
                                         "trace": events,
                                         "reasoning_content": reasoning},
                             "finish_reason": "stop"}],
                "usage": usage,
                "evidence": evidence,
                "receipt": receipt,
            }
            if self._idem:
                IDEM.put(self._idem, 200, "application/json",
                         json.dumps(payload).encode())
            return self._json(200, payload)
        # SSE stream: the headers and the role delta left before the
        # pipeline ran; the reasoning deltas carried the live trace. What
        # remains is the answer, the stop marker, and honest usage.
        for i, part in enumerate(_content_chunks(out)):
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "ui": ui if i == 0 else [],
                 "evidence": evidence if i == 0 else [],
                 "trace": events if i == 0 else [],
                 "choices": [{"index": 0,
                              "delta": {"content": part},
                              "finish_reason": None}]})
        sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        stream_opts = req.get("stream_options")
        if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
            sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                 "model": model, "choices": [], "usage": usage})
        self._sse_end(sse)
