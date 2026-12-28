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
from api_mcp_turn import (MCP_TOOLS, _mcp_turn, _record_route_words,  # noqa: E402,F401
                          mcp_can_own_turn, mcp_client)
from api_views import (_note_turn, _receipt, _recall, _recall_expand, _memory_is_past, _tier_payload)  # noqa: E402,F401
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
    def _web_run_turn(self, req, stream, model, sse, emit_reasoning,
                      emit_event, cid_holder, created_holder,
                      finish_turn, live_parts, on_token=None):
        """The served class's own turn (the engine of the installed wheels).

        `rebartools` wheels pin their `handle()` without hooks, so the web
        surface would lose its lifecycle hooks (auto-web, window/autoweb
        commands, intent fallback) if the repo mixin answered. This runs the
        class turn with `session_id` threaded through it, then the commit
        helpers the repo `_run_turn` uses, so both turns share one record.
        """
        LAST_TRACE.set_user(self._auth_user())
        _sc_sid = _sc.session_id_for(self.headers, req.get("messages"))
        _sc_sid = session_id_of(req.get("messages")) or _sc_sid
        _sc_turns = _sc.merge_turns(
            _sc.recent_rows(_sc_sid, user=self._auth_user()),
            _sc.compact_preamble(req.get("messages"), drop_current=True))
        original = extract_user_text(req.get("messages"))
        text = _sc.resolve_referent(original, _sc_turns)
        _say("in", text)
        emit_reasoning("How I decided your last message:\n\n")
        emit_event({"step": "you", "text": text, "ms": 0})
        t0 = time.time()

        def on_event(ev):
            ev["ms"] = int((time.time() - t0) * 1000)
            if sse is not None:
                emit_event(ev)

        # One controller for the whole turn: ctl(self._auth_user()) can evict an idle instance
        # from the cache, so holding `c` for the turn keeps it alive and pinned.
        c = self._turn_ctl()
        images = extract_user_images(req.get("messages"))
        if images:
            from organ.visual_organ import handle_visual_chat_turn
            r = handle_visual_chat_turn(images, text, ctl=c, on_event=on_event)
        else:
            r = c.handle(text, on_event=on_event,
                         session_id=self._engine_session_id(_sc_sid),
                         on_token=on_token, actor=self._auth_user(),
                         space=self._requested_space)
            if isinstance(r, dict) and r.get("status") == "abstain":
                try:
                    from organ.cq_chat_fallback import try_cq_semantic_fallback
                    r = try_cq_semantic_fallback(c, text, r)
                except Exception:
                    _fell_back()
                    pass
        routed, route_ms = (c.last_route_info()
                            if hasattr(c, "last_route_info") else (None, 0))
        out = render(r)
        if isinstance(r, dict):
            self._tool = r.get("tool")
            METRICS.inc("rebar_turns_total",
                        {"status": str(r.get("status") or "-"),
                         "reason": str(r.get("reason") or "-")})
            METRICS.inc("rebar_turns_by_tool",
                        {"tool": str(r.get("tool") or "-")})
        if isinstance(r, dict) and r.get("action") == "session_context":
            out = r.get("reply") or out
        events = compose_trace(text, r, routed, route_ms)
        events[0]["ms"] = 0
        events[-1]["ms"] = int((time.time() - t0) * 1000)
        LAST_TRACE["events"] = events
        if sse is not None:
            for i, ev in enumerate(events[1:], 2):
                emit_event(ev)
        ptok = len(text.encode("utf-8", "replace"))
        if not getattr(self, "_history_by_loop", False):   # else the loop writes it, once
            try:
                _sc.record_turn(
                    _sc_sid, original, out,
                    tool=(r.get("tool") if isinstance(r, dict) else None),
                    subject=_sc.subject_from_result(r, original),
                    user=self._auth_user())
            except Exception:
                _fell_back()
                pass
        return finish_turn(req, stream, model, sse, live_parts,
                           emit_reasoning, cid_holder[0],
                           created_holder[0], out, r, text, ptok, t0,
                           events=events)

    def _engine_move(self, req, ctl, model, emit_reasoning, emit_event, cid_holder,
                     created_holder, live_parts):
        """The engine's pipeline as a move of the big loop: run it on `ctl` and keep the reply.

        Returns {"status", "text", "tool_calls"} plus "finish" (arguments for _finish_turn) or
        "reply" (for _mcp_reply); nothing is sent here.
        """
        got = {}

        def keep_finish(req_, stream_, model_, sse_, live_, emit_, cid_, created_, out, r, text,
                        ptok, t0, events=None):
            got.update(finish=(out, r, text, ptok, t0), events=events)

        def keep_reply(cid_, created_, model_, reply, sse_, stream_, ptok_):
            got.update(reply=reply)
            return {"reply": reply}

        messages = req.get("messages") or [{}]
        text = extract_user_text(messages) or ""
        repo = bool(req.get("tools")) or bool(FILE_HANDLE_RE.search(text)) or COMPACTION_MARK in text
        if not repo:
            try:
                repo = mcp_can_own_turn(ctl)
            except Exception:
                _fell_back()
        self._turn_ctl, self._mcp_reply = (lambda: ctl), keep_reply
        self._history_by_loop = True
        try:
            if repo:
                res = self._run_turn(req, False, model, None, emit_reasoning, emit_event,
                                     cid_holder, created_holder)
                if res["early"] is None:
                    keep_finish(req, False, model, None, live_parts, emit_reasoning, None, None,
                                res["out"], res["r"], res["text"], res["ptok"], res["t0"],
                                events=res.get("events"))
            else:
                self._web_run_turn(req, False, model, None, emit_reasoning, emit_event, cid_holder,
                                   created_holder, keep_finish, live_parts)
        finally:
            del self._turn_ctl, self._mcp_reply, self._history_by_loop
        if "finish" in got:
            out, r = got["finish"][0], got["finish"][1]
            status = str(r.get("status") if isinstance(r, dict) else "")
            from api_big_loop import status_of
            got.update(status=status_of(r.get("status") if isinstance(r, dict) else None),
                       text=str(out or ""), tool_calls=None)
        else:
            reply = got.get("reply") or {}
            got.update(status="done", text=str(reply.get("content") or ""),
                       tool_calls=reply.get("tool_calls"))
        return got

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

    def _run_turn(self, req, stream, model, sse, emit_reasoning,
                  emit_event, cid_holder, created_holder, on_token=None):
        LAST_TRACE.set_user(self._auth_user())
        text = ""
        original = ""
        ptok = 0
        events = None
        r = None
        t0 = time.time()
        _user_data = self._turn_ctl().data
        try:
            text = extract_user_text(req.get("messages"))
            # Session carry-over: DSH re-sends full history but the engine
            # only ever saw the last user message, so "the second one" had
            # no referent. Resolve ordinals/pronouns against a compact
            # preamble of prior turns (plus the durable store, which is
            # what survives the harness dropping its history), then record
            # this turn durably at the normal return below.
            _sc_sid = _sc.session_id_for(self.headers, req.get("messages"))
            # A stamped turn carries the harness Session explicitly; prefer it
            # over the hash of the first user message, which two different
            # sessions with the same opening line would share.
            _sc_sid = session_id_of(req.get("messages")) or _sc_sid
            _sc_turns = _sc.merge_turns(
                _sc.recent_rows(_sc_sid, user=self._auth_user()),
                _sc.compact_preamble(req.get("messages"), drop_current=True))
            original = text
            text = _sc.resolve_referent(text, _sc_turns)
            _say("in", text)
            if mcp_client is not None:
                _blocked = mcp_client.secret_turn_gate(text)
                if _blocked is not None:
                    return {"early": self._mcp_reply(
                        cid_holder[0], created_holder[0], model, _blocked,
                        sse, stream, len(text.encode("utf-8", "replace"))),
                        "out": None, "r": None, "text": text, "ptok": 0,
                        "t0": None}
            # Central understanding: every turn is classified once here and
            # dispatched to the repo agent, harness tools, or the core lane.
            _intent = {}
            try:
                from organ import turn_intent
                _ctl = self._turn_ctl()
                _intent = turn_intent.route(
                    _ctl, text, req.get("tools") or [],
                    req.get("messages") or [],
                    mcp_available=mcp_can_own_turn(_ctl))
                setattr(_ctl, "_turn_intent", _intent)
            except Exception:
                _fell_back()
                _intent = {}
            # A harness tool call, or a tool result coming back, is answered
            # here and leaves the record pipeline exactly as it was. When the
            # shortlist is empty or an argument cannot be found in the user's
            # words, this returns None and the model behaves as it always has.
            got = _mcp_turn(self._turn_ctl(), text, req.get("tools") or [],
                            req.get("messages") or [], intent=_intent)
            if got is not None and (got.get("tool_calls")
                                    or got.get("content")):
                return {"early": self._mcp_reply(
                    cid_holder[0], created_holder[0], model, got, sse, stream,
                    len(text.encode("utf-8", "replace"))), "out": None, "r": None,
                    "text": text, "ptok": 0, "t0": None}
            if COMPACTION_MARK in text:
                # DSH compacts through the session model; the model cannot
                # condense, so preserve the conversation mechanically
                out = compaction_checkpoint(req.get("messages"))
                # the checkpoint genuinely reads every message
                ptok = sum(len(str(m.get("content") or "").encode("utf-8", "replace"))
                           for m in req.get("messages", []))
                _say("out", "<compaction checkpoint, %d chars>" % len(out))
            elif WHY_RE.match(text):
                # meta question: explain the previous decision's path
                out = format_trace()
                ptok = len(text.encode("utf-8", "replace"))
                _say("out", "<decision trace, %d chars>" % len(out))
            else:
                files, refused, staged_files = verified_file_handles(
                    text, os.path.join(_user_data, ".uploads"))
                if FILE_HANDLE_RE.search(text):
                    text = FILE_HANDLE_RE.sub("", text).strip()
                if refused:
                    why = "; ".join("%s: %s" % (n, w)
                                    for n, w in refused[:3])
                    for staged in staged_files:
                        try:
                            os.unlink(staged)
                        except OSError:
                            pass
                    return {
                        "early": self._mcp_reply(
                            cid_holder[0], created_holder[0], model,
                            {"content": say(None, "error.attachment",
                                            why=why),
                             "tool_calls": None,
                             "trace": "File intake refused: the handle's "
                                      "path and sha256 did not agree."},
                            sse, stream, len(text.encode("utf-8", "replace"))),
                        "out": None, "r": None, "text": text, "ptok": 0,
                        "t0": None}
                t0 = time.time()
                emit_reasoning("How I decided your last message:\n\n")
                emit_event({"step": "you", "text": text, "ms": 0})
                intake_ev = None
                if files:
                    # the intake step shows in the flowchart before the
                    # doorman: the file is filed and searchable either way
                    intake_ev = {
                        "step": "file intake",
                        "verdict": ("%d file(s) received - filed to the "
                                    "searchable inbox" % len(files)),
                        "ms": int((time.time() - t0) * 1000)}
                    emit_event(intake_ev)

                def on_event(ev):
                    ev["ms"] = int((time.time() - t0) * 1000)
                    if sse is not None:
                        emit_event(ev)

                c = self._turn_ctl()
                images = extract_user_images(req.get("messages"))
                try:
                    if images:
                        from organ.visual_organ import handle_visual_chat_turn
                        r = handle_visual_chat_turn(images, text, ctl=c,
                                                    on_event=on_event)
                    else:
                        r = c.handle(text, files=files, on_event=on_event,
                                     session_id=self._engine_session_id(_sc_sid),
                                     on_token=on_token,
                                     actor=self._auth_user(),
                                     space=self._requested_space)
                finally:
                    for staged in staged_files:
                        try:
                            os.unlink(staged)
                        except OSError:
                            pass
                if not images and isinstance(r, dict) and r.get("status") == "abstain":
                    try:
                        from organ.cq_chat_fallback import try_cq_semantic_fallback
                        r = try_cq_semantic_fallback(c, text, r)
                    except Exception:
                        _fell_back()
                        pass
                routed, route_ms = (c.last_route_info()
                                    if hasattr(c, "last_route_info")
                                    else (None, 0))
                out = render(r)
                if isinstance(r, dict):
                    # bounded labels only: status and reason are enums, so the
                    # series count stays flat however long the server runs
                    self._tool = r.get("tool")
                    METRICS.inc("rebar_turns_total",
                                {"status": str(r.get("status") or "-"),
                                 "reason": str(r.get("reason") or "-")})
                    METRICS.inc("rebar_turns_by_tool",
                                {"tool": str(r.get("tool") or "-")})
                events = compose_trace(text, r, routed, route_ms)
                events[0]["ms"] = 0
                events[-1]["ms"] = int((time.time() - t0) * 1000)
                if intake_ev is not None:
                    events.insert(1, intake_ev)
                LAST_TRACE["events"] = events
                if sse is not None:
                    # the final doorman verdict streams last, after every
                    # repair/gate event, so the live numbering equals
                    # format_trace()'s
                    emit_event(events[-1])
                _say("out", out)
                # honest accounting: the model reads ONLY the user's turn -
                # the re-sent history is never processed. Billing it as
                # prompt tokens made the GUI divide ~50K context bytes by a
                # sub-millisecond local reply and report ~6.7M tok/s.
                ptok = len(text.encode("utf-8", "replace"))
        except Exception as e:
            # The detail goes to the log, not to the caller: an exception can
            # carry another workspace's path or a fragment of stored data.
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="turn_error",
                          error=type(e).__name__, detail=str(e)[:300])
            out = say(None, "error.internal",
                      rid=getattr(self, "_rid", "") or "-")
        if not getattr(self, "_history_by_loop", False):   # else the loop writes it, once
            try:
                _sc.record_turn(
                    _sc_sid, original, out,
                    tool=(r.get("tool") if isinstance(r, dict) else None),
                    subject=_sc.subject_from_result(r, original),
                    user=self._auth_user())
            except Exception:
                _fell_back()
                pass
        return {"early": None, "out": out, "r": r, "events": events,
                "text": text, "ptok": ptok, "t0": t0}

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
        # size of the re-sent conversation history.
        ctok = len(out.encode("utf-8", "replace"))
        # engine or decoder, decided by whether the decoder's counters moved;
        # whether the answer was shaped by the decoder is a separate fact it
        # carries itself
        _note_turn(None, ptok, ctok, (time.time() - t0) * 1000.0,
                   proposed=bool(isinstance(r, dict) and r.get("proposed_by")))
        usage = {"prompt_tokens": ptok, "completion_tokens": ctok,
                 "total_tokens": ptok + ctok}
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
