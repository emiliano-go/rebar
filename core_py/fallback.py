"""Fallback (ToolCtl mixin)."""
import os
import re
import sys


from core_py.shared import _ABSENT
from core_py import code_commands
from core_py import code_ground

from trace_render import _LiveTrace  # noqa: E402,F401
from core_py.shared import _without_date

# Deep fusion's hop chain (organ/fused_decode.decode_chain) is opt-in. The
# one-shot fused package stays the default and is also the deterministic
# fallback: with the flag off, or a chain that fails, proposes nothing or
# brings no fresh source, the decode is exactly the one-shot decode.
CHAIN_ENV = "REBAR_FUSION_CHAIN"
CHAIN_HOPS_ENV = "REBAR_FUSION_CHAIN_HOPS"
CHAIN_MAX_HOPS = 4


def _chain_hops():
    """Hops the chain may take, or 0 when it is off (the default)."""
    raw = os.environ.get(CHAIN_ENV)
    if raw is None or raw.strip().lower() in ("", "0", "off", "false", "no"):
        return 0
    try:
        hops = int(os.environ.get(CHAIN_HOPS_ENV) or 2)
    except (TypeError, ValueError):
        hops = 2
    return max(1, min(CHAIN_MAX_HOPS, hops))


def _chain_retrieve(ctl, user, session_id):
    """The organ query ``retrieve(query, spent)`` for a bridged hop.

    Re-collects this turn's candidates for the bridge query, drops every
    source an earlier hop already spent, selects, and returns the typed
    context - or None when nothing fresh survives. Read-only: it reads the
    same stores the turn already reads and never writes one.
    """
    def retrieve(query, spent=()):
        from core_py import reason_context as _rc
        from organ import fused_context as _fc
        spent = {str(s) for s in (spent or ())}
        items = _rc.collect(ctl, query, user=user, session_id=session_id)
        fresh = [it for it in items if str(it.source_id) not in spent]
        if not fresh:
            return None
        env = _rc.select(query, fresh, user=user)
        ctx = _fc.from_envelope(env, user=user, query=query)
        kept = tuple(f for f in ctx.fields
                     if f.kind == "state" or f.source_id not in spent)
        if not any(f.kind != "state" for f in kept):
            return None
        return _fc.replace(ctx, fields=kept)
    return retrieve


def _run_chain(proposal, ctx, retrieve, hops):
    """Run the per-hop chain; ``(proposal|None, final_ctx, note)``.

    ``proposal(ctx)`` is one constrained decode and ``retrieve(query, spent)``
    is the organ query. The note is the trace payload: how many hops proposed,
    the value each hop bridged on, the sources the chain spent, and why it
    stopped. Nothing here raises: a chain that cannot run returns None so the
    caller decodes the one-shot context, which is the deterministic fallback.
    """
    note = {"enabled": True, "hops": 0, "bridges": [], "spent": [],
            "fallback": ""}
    if not ctx or len(getattr(ctx, "fields", ())) == 0:
        note["fallback"] = "no fused context"
        return None, ctx, note
    if hops < 2:
        note["fallback"] = "fewer than two hops"
        return None, ctx, note
    try:
        from organ import fused_decode as _fd
    except Exception as why:                       # noqa: BLE001 - fallback
        note["fallback"] = "error: %s" % why
        return None, ctx, note
    bridges = []

    def _proposal(current):
        text = proposal(current) or ""
        if text.strip():
            value = _fd.matched_value(text, current, exclude=bridges)
            if value is not None:
                bridges.append(value.value)
        return text

    from time import perf_counter
    started = perf_counter()
    try:
        proposals, final = _fd.decode_chain(_proposal, ctx, retrieve,
                                           max_hops=hops)
    except Exception as why:                       # noqa: BLE001 - fallback
        note["fallback"] = "error: %s" % why
        note["ms"] = round((perf_counter() - started) * 1000.0, 1)
        return None, ctx, note
    note["ms"] = round((perf_counter() - started) * 1000.0, 1)
    note["hops"] = len(proposals)
    note["bridges"] = bridges
    note["spent"] = list(final.sources()) if final else []
    note["fingerprint"] = final.fingerprint() if final else ""
    kept = [p for p in proposals if p and p.strip()]
    if not kept:
        note["fallback"] = "the chain proposed nothing"
        return None, final or ctx, note
    return kept[-1], final or ctx, note


def _turn_owner(ctl):
    """The person this turn's context belongs to (org workspace otherwise)."""
    try:
        from core_py import reason_context as _rc
        return _rc.owner_for(ctl)
    except Exception:
        return str(getattr(ctl, "user", "default"))


class FallbackMixin:
    def _funnel(self, kind, n=1):
        """Adoption-funnel counters (plans/rebar-benchmarks.md step 1):
        where decoder proposals die between attempt and adoption, counted
        on the controller so benches can print the funnel instead of
        inferring Tier1==Tier0 from equal scores."""
        d = getattr(self, "_funnel_d", None)
        if d is None:
            self._funnel_d = d = {}
        d[kind] = d.get(kind, 0) + n

    def funnel_counts(self):
        return dict(getattr(self, "_funnel_d", {}) or {})

    def _handle_extract(self, text, low, tool, t, action):
        changes = None
        ident_text = text
        target_text = None
        # the sentence may say when this value began, and that day is an edge of
        # the record rather than part of the value. Read from the whole sentence,
        # because an edit splits the date off with its target: "to salto since
        # 2020" leaves ident_text holding none of it
        # A store that keeps one value per topic records when a value began;
        # the registry says which stores those are (`unique_topic`), so this
        # reads a contract instead of naming a tool.
        since = (self.stated_since(text) if (t or {}).get("unique_topic")
                 else None)
        if action == "edit":
            m = re.split(r"\b(?:to|as)\b(?![^ ]*$)", text, flags=re.IGNORECASE)
            if len(m) >= 2:
                ident_text = " ".join(m[:-1])
                target_text = m[-1].strip()
            else:
                # No "to"/"as": the value may simply trail the sentence
                # ("mark the Acme invoice paid", "edit contact Ana city
                # Berlin"). Try the longest tail that names a declared field
                # value, so the record keeps everything before it. Without
                # this the edit armed with no change at all and its confirm
                # answered done while writing nothing.
                # the value is the tail, so the shortest tail that names one
                # wins: the longest read "Silva city Berlin" as the place
                # Silva and rewrote the city with the person's surname.
                words = text.split()
                for start in range(len(words) - 1,
                                   max(0, len(words) - 4), -1):
                    cand = " ".join(words[start:])
                    got = self.target_changes(tool, cand)
                    if got:
                        changes = got
                        ident_text = " ".join(words[:start])
                        target_text = cand
                        break
            if target_text:
                changes = self.target_changes(tool, target_text)
                if not changes:
                    return {"status": "abstain", "reason": "unsupported_field",
                            "tool": tool}
                if since:
                    changes["value"] = _without_date(changes.get("value"))
                    changes["_stated_since"] = since

        # 6. extract + act
        fields = self.extract(ident_text, tool)
        if t.get("verbs"):
            # trained slot extractor (copy-only spans) may fill anchored
            # fields the deterministic parsers missed. Personal model
            # tools never carry "verbs", so this cannot touch them and
            # the battery's precision surface is unchanged by design.
            fields = self._slot_fill(tool, ident_text, fields)
        self._extract_state = (fields, ident_text, target_text, since, changes)
        return None

    def _handle_models_a(self, text, low, _raw):
        try:
            import rebar_plan
        except ImportError:
            rebar_plan = _ABSENT
        if rebar_plan.is_plan(text):
            if self.docs is None:
                self._docs_reload()
            if self.docs is None:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "no document archive loaded - say "
                                  "'read the documents in <folder>' first"}

            def _plan_step(t):
                if rebar_plan.is_plan(t):
                    return {"status": "abstain", "reason": "no_tool",
                            "detail": "plans cannot nest"}
                return self.handle(t)

            class _Chain(object):
                """Multi-step chaining: every accepted step output is
                written under the plan's scratch store and injected into
                the archive, so LATER steps can address it as a template
                ('assemble x from a.py and <earlier output>'). Injection
                is transient - the scratch paths are retracted from the
                archive after compilation; the archive stays user-owned.
                Files stay on disk under the scratch dir (transparent,
                recorded in the response)."""
                def __init__(self, plname, ctl):
                    self.ctl = ctl
                    self.dir = os.path.join(ctl.data, "scratch", plname)
                    self.paths = []

                def add(self, files, b64):
                    import base64
                    fresh = []
                    for rel, code in (files or {}).items():
                        if ".." in rel or rel.startswith("/"):
                            continue
                        p = os.path.join(self.dir, rel)
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        with open(p, "w", encoding="utf-8") as fh:
                            fh.write(code)
                        fresh.append(p)
                    for rel, b in (b64 or {}).items():
                        if ".." in rel or rel.startswith("/"):
                            continue
                        p = os.path.join(self.dir, rel)
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        with open(p, "wb") as fh:
                            fh.write(base64.b64decode(b))
                        fresh.append(p)
                    self.paths.extend(fresh)
                    if fresh and self.ctl.docs is not None:
                        known = set(self.ctl.docs.get("files") or [])
                        new = [p for p in fresh if p not in known]
                        if new:
                            self.ctl.docs["files"] = \
                                list(self.ctl.docs["files"] or []) + new

                def finalize(self):
                    if self.paths and self.ctl.docs is not None:
                        ps = set(self.paths)
                        self.ctl.docs["files"] = [f for f in
                                                  (self.ctl.docs["files"]
                                                   or [])
                                                  if f not in ps]

            _chain = _Chain(rebar_plan.plan_name(text) or "plan", self)
            pl = rebar_plan.compile_plan(text, _plan_step, chain=_chain)
            _chain.finalize()
            if pl is not None:
                return pl
        # 3.5a skeleton layer: "generate X from Y [renaming a to b]" is
        #     deterministic copy+rename over the loaded archive - every
        #     output byte is copied from the template or explicitly
        #     substituted; nothing is freely generated. Needs an archive
        #     (the template lives in it) and validates that the result
        #     still parses before emitting anything.
        # Recognition is core_py's grammar, never a local handler module's:
        # the external rebar-code server executes these, so deleting the
        # compatibility copy must not stop the command from being seen.
        _gen = code_commands.generate_command(text)
        _scaf = code_commands.scaffold_command(text)
        if code_commands.code_mode_enabled() and (_gen or _scaf):
            if self.docs is None:
                self._docs_reload()
            if self.docs is None:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "no document archive loaded - say "
                                  "'read the documents in <folder>' first"}
            _files = self.docs["files"]
            _root = self._archive_root()
            # The grammar is the same with or without a vocabulary; the
            # archive's own file list only resolves a mis-copied path/name,
            # so the second parse (now that _files is known) can only make
            # an already-recognised command more faithful.
            _vocab = code_ground.vocab_from_files(_files, root=_root)
            _gen = code_commands.generate_command(text, vocab=_vocab) or _gen
            _scaf = (code_commands.scaffold_command(text, vocab=_vocab)
                     or _scaf)
            _gen_text = (_gen or {}).get("command") or text
            _scaf_text = (_scaf or {}).get("command") or text
            # The external scaffold resolves template names under its own
            # repository unless it is told the tree they really live in: the
            # loaded archive's source. A source that is not one directory
            # (several folders, a pasted text) has no single tree to name, so
            # the server keeps its default.
            _template_root = _root
            if _scaf:
                # rebar-code: CEGIS repair - when the tree gate names a
                # renamed token, drop the offending segment and re-verify
                # (terminates: each pass removes >= 1 segment); then L5 -
                # run the tree's own tests when it carries any
                def _local_scaffold():
                    try:
                        import rebar_code
                    except ImportError:
                        return None
                    sk = rebar_code.scaffold_cegis(_files, _scaf_text)
                    if (isinstance(sk, dict) and sk.get("status") == "done"
                            and isinstance(sk.get("gate"), dict)
                            and not sk["gate"].get("error")):
                        tests = rebar_code.verify_tests(
                            sk.get("output") or {})
                        if tests == "na":
                            # no tests in the tree: synthesize and run them
                            # (bounded, characterization only)
                            tests = rebar_code.verify_generated_tests(
                                sk.get("output") or {})
                        sk["gate"]["tests"] = tests
                    return sk
                sk = self._code_mode("scaffold", _scaf_text, files=_files,
                                     template_root=_template_root,
                                     local=_local_scaffold)
            else:
                def _local_generate():
                    try:
                        import skeleton
                    except ImportError:
                        return None
                    return skeleton.generate(_files, _gen_text)
                # code_generate in rebar-code discovers shapes in a tree and
                # optionally fills their slots; it does not stamp one template
                # file with a rename map. Sending this turn there would answer
                # a different request, so the compatible executor runs even
                # when a server is configured (and REBAR_CODE_LOCAL=0 can
                # still refuse it).
                sk = self._code_mode(
                    "generate", _gen_text, files=_files,
                    local=_local_generate,
                    local_only=True)
            if sk is not None:
                return sk
        # 3.5b-pr model (rebar-pr): PR assistance and maintainer triage over
        #     the repository behind the loaded archive. git is READ-ONLY
        #     here (diff/status/show/ls-files/rev-parse only - never any
        #     write, stage, commit or checkout): 'what changed [since
        #     <ref>]' gives a grounded diff summary with AST function
        #     changes, 'review my changes' scopes the review engines to
        #     lines this diff actually touches, 'what needs review' ranks
        #     files by deterministic risk, 'todo list' inventories
        #     TODO/FIXME markers.
        try:
            import rebar_pr  # noqa: F401
        except ImportError:
            pass
        return None


    def _v2_candidates(self, text, r):
        """Routed tool (if any) + nearest dense siblings, for the v2 prompt."""
        from organ import dense_route as _dr
        names = tuple(sorted(self.tools))
        if getattr(self, "_v2_idx_key", None) != names:
            self._v2_idx = _dr.build_index(self.tools)
            self._v2_idx_key = names
        q = _dr.embed_text((text or "").lower())
        ranked = sorted((( _dr.cosine(q, emb), name)
                         for name, emb in self._v2_idx.items()),
                        reverse=True)
        cand = []
        routed = r.get("tool") if isinstance(r, dict) else None
        if routed in self.tools:
            cand.append(self.tools[routed])
        for _score, name in ranked:
            if len(cand) >= 5:
                break
            if name not in {c["name"] for c in cand}:
                cand.append(self.tools[name])
        return cand

    def _v2_facts(self):
        from core_py.shared_words import base_date
        base = base_date()
        facts = "date: %s %s; locale: en-US" % (base.isoformat(),
                                                base.strftime("%a"))
        # The selected reasoning context rides the same facts line the
        # decoder already reads, bounded and source-tagged. Empty when the
        # lane is off or nothing was selected, so the prompt is unchanged.
        try:
            from organ import fused_core as _fc
            bundle = getattr(self, "_fused_bundle", None)
            if bundle is not None and _fc.on("slots"):
                # Fused encoding: the same turn's values, evidence, memory
                # and checks as typed slots instead of prose. It is shorter
                # on purpose - the decoder's attention window is 128 bytes,
                # so the compact line is the part it can actually read.
                line = _fc.facts_line(bundle)
            else:
                from core_py import reason_context as _rc
                line = _rc.facts_line(getattr(self, "_reason_ctx", None))
        except Exception:
            line = ""
        return facts + ("; " + line if line else "")

    def _fused_hop_retriever(self):
        """A ``retrieve(query, spent)`` over this turn's owner-tagged items.

        The items are the ones reason_context already selected for the turn,
        so a hop can only read what the first hop could: ``select`` drops
        another owner's item again, and ``from_envelope`` re-checks the owner.
        Spent source ids are removed before selection, so a hop never re-packs
        the document an earlier hop used. None means the turn holds nothing to
        re-select, and the chain then runs its one-shot decode.
        """
        from core_py import reason_context as _rc
        from organ import fused_context as _fc
        envelope = getattr(self, "_reason_ctx", None)
        items = tuple(getattr(envelope, "items", ()) or ())
        if not items:
            return None
        user = _rc.owner_for(self)

        def retrieve(query, spent=()):
            spent = set(spent or ())
            kept = [i for i in items if i.source_id not in spent]
            if not kept:
                return None
            env = _rc.select(query, kept, user=user)
            return _fc.from_envelope(env, user=user, query=query) or None

        return retrieve

    def _intent_fallback(self, text, r):
        # decision events ride on the response as "fallback_trace"; the
        # API keeps the last one so "why" can show the full path: what
        # the doorman refused, what the decoder proposed, what the
        # gates said. The model's thinking is inspectable, not hidden.
        trace = _LiveTrace(self._on_event)
        # A bundle belongs to one turn: never let a previous turn's typed
        # slots (another owner's, an earlier question's) reach this prompt.
        self._fused_bundle = None
        if self._in_fallback:
            return r
        allowed_reasons = ("no_tool", "no_action",
                           "no_subject", "no_value",
                           "action_not_allowed",
                           # a noun that resolved
                           # ambiguously or not at all
                           # ("mark mlik as bought") and a
                           # value that failed to parse
                           # ("as bouht") are both
                           # one-typo repairs the decoder
                           # can propose; the copy gate
                           # still screens the proposal,
                           # and a true ambiguity proposes
                           # the input verbatim, which the
                           # fallback skips
                           "ambiguous",
                           "unsupported_field")
        if getattr(self, "_wrapper_stripped", False):
            # After a long polite wrapper is peeled off, rule routing can
            # still miss the shortened request as no_record/nonexistent.
            # Let the decoder propose a canonical repair; the copy gate and
            # replay still decide whether it is safe to execute.
            allowed_reasons += ("no_record", "nonexistent")
        if (r.get("status") != "abstain"
                or r.get("reason") not in allowed_reasons):
            return r
        trace.append({"step": "doorman", "verdict": "abstain",
                      "reason": r.get("reason"),
                      "detail": r.get("detail")})
        # these exact words were repaired and accepted here before, so the
        # repairer is not asked again. The lesson is replayed against the store
        # as it stands now, which costs nothing and cannot be right by accident.
        # It is skipped when the owner has said where this question belongs:
        # their instruction is read before routing, and a lesson the model
        # earned may not overturn it.
        known = None if self._route_correction else self._learned_repair(text)
        if known:
            kept = self._replay_repair(text, known)
            if kept is not None:
                trace.append({"step": "learned repair",
                              "verdict": "answered from the repair these words "
                                         "earned last time",
                              "proposal": known})
                kept["fallback_trace"] = trace
                return kept
            trace.append({"step": "learned repair",
                          "verdict": "the stored repair no longer answers, so "
                                     "it was forgotten and the repairer asked"})
        _decoded = self._fallback_decoder_phase(text, r, trace)
        if isinstance(_decoded, dict):
            return _decoded
        (prop, _hook_changed, _allowed, _tmpls, _fused,
         _decode_once, _floor, _decode_tmpls, intent_decoder) = _decoded
        prop, _fixes = self._fallback_hybrid_phase(
            text, r, trace, prop, _hook_changed, _allowed, _tmpls, _fused,
            _decode_once, _floor, _decode_tmpls, intent_decoder)
        return self._fallback_replay_phase(text, r, trace, prop, _fixes,
                                           _tmpls)
    def _fallback_decoder_phase(self, text, r, trace):
        """Decoder proposal through display; a dict is a final response."""
        if os.environ.get("REBAR_DECODER") != "1":
            # the repairer is not here, so a dead end gets a question instead
            # of nothing: the words may be one slip from a name that IS on the
            # list. Only a name-shaped failure qualifies - a missing value is
            # not something a near-miss name can fix.
            gp = (self._guess_pending(r.get("tool"), text)
                  if r.get("reason") in ("no_subject", "ambiguous") else None)
            r["fallback_trace"] = trace + [
                {"step": "intent decoder", "verdict": "disabled"}]
            if gp is not None:
                gp["fallback_trace"] = trace + [
                    {"step": "intent decoder", "verdict": "disabled"},
                    {"step": "guess", "verdict": "asked about the one name "
                                                 "these words are a slip from"}]
                return gp
            return r
        try:
            try:
                import intent_decoder
            except ImportError:
                intent_decoder = _ABSENT
            if not intent_decoder.available():
                gp = (self._guess_pending(r.get("tool"), text)
                      if r.get("reason") in ("no_subject", "ambiguous")
                      else None)
                r["fallback_trace"] = trace + [
                    {"step": "intent decoder",
                     "verdict": "no checkpoint loaded"}]
                if gp is not None:
                    gp["fallback_trace"] = trace + [
                        {"step": "intent decoder",
                         "verdict": "no checkpoint loaded"},
                        {"step": "guess", "verdict": "asked about the one name "
                                                     "these words are a slip "
                                                     "from"}]
                    return gp
                return r
            self._funnel("attempted")
            _tmpls = None
            _specs0 = []
            try:
                # Live registry-derived canonical templates (benchmarks
                # step 3): constrained decode over battery-only shapes
                # forces new-tool turns into wrong canonicals. Cached on
                # the controller, rebuilt when the registry changes;
                # shared with the hybrid repair below.
                from organ.hybrid import templates_from_specs as _tfs0
                from organ.decoder import battery_templates as _bt0
                _specs0 = (getattr(self, "registry", {}) or {}).get("tools") or []
                _key0 = tuple((s.get("name"), s.get("version"),
                               hash(str(s.get("phrasing"))),
                               hash(str(sorted((s.get("fields") or {}).items()))))
                              for s in _specs0 if isinstance(s, dict))
                _cache0 = getattr(self, "_hybrid_tmpl_cache", None)
                if _cache0 is None or _cache0[0] != _key0:
                    _tmpls = _bt0() + _tfs0(_specs0)
                    self._hybrid_tmpl_cache = (_key0, _tmpls)
                else:
                    _tmpls = _cache0[1]
            except Exception:
                _tmpls = None
            try:
                from organ.contract import allowed_templates as _allowed_templates
                _allowed = _allowed_templates(text, r, _tmpls or [], _specs0)
            except Exception as e:
                r["fallback_trace"] = trace + [
                    {"step": "contract", "verdict": "error: %s" % e}]
                return r
            if not _allowed:
                self._funnel("family_rejected")
                trace.append({"step": "contract",
                              "verdict": "no compatible command family"})
                r["fallback_trace"] = trace
                return r
            _tmpls = _allowed
            _fused = None
            _decode_tmpls = _tmpls
            # Fused core (organ/fused_core.py): this turn's typed values,
            # evidence, memory and verification results as one bundle. The
            # grammar mode narrows the contract's shortlist to the values the
            # bundle already carries, so the decode cannot leave them. A
            # failure here leaves the deterministic path untouched.
            try:
                from organ import fused_core as _fc
                if _fc.active():
                    _fused = _fc.bundle_for(
                        self, text, r, getattr(self, "_reason_ctx", None))
                    self._fused_bundle = _fused
                    if _fc.on("grammar") and _fused:
                        _special = _fc.specialize(_decode_tmpls, _fused)
                        if _special and _special != _decode_tmpls:
                            trace.append({
                                "step": "fused grammar",
                                "verdict": "typed values from this turn "
                                           "narrowed the grammar",
                                "templates": len(_decode_tmpls),
                                "specialized": len(_special)})
                            _decode_tmpls = _special
            except Exception as _why:
                _fused = None
                _decode_tmpls = _tmpls
                trace.append({"step": "fused core",
                              "verdict": "error: %s" % _why})

            # Deep fusion (organ/fused_decode.py): the typed organ context
            # rides the decode as an extra argument. The envelope built this
            # turn is preferred; a turn with no reasoning lane still fuses the
            # result it already has. None keeps the call byte-identical.
            _fused_ctx = getattr(self, "_fused_ctx", None)
            if _fused_ctx is None:
                try:
                    from organ import fused_context as _fused_mod
                    if _fused_mod.enabled():
                        _fused_ctx = _fused_mod.from_result(r, query=text)
                except Exception:
                    _fused_ctx = None

            # Per-hop fused decoding (organ/fused_decode.py, mode "hops"):
            # the decoder may retrieve again between its own steps. The seed
            # is the bundle just built, the turn's fused context and the
            # result; the retriever re-selects from the same owner-tagged
            # envelope, so a hop can only read what this turn could read.
            # The product chain below owns the hops when it is enabled, so
            # the two never nest.
            _chain_hops_n = _chain_hops()
            _hop_ctx, _hop_retrieve, _hop_max = None, None, None
            try:
                from organ import fused_decode as _fd
                if _chain_hops_n < 2 and _fd.on("hops"):
                    from organ import fused_context as _fctx
                    _parts = []
                    if _fused:
                        _parts.append(_fctx.from_bundle(
                            _fused, user=_turn_owner(self), query=text))
                    if _fused_ctx:
                        _parts.append(_fused_ctx)
                    _parts.append(_fctx.from_result(r, query=text))
                    _hop_ctx = _fctx.merge(*_parts) if _parts else None
                    if _hop_ctx:
                        _hop_retrieve = self._fused_hop_retriever()
                        _hop_max = _fd.hop_limit()
                        trace.append({
                            "step": "fused hops",
                            "verdict": "per-hop retrieval enabled",
                            "fields": len(_hop_ctx.fields),
                            "max_hops": _hop_max,
                            "retrieve": _hop_retrieve is not None})
            except Exception as _why:
                _hop_ctx, _hop_retrieve, _hop_max = None, None, None
                trace.append({"step": "fused hops",
                              "verdict": "error: %s" % _why})

            def _decode_once(_templates, _hop=None):
                _kw = {"templates": _templates,
                       "on_token": getattr(self, "_on_token", None)}
                if _hop is not None:
                    _kw["fused"] = _hop
                    if _hop_retrieve is not None:
                        _kw["retrieve"] = _hop_retrieve
                        _kw["max_hops"] = _hop_max
                if os.environ.get("REBAR_DECODER_V2") == "1" \
                        and hasattr(intent_decoder, "decode_prompt"):
                    from organ.render import build_prompt as _bp
                    _prompt = _bp(text, self._v2_candidates(text, r),
                                  facts=self._v2_facts())
                    try:
                        return intent_decoder.decode_prompt(_prompt, **_kw)
                    except TypeError:
                        _kw.pop("fused", None)
                        _kw.pop("retrieve", None)
                        _kw.pop("max_hops", None)
                        try:
                            return intent_decoder.decode_prompt(_prompt, **_kw)
                        except TypeError:
                            return intent_decoder.decode_prompt(
                                _prompt,
                                on_token=getattr(self, "_on_token", None))
                try:
                    return intent_decoder.decode(text, **_kw)
                except TypeError:
                    _kw.pop("fused", None)
                    _kw.pop("retrieve", None)
                    _kw.pop("max_hops", None)
                    try:
                        return intent_decoder.decode(text, **_kw)
                    except TypeError:
                        return intent_decoder.decode(text)

            # Deep fusion's hop chain: when opted in and this turn has a
            # fused context, decode hop by hop, bridging each grounded value
            # into the next organ query and never re-packing a spent source.
            # The chain's last proposal is used only when it exists; any
            # failure falls back to the one-shot decode below. It takes
            # precedence over the per-hop mode, so a turn never runs both.
            prop = None
            if _chain_hops_n >= 2:
                if _fused_ctx is not None:
                    try:
                        from core_py import reason_context as _rc
                        _chain_user = _rc.owner_for(self)
                    except Exception:
                        _chain_user = getattr(self, "user", "default")
                    prop, _chain_ctx, _chain_note = _run_chain(
                        lambda _c: _decode_once(_decode_tmpls, _c),
                        _fused_ctx,
                        _chain_retrieve(self, _chain_user,
                                        getattr(self, "session_id", None)),
                        _chain_hops_n)
                    trace.append(dict(_chain_note, step="fusion chain"))
                    if _chain_ctx is not None:
                        self._fused_ctx = _chain_ctx
                else:
                    trace.append({"step": "fusion chain", "enabled": True,
                                  "hops": 0, "fallback": "no fused context"})
            if not prop:
                prop = _decode_once(
                    _decode_tmpls,
                    _fused_ctx if _chain_hops_n >= 2
                    else (_hop_ctx if _hop_ctx is not None else _fused_ctx))
            if prop:
                self._turn_trace = getattr(intent_decoder, "last_trace",
                                           lambda: None)()
                self._funnel("proposed")
            # Deep fusion's verdict rides the same decision trace: which
            # fields matched, how many memory rows were injected, or why the
            # fused arm ran the baseline instead.
            _ft = getattr(intent_decoder, "last_fusion_trace", lambda: None)()
            if _ft:
                trace.append(dict(_ft, step="fusion"))
            if _ft:
                trace.append(dict(_ft, step="fusion"))
        except Exception as e:
            sys.stderr.write("rebar intent decoder failed: %s\n" % e)
            r["fallback_trace"] = trace + [
                {"step": "intent decoder", "verdict": "error: %s" % e}]
            return r
        _conf = getattr(intent_decoder, "last_confidence", lambda: None)()
        _raw_floor = os.environ.get("REBAR_DECODER_MIN_CONFIDENCE")
        if _raw_floor is None or not str(_raw_floor).strip():
            _floor = 0.98
        else:
            try:
                _floor = float(_raw_floor)
            except (TypeError, ValueError):
                _floor = 0.98   # a malformed floor must not disable the gate
        _low = _conf is not None and _conf < _floor
        if not prop or prop.strip().lower() == text.strip().lower() or _low:
            self._funnel("low_conf" if _low else "no_proposal")
            self._capture_event(text, r.get("reason"), "no_proposal")
            trace.append({"step": "intent decoder",
                          "verdict": ("proposal scored %.2f, below the "
                                      "confidence floor" % _conf if _low
                                      else "no proposal for this phrasing")})
            # the repairer has nothing, so the dead end becomes a question:
            # the words may be one slip from a name that IS on the list
            gp = (self._guess_pending(r.get("tool"), text)
                  if r.get("reason") in ("no_subject", "ambiguous") else None)
            if gp is not None:
                gp["fallback_trace"] = trace + [
                    {"step": "guess", "verdict": "asked about the one name "
                                                 "these words are a slip from"}]
                return gp
            r["fallback_trace"] = trace
            return r
        _ctx = getattr(self, "_active_ctx", None)
        _hook_changed = False
        if _ctx is not None and self._hooks_snapshot():
            _ctx.proposal = prop
            _ctx.confidence = _conf
            self._fire("on_repair", _ctx)
            if _ctx.proposal and _ctx.proposal != prop:
                _hook_changed = True
                prop = _ctx.proposal
                trace.append({"step": "intent decoder",
                              "verdict": "proposal rewritten by hook",
                              "proposal": prop})
        _shown = {"step": "intent decoder", "verdict": "proposed",
                  "proposal": prop}
        if _conf is not None:
            _shown["confidence"] = round(_conf, 3)
        trace.append(_shown)
        return (prop, _hook_changed, _allowed, _tmpls, _fused,
                _decode_once, _floor, _decode_tmpls, intent_decoder)
    def _fallback_hybrid_phase(self, text, r, trace, prop, _hook_changed,
                              _allowed, _tmpls, _fused, _decode_once, _floor,
                              _decode_tmpls, intent_decoder):
        """Fused selection/verification, hybrid repair and fusion vetoes."""
        try:
            from organ import fused_core as _fc
            _fused_now = _fused
            if _fused_now is not None and prop:
                if _fc.on("select"):
                    _picked, _decisions = _fc.select(
                        _fused_now, prop, _allowed or _tmpls or [],
                        context=text)
                    if _decisions:
                        trace.append({
                            "step": "fused select",
                            "verdict": "re-picked %d value(s) from typed "
                                       "candidates" % len(_decisions),
                            "decisions": _decisions, "proposal": _picked})
                        prop = _picked
                if _fc.on("verify"):
                    _fv = _fc.verify(_fused_now, prop, _allowed or _tmpls or [],
                                     source=text)
                    trace.append({
                        "step": "fused verify",
                        "verdict": "ok" if _fv.get("ok") else
                                   "rejected - %s" % _fv.get("reason"),
                        "proposal": prop,
                        "slots": _fv.get("slots") or []})
                    if not _fv.get("ok") and _decode_tmpls is not _allowed:
                        _kept_bundle = self._fused_bundle
                        self._fused_bundle = None
                        try:
                            prop = _decode_once(_allowed)
                        finally:
                            self._fused_bundle = _kept_bundle
                        # The confidence floor already passed once; the
                        # fallback decode is a different generation and must
                        # pass it too, or the fused path would be a way around
                        # the gate the deterministic path enforces.
                        _conf2 = getattr(intent_decoder, "last_confidence",
                                         lambda: None)()
                        if _conf2 is not None and _conf2 < _floor:
                            prop = ""
                        trace.append({
                            "step": "fused fallback",
                            "verdict": "the fused proposal did not verify; "
                                       "decoded again under the contract's "
                                       "own grammar",
                            "proposal": prop})
        except Exception as _why:
            trace.append({"step": "fused core",
                          "verdict": "error: %s" % _why})
        _fixes = []
        _pre_hybrid = prop
        # A hook-rewritten proposal is judged as written by the copy gate
        # below: hybrid-rescuing it into a grounded span would defeat the
        # re-validation hooks exist under (hooks_test BadRepair gate).
        if os.environ.get("REBAR_HYBRID", "1") == "1" and not _hook_changed:
            # Hybrid slot filling (organ/hybrid.py): a slot value the model
            # generated but the person never wrote is re-picked as a verbatim
            # span of the person's own words, scored by the template literal
            # that follows the slot and by proximity to the model's value.
            # The copy gate below still validates the result; a failure here
            # passes the proposal through untouched.
            try:
                from organ.hybrid import repair as _hybrid_repair
                from organ.decoder import battery_templates as _bt
                _prefer = set()
                _tspec = (getattr(self, "tools", {}) or {}).get(
                    r.get("tool") or "")
                if isinstance(_tspec, dict):
                    for _kind in ("specific", "generic"):
                        for _n in ((_tspec.get("nouns") or {}).get(_kind)
                                   or []):
                            _prefer.update(str(_n).lower().split())
                # Opt-in fusion (organ/fusion.py, mode "score"): the organ
                # proposes the spans, the model scores each candidate
                # continuation under the same checkpoint, and the joint score
                # picks. A candidate carrying template syntax is not scorable
                # as a literal, so it is left to the heuristic.
                _scorer = None
                try:
                    from organ import fusion as _fusion
                    if _fusion.on("score"):
                        def _scorer(_prefix, _suffix, _span):
                            _tmpl = _prefix + _span
                            if "{" in _tmpl or "}" in _tmpl:
                                return -10.0
                            intent_decoder.decode(text, templates=[_tmpl])
                            _c = intent_decoder.last_confidence()
                            if os.environ.get("REBAR_FUSION_TRACE"):
                                sys.stderr.write(
                                    "fusion score %r -> %s\n"
                                    % (_span, _c))
                            return _c if _c is not None else -10.0
                except Exception:
                    _scorer = None
                _new, _fixes = _hybrid_repair(
                    text, prop, _tmpls or _bt(), prefer=_prefer,
                    scorer=_scorer)
                if _fixes:
                    prop = _new
                    self._funnel("hybrid_repaired", len(_fixes))
                    trace.append({"step": "hybrid slots",
                                  "verdict": "re-picked %d value(s) verbatim "
                                             "from your words" % len(_fixes),
                                  "proposal": prop})
            except Exception:
                pass
        # Opt-in organ-model fusion (organ/fusion.py, mode "consistency"):
        # the model scores the sentence it proposed and the repaired one, and
        # a repair the model reads as less likely than the proposal it replaced
        # is cancelled. The organ's boundary/proximity signals and the copy gate
        # can agree on a span the model itself would not have written.
        if _fixes:
            try:
                from organ import fusion as _fusion
                if _fusion.on("consistency"):
                    def _sentence_conf(_s):
                        intent_decoder.decode(text, templates=[_s])
                        _c = intent_decoder.last_confidence()
                        return -1.0 if _c is None else float(_c)
                    _c_old = _sentence_conf(_pre_hybrid)
                    _c_new = _sentence_conf(prop)
                    if os.environ.get("REBAR_FUSION_TRACE"):
                        sys.stderr.write(
                            "fusion consistency %.4f -> %.4f (%r -> %r)\n"
                            % (_c_old, _c_new, _pre_hybrid, prop))
                    if _c_new < _c_old:
                        prop = _pre_hybrid
                        trace.append({"step": "fusion consistency",
                                      "verdict": "the model scores the "
                                                 "repaired sentence lower; "
                                                 "repair cancelled",
                                      "proposal": prop})
                        _fixes = []
            except Exception:
                pass
        # Opt-in organ-model fusion (organ/fusion.py): the span selector can
        # re-pick a value that duplicates another slot the model already
        # filled ("my wifi is wifi"). Each value is grounded and each span is
        # verbatim, so neither the copy gate nor the selector can see the
        # disagreement alone; the joint check cancels the repair and leaves
        # the model's own proposal for the gates.
        if _fixes:
            try:
                from organ import fusion as _fusion
                if _fusion.on("veto") and _fusion.duplicate_after_repair(
                        _pre_hybrid, prop, _tmpls or []):
                    prop = _pre_hybrid
                    trace.append({"step": "fusion veto",
                                  "verdict": "a re-picked value duplicated "
                                             "another slot; repair cancelled",
                                  "proposal": prop})
                    _fixes = []
            except Exception:
                pass
        return prop, _fixes
    def _fallback_replay_phase(self, text, r, trace, prop, _fixes, _tmpls):
        """Contract/copy gates, cross-tool guard and replay of the repair."""
        if hasattr(self, "_restore_user_names"):
            prop = self._restore_user_names(text, prop)
        try:
            from organ.contract import verify_proposal as _verify_proposal
            _verdict = _verify_proposal(text, prop, _tmpls or [])
        except Exception as e:
            _verdict = {"ok": False, "reason": "contract error: %s" % e}
        if not _verdict.get("ok"):
            self._funnel("contract_rejected")
            self._capture_event(text, r.get("reason"), "contract_rejected", prop)
            trace.append({"step": "contract",
                          "verdict": "rejected - %s" % _verdict.get("reason"),
                          "proposal": prop})
            gp = (self._guess_pending(r.get("tool"), text)
                  if r.get("reason") in ("no_subject", "ambiguous") else None)
            if gp is not None:
                gp["fallback_trace"] = trace + [
                    {"step": "guess", "verdict": "asked about the one name "
                                                 "these words are a slip from"}]
                return gp
            r["fallback_trace"] = trace
            return r
        trace.append({"step": "contract",
                      "verdict": "ok - %s" % _verdict.get("family"),
                      "proposal": prop})
        if not self._copy_ok(text, prop):
            self._funnel("gate_rejected")
            self._capture_event(text, r.get("reason"), "copy_rejected", prop)
            trace.append({"step": "copy gate",
                          "verdict": "rejected - the proposal invents, drops "
                                     "or mangles your words"})
            # a rejected repair leaves the same dead end a missing one does,
            # so the same question is the honest answer
            gp = (self._guess_pending(r.get("tool"), text)
                  if r.get("reason") in ("no_subject", "ambiguous") else None)
            if gp is not None:
                gp["fallback_trace"] = trace + [
                    {"step": "guess", "verdict": "asked about the one name "
                                                 "these words are a slip from"}]
                return gp
            r["fallback_trace"] = trace
            return r
        self._funnel("adopted")
        trace.append({"step": "copy gate",
                      "verdict": "ok - the proposal only echoes your words"})
        # before replaying: when these words are one slip from exactly one name
        # already on the list and the repair is not that name, the repair is
        # choosing between two plausible answers. That choice is the person's,
        # so ask first rather than write the wrong one quietly.
        gp = (self._ask_about_the_near_name(r.get("tool"), text, prop)
              if r.get("reason") in ("no_subject", "ambiguous") else None)
        if gp is not None:
            self._capture_event(text, r.get("reason"), "name_disagreement", prop)
            trace.append({"step": "replay",
                          "verdict": "asked first - the words are one slip "
                                     "from a name on your list and the repair "
                                     "lands on another"})
            gp["fallback_trace"] = trace
            return gp
        # the owner's instruction is read before the replay, because replaying
        # runs _handle again and that call reassigns the correction slot: read
        # afterwards it looks like there was never one.
        owner_tool = (self._route_correction or {}).get("tool")
        claimed = owner_tool or self._claimed_tool(text)
        prop_claimed = self._claimed_tool(prop)
        if claimed and prop_claimed and prop_claimed != claimed:
            # refused BEFORE replay: executing first would already have
            # written the wrong tool's record (or left its pending live)
            # while the turn reported the original abstention
            self._capture_event(text, r.get("reason"), "cross_tool", prop,
                           replay={"status": "refused_pre_execution",
                                   "tool": prop_claimed})
            trace.append({"step": "replay",
                          "verdict": "abstained - the words point at %s, "
                                     "and this repair would use the %s "
                                     "tool" % (claimed, prop_claimed)})
            r["fallback_trace"] = trace
            return r
        _saved_pending = self.pending
        self._in_fallback = True
        # Values the hybrid pass re-picked verbatim are trusted as named
        # on replay: _novel_noun would otherwise re-refuse them as
        # near-miss typos (miel ~ milk), undoing the repair downstream.
        self._hybrid_values = {w for _o, n in (_fixes or [])
                               for w in n.lower().split()}
        try:
            r2 = self._handle(prop)
        finally:
            self._in_fallback = False
            self._hybrid_values = set()
        if r2.get("status") != "abstain":
            if claimed and r2.get("tool") and r2.get("tool") != claimed:
                self.pending = _saved_pending  # belt: no wrong-tool pending survives
                # a repair may fix a typo, but it may not answer a request
                # that pointed at one tool with a different one
                self._capture_event(text, r.get("reason"), "cross_tool", prop,
                               replay={"status": r2.get("status"),
                                       "tool": r2.get("tool")})
                trace.append({"step": "replay",
                              "verdict": "abstained - the words point at %s, "
                                         "and this repair would use the %s "
                                         "tool" % (claimed, r2.get("tool"))})
                r["fallback_trace"] = trace
                return r
            # an accepted repair just taught the gate which words were
            # phrasing: the request was answered without them, so they named
            # no value. Learned, never enumerated.
            self._learn_phrasing(text, prop)
            # and the sentence itself is kept, so the same words never cost a
            # second look at the model
            self._remember_repair(text, prop, r2.get("tool"))
            self._capture_event(text, r.get("reason"), "accepted", prop,
                           replay={"status": r2.get("status"),
                                   "tool": r2.get("tool"),
                                   "action": r2.get("action")})
            trace.append({"step": "replay", "verdict": "%s - %s.%s" % (
                r2.get("status"), r2.get("tool"), r2.get("action"))})
            r2["fallback_trace"] = trace
            r2["proposed_by"] = "rebar_intent"
            r2["original"] = text
            return r2
        self._capture_event(text, r.get("reason"), "rejected", prop,
                            replay={"status": "abstain",
                                    "reason": r2.get("reason")})
        if r2.get("reason") == "access_denied":
            # a denial is not a phrasing problem and must never be reported as
            # one: the repair WAS understood and the policy forbade it, so the
            # policy's own answer is the answer, with the path that produced it
            trace.append({"step": "replay",
                          "verdict": "denied by policy - the repair is "
                                     "understood, the access rule forbids it"})
            r2["fallback_trace"] = trace
            return r2
        trace.append({"step": "replay",
                      "verdict": "abstained (%s) - the repaired phrasing "
                                 "still fails a gate, so the original "
                                 "refusal stands" % r2.get("reason")})
        r["fallback_trace"] = trace
        return r
