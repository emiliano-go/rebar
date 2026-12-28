"""Fallback (ToolCtl mixin)."""
from core_py.loud import fell_back as _fell_back
import os
import re


from core_py.shared import _ABSENT
from core_py import code_commands
from core_py import code_ground

from trace_render import _LiveTrace  # noqa: E402,F401
from core_py.shared import _without_date

def _turn_owner(ctl):
    """The person this turn's context belongs to (org workspace otherwise)."""
    try:
        from core_py import reason_context as _rc
        return _rc.owner_for(ctl)
    except Exception:
        _fell_back()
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
        # PR assistance and maintainer triage are handled by the doorman's
        # code gate (core_py/handle_gates.py), not by the fallback.
        return None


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
        # The legacy 3M byte-level intent decoder is retired: there is no
        # arm to repair an abstention any more. The deterministic path keeps
        # the learned repairs above, and the 150M organ stack answers through
        # its own pipeline; an unreadable request stays a refusal with the
        # reason the doorman gave.
        r["fallback_trace"] = trace + [
            {"step": "intent decoder", "verdict": "retired"}]
        return r
