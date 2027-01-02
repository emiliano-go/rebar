"""Fallback (ToolCtl mixin)."""
from core_py.voice_lines import say
import os
import re

from core_py.shared import _without_date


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
        self._extract_state = (fields, ident_text, target_text, since, changes)
        return None

    def _handle_models_a(self, text, low, _raw):
        import rebar_plan
        if rebar_plan.is_plan(text):
            if self.docs is None:
                self._docs_reload()
            if self.docs is None:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": say(None, "refusal.no_document_archive")}

            def _plan_step(t):
                if rebar_plan.is_plan(t):
                    return {"status": "abstain", "reason": "no_tool",
                            "detail": say(None, "refusal.plan_nest")}
                from core_py import subturn
                return subturn.run(self, t)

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
        sk = self._code_commands_a(text)
        if sk is not None:
            return sk
        # PR assistance and maintainer triage are handled by the doorman's
        # code gate (core_py/handle_gates.py), not by the fallback.
        return None
