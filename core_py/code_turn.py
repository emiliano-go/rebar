"""Code commands: one implementation for the loop move and the old pipeline.

The command grammar itself lives in `core_py.code_commands`; this mixin only
runs those commands through the configured code executor / local fallback.
"""
from __future__ import annotations

from core_py.shared import _ABSENT
from core_py import code_commands
from core_py import code_ground

_REBAR_PR = None


class CodeTurnMixin:
    def _code_commands_look_like(self, text):
        """Whether any code-command recognizer claims this text, without running it."""
        if code_commands.code_mode_enabled() and (
                code_commands.outline_command(text) is not None
                or code_commands.review_command(text) is not None
                or code_commands.generate_command(text) is not None
                or code_commands.scaffold_command(text) is not None):
            return True
        try:
            import rebar_pr
            if (rebar_pr.PR_REVIEW_RE.search(text)
                    or rebar_pr.DIFF_RE.search(text)
                    or rebar_pr.TRIAGE_RE.search(text)
                    or rebar_pr.TODO_RE.search(text)):
                return True
        except ImportError:
            pass
        try:
            import rebar_dev
            import rebar_hunt
            if (rebar_dev.MERGE_RE.search(text)
                    or rebar_dev.TEST_RE.search(text)
                    or rebar_dev.DEBUG_RE.search(text)
                    or rebar_dev.DOCINV_RE.search(text)
                    or rebar_hunt.HUNT_RE.search(text)):
                return True
        except ImportError:
            pass
        return False

    def _code_commands_a(self, text):
        """Skeleton commands: generate/scaffold from a loaded archive."""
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
            _vocab = code_ground.vocab_from_files(_files, root=_root)
            _gen = code_commands.generate_command(text, vocab=_vocab) or _gen
            _scaf = (code_commands.scaffold_command(text, vocab=_vocab)
                     or _scaf)
            _gen_text = (_gen or {}).get("command") or text
            _scaf_text = (_scaf or {}).get("command") or text
            _template_root = _root
            if _scaf:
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
                sk = self._code_mode(
                    "generate", _gen_text, files=_files,
                    local=_local_generate,
                    local_only=True)
            if sk is not None:
                return sk
        return None

    def _code_commands_b(self, text):
        """PR/dev/outline/review commands on the code server or locally."""
        global _REBAR_PR
        if _REBAR_PR is not None:
            rebar_pr = _REBAR_PR
        else:
            try:
                import rebar_pr as _rpr_mod
                _REBAR_PR = _rpr_mod
                rebar_pr = _rpr_mod
            except ImportError:
                rebar_pr = _ABSENT
        if (rebar_pr.PR_REVIEW_RE.search(text)
                or rebar_pr.DIFF_RE.search(text)
                or rebar_pr.TRIAGE_RE.search(text)
                or rebar_pr.TODO_RE.search(text)):
            _deny = self._path_request_denied(
                text, root=self._archive_root(),
                extra=[(self.docs or {}).get("source")])
            if _deny is not None:
                return {"status": "abstain", "reason": "access_denied",
                        "tool": "code", "action": "review", "note": _deny}
            if self.docs is None:
                self._docs_reload()
            pr = rebar_pr.handle(text,
                                (self.docs or {}).get("source")
                                if self.docs is not None else None)
            if pr is not None:
                return pr
        _oc = (code_commands.outline_command(
                   text, vocab=code_ground.vocab_from_files(
                       (self.docs or {}).get("files"),
                       root=self._archive_root()))
               if code_commands.code_mode_enabled() else None)
        if _oc is not None:
            _files = self.docs["files"] if self.docs is not None else None
            _root = self._archive_root()
            ov = self._code_mode(
                _oc["kind"], _oc.get("command") or text, files=_files,
                path=_oc["path"],
                code=_oc["payload"], root=_root,
                local=lambda: self._local_code("outline", _files,
                                               _oc.get("command") or text))
            if ov is not None and (ov.get("status") == "done"
                                   or _oc["fileish"]):
                return ov
        try:
            import rebar_dev
        except ImportError:
            rebar_dev = _ABSENT
        try:
            import rebar_hunt
        except ImportError:
            rebar_hunt = _ABSENT
        if (rebar_dev.MERGE_RE.search(text) or rebar_dev.TEST_RE.search(text)
                or rebar_dev.DEBUG_RE.search(text)
                or rebar_dev.DOCINV_RE.search(text)
                or rebar_hunt.HUNT_RE.search(text)):
            _deny = self._path_request_denied(
                text, root=self._archive_root(),
                extra=[(self.docs or {}).get("source")])
            if _deny is not None:
                return {"status": "abstain", "reason": "access_denied",
                        "tool": "code", "action": "dev", "note": _deny}
            if self.docs is None:
                self._docs_reload()
            dev = rebar_dev.handle(
                text,
                self.docs["files"] if self.docs is not None else None,
                (self.docs or {}).get("source")
                if self.docs is not None else None)
            if dev is not None:
                return dev
        _rvc = (code_commands.review_command(
                    text, vocab=code_ground.vocab_from_files(
                        (self.docs or {}).get("files"),
                        root=self._archive_root()))
                if code_commands.code_mode_enabled() else None)
        if _rvc is not None:
            if self.docs is None:
                self._docs_reload()
            _files = self.docs["files"] if self.docs is not None else None
            _root = self._archive_root()
            if _files:
                _rvc = (code_commands.review_command(
                            text, vocab=code_ground.vocab_from_files(
                                _files, root=_root)) or _rvc)
            _path = _rvc["path"]
            if _path is None and _rvc["fileish"] and _root:
                _path = _root
            rv = self._code_mode(
                "review", _rvc.get("command") or text, files=_files,
                path=_path,
                code=_rvc["payload"], security=_rvc["security"], root=_root,
                local=lambda: self._local_code("review", _files,
                                               _rvc.get("command") or text))
            if rv is not None and (rv.get("status") == "done"
                                   or _rvc["fileish"]):
                return rv
            if _rvc["payload"]:
                return rv or {"status": "abstain", "reason": "no_tool",
                              "tool": "code", "action": "review",
                              "note": "reviewing a code snippet is not "
                                      "available in this workspace"}
        return None

    def _code_turn(self, text):
        """All code commands, in the engine's own order."""
        from core_py import explain_route
        r = explain_route.early_turn(self, text)
        if r is not None:
            return r
        r = self._code_commands_a(text)
        if r is not None:
            return r
        return self._code_commands_b(text)
