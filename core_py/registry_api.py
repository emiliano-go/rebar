"""Registry Api (ToolCtl mixin)."""
from core_py import attest, observe
from core_py.loud import fell_back as _fell_back
import copy

from core_py import staging
import json
import os
import re
import sys
import time
import uuid
import tempfile


import contextlib
import hashlib
import threading

from core_py import jsonl
from core_py import rebar_access
from core_py import rebar_window# noqa: F401
from core_py import window_profiles
from core_py import sqlite_store
from core_py import space_acl
from core_py.code_turn import CodeTurnMixin
from core_py.conversation_turn import ConversationTurnMixin
from core_py.shared import BASE_DATE, BUILTIN_SPECS
from core_py.shared import validate_tool
from core_py.voice_lines import say
from core_py import shared as _shared
from core_py.hooks import TurnContext


_TURN_STATE = threading.local()


def _snapshot(records):
    """A per-row shallow copy for a read path.

    `_load` used to deep-copy the whole archive on every read and every cache
    fill. Rows are flat JSON objects and the one nested value the CRUD paths
    keep (a row's `was` history) is replaced, never edited in place, so copying
    the top level already isolates every mutation those paths make. Nested
    containers are shared by contract: a read path reads.
    """
    return [dict(r) for r in records]


def _derived_id(rec):
    """A stable id for a record that was written without one.

    The archive is documented as readable and editable, so the loader may not
    assume an id is there. It hashes the content rather than counting rows,
    because a confirmation can outlive the turn that built it: an edit or a
    delete names the record by id, and a positional id would point at a
    different row once anything above it was removed. Same content, same id, in
    any process and any order.
    """
    body = json.dumps({k: v for k, v in rec.items() if k != "id"},
                      sort_keys=True, default=str)
    return "x" + hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]


def _normalize_ids(records):
    """Ensure every record has a stable, unique id."""
    seen = set()
    for rec in records:
        rid = rec.get("id")
        if not rid:
            rid, n = _derived_id(rec), 1
            while rid in seen:
                n += 1
                rid = "%s-%d" % (_derived_id(rec), n)
            rec["id"] = rid
        seen.add(rec["id"])


AUTOWEB_RE = re.compile(
    r"^(?:auto[\s-]?web|web[\s-]?search[\s-]?on[\s-]?miss)"
    r"[\s:=-]*(on|off|status|toggle)?[.!]?\s*$", re.I)


WINDOW_RE = re.compile(
    r"^(?:window|reach|context[\s-]?(?:window|size)|attention[\s-]?window)"
    r"[\s:=-]*([\w.]+|status)?[.!]?\s*$", re.I)


DOCWINDOW_RE = re.compile(
    r"^(?:doc[\s-]?window|document[\s-]?(?:window|context)|"
    r"context[\s-]?budget|doc[\s-]?budget)"
    r"[\s:=-]*([\w.]+|status)?[.!]?\s*$", re.I)


# The document context window is a harness budget, not the attention window:
# "doc window 32k" says how much evidence a turn may carry, "window 2048"
# says how far the network looks. One regex each, so the two never alias.
DOC_WINDOW_RE = re.compile(
    r"^(?:doc(?:ument)?[\s-]+(?:context[\s-]+)?(?:window|budget|size)"
    r"|context[\s-]+budget)[\s:=-]*(auto|\d+[kmg]?|status)?[.!]?\s*$", re.I)


WRITTEN, READ_AT_ONCE = 5, 24     # words that make a value a text to read; texts read for one question

class RegistryApiMixin(space_acl.SpaceAclMixin, CodeTurnMixin, ConversationTurnMixin):
    def _settings_path(self):
        # workspace-scoped: a test instance (isolated data root) never
        # inherits the choices of the live model, and the switch travels
        # with the user's records
        # An organisation's shared workspace points settings_root at
        # orgs/<id>, so every member and every process reads one set of caps
        # instead of a copy per workspace.
        root = getattr(self, "settings_root", None)
        if root:
            return os.path.join(root, "settings.json")
        return os.environ.get("REBAR_SETTINGS_FILE") or os.path.join(
            self.data, "settings.json")

    def _settings_load(self):
        path = self._settings_path()
        if not os.path.exists(path):        # nothing set yet
            return {}
        with open(path) as fh:
            d = json.load(fh)
        if not isinstance(d, dict):
            raise ValueError("%s does not hold settings" % path)
        return d

    def _settings_save(self, d):
        # settings are a file mutation like any other: a turn that writes
        # them must hold the same cross-process write lock
        try:
            self._mark_write()
            p = self._settings_path()
            parent = os.path.dirname(p) or "."
            os.makedirs(parent, exist_ok=True)
            try:
                mode = os.stat(p).st_mode & 0o777
            except OSError:
                mode = 0o644
            fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".tmp",
                                      dir=parent)
            try:
                with os.fdopen(fd, "w") as fh:
                    json.dump(d, fh, indent=1, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp, mode)
                os.replace(tmp, p)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return True
        except Exception:
            _fell_back()
            return False

    def _autoweb_initial(self):
        st = self._settings_load()
        if "auto_web" in st:
            return bool(st.get("auto_web"))
        return os.environ.get("REBAR_AUTO_WEB", "1") == "1"

    def _autoweb_result(self):
        return {"status": "done", "tool": "settings", "action": "edit",
                "auto_web": bool(self._auto_web),
                "value": "on" if self._auto_web else "off"}

    def _autoweb_cmd(self, text):
        """'autoweb on|off|status' -> a settings result, else None.

        The composer chip submits exactly this line, so the chip and the
        typed form share one code path and one persisted state."""
        m = AUTOWEB_RE.match((text or "").strip())
        if not m:
            return None
        want = (m.group(1) or "").lower()
        if want == "status":
            return self._autoweb_result()
        if want == "on":
            self._auto_web = True
        elif want == "off":
            self._auto_web = False
        else:  # bare 'autoweb' / 'autoweb toggle'
            self._auto_web = not self._auto_web
        st = self._settings_load()
        st["auto_web"] = self._auto_web
        self._settings_save(st)
        return self._autoweb_result()

    def _window_result(self):
        attention = rebar_window.profile(self.data)
        document = rebar_window.document(self.data)
        return {"status": "done", "tool": "settings", "action": "edit",
                "window": attention["window"],
                "profile": attention["profile"],
                "trained": attention["trained"],
                "extrapolated": attention["extrapolated"],
                "available": attention.get("available", True),
                "error": attention.get("error") or "",
                "source": attention.get("source"),
                "checkpoint": attention.get("ckpt"),
                "dump": attention.get("dump"),
                "dumpPresent": attention.get("dump_present"),
                "docWindow": document["bytes"],
                "docProfile": document["profile"],
                "value": str(attention["window"]),
                "note": rebar_window.describe(self.data)}

    def _window_cmd(self, text):
        """'window 2k' / 'window auto' / 'window status' -> a settings result.

        The attention window sizes the carried keys and the mask, so it is
        fixed when the model is built: this records the choice and says when
        it takes effect rather than implying a running decoder changed its
        reach. A non-trained number is refused here; an explicitly allowed
        experiment is still labelled extrapolated by the profile record.
        """
        m = WINDOW_RE.match((text or "").strip())
        if not m:
            return None
        want = (m.group(1) or "").lower()
        if want in ("", "status"):
            return self._window_result()
        st = self._settings_load()
        if want == "auto":
            st[rebar_window.SETTING] = "auto"
            st[window_profiles.ATTENTION_SETTING] = "auto"
        else:
            try:
                window = window_profiles.parse_attention(want)
                if window is None:
                    raise window_profiles.WindowProfileError(
                        "not an attention window: %r" % (want,))
                if (window not in window_profiles.ATTENTION_TRAINED
                        and not window_profiles.allow_extrapolated()):
                    raise window_profiles.WindowProfileError(
                        "attention window %d is not a trained profile "
                        "(set %s=1 to run it as a labelled experiment)"
                        % (window, window_profiles.ALLOW_EXTRAPOLATED_ENV))
            except window_profiles.WindowProfileError as why:
                return {"status": "error", "tool": "settings",
                        "action": "edit", "error": str(why),
                        "trained": sorted(window_profiles.ATTENTION_TRAINED)}
            st[rebar_window.SETTING] = window
            st[window_profiles.ATTENTION_SETTING] = window
        saved = self._settings_save(st)
        res = self._window_result()
        res["applies"] = "next start" if saved else "unsaved"
        return res

    def _doc_window_result(self):
        from core_py import harness_caps
        row = harness_caps.effective("doc_context_window", self.data)
        return {"status": "done", "tool": "settings", "action": "edit",
                "doc_window": row["value"], "value": str(row["value"]),
                "source": row["source"],
                "note": say(None, "refusal.doc_window")}

    def _doc_window_cmd(self, text):
        """'doc window 32k' / 'doc window status' -> a settings result, else None.

        The document window bounds one turn's evidence; it is read at call
        time by retrieval and the reasoning envelope, so a saved change
        applies to the next turn instead of the next start.
        """
        m = DOC_WINDOW_RE.match((text or "").strip())
        if not m:
            return None
        from core_py import harness_caps
        want = (m.group(1) or "").lower()
        if want in ("", "status"):
            return self._doc_window_result()
        ok, value = harness_caps.validate("doc_context_window", want)
        if not ok:
            return {"status": "abstain", "tool": "settings",
                    "action": "edit", "reason": "invalid_value", "note": value}
        settings = self._settings_load()
        block = settings.get(harness_caps.SETTINGS_KEY)
        block = dict(block) if isinstance(block, dict) else {}
        block["doc_context_window"] = value
        settings[harness_caps.SETTINGS_KEY] = block
        from core_py import window_profiles
        settings["doc_context_window"] = (
            window_profiles.document_name(value) or str(value))
        saved = self._settings_save(settings)
        result = self._doc_window_result()
        result["applies"] = "next turn" if saved else "unsaved"
        return result
    def _docwindow_result(self):
        from core_py import window_profiles
        document = window_profiles.document_profile(self.data)
        size = int(document["bytes"])
        return {"status": "done", "tool": "settings", "action": "edit",
                "docWindow": size,
                "profile": document["profile"],
                "default": window_profiles.DOCUMENT_DEFAULT,
                "attention": False, "value": str(size),
                "source": document["source"],
                "note": ("document context %d (%s profile); this is a "
                         "document budget, not the attention window"
                         % (size, document["profile"]))}

    def _docwindow_cmd(self, text):
        m = DOCWINDOW_RE.match((text or "").strip())
        if not m:
            return None
        want = (m.group(1) or "").strip().lower()
        if want in ("", "status"):
            return self._docwindow_result()
        from core_py import harness_caps, window_profiles
        if want != "auto":
            try:
                size = window_profiles.parse_document(want)
            except window_profiles.WindowProfileError as exc:
                return {"status": "error", "tool": "settings",
                        "action": "edit", "error": str(exc)}
            if size is None or size < 4 * 1024:
                return {"status": "error", "tool": "settings",
                        "action": "edit",
                        "error": "not a document profile: %r" % (want,)}
        settings = self._settings_load()
        if want == "auto":
            settings.pop("doc_context_window", None)
            block = settings.get(harness_caps.SETTINGS_KEY)
            if isinstance(block, dict):
                block = dict(block)
                block.pop("doc_context_window", None)
                if block:
                    settings[harness_caps.SETTINGS_KEY] = block
                else:
                    settings.pop(harness_caps.SETTINGS_KEY, None)
        else:
            settings["doc_context_window"] = (
                window_profiles.document_name(size) or str(size))
            block = settings.get(harness_caps.SETTINGS_KEY)
            block = dict(block) if isinstance(block, dict) else {}
            block["doc_context_window"] = size
            settings[harness_caps.SETTINGS_KEY] = block
        saved = self._settings_save(settings)
        result = self._docwindow_result()
        result["applies"] = "next turn" if saved else "unsaved"
        return result

    def _authorize(self, tool, action, kind="tool", **ctx):
        """Raise AccessDenied when the policy refuses this capability.
        kind='tool' mutations are the data writes; 'admin' covers the
        shared registry; 'docs' covers the archive model."""
        req = {"kind": kind, "tool": tool, "action": action,
               "mutation": action in ("create", "edit", "delete",
                                      "register_tool", "unregister_tool",
                                      "ingest", "forget")}
        req.update(ctx)
        # the tool's own declaration travels with the request, so a policy
        # can hold it to what it promised without reaching into the ifc
        if tool in self.tools:
            req["spec"] = self.tools[tool]
        ok, note = self.policy.allowed(self.user, req)
        if not ok:
            raise rebar_access.AccessDenied(tool, action, note)
        if req["mutation"]:
            # the first mutation of a turn takes the cross-process write lock
            # before anything is loaded, and keeps it to turn end: that is the
            # load-mutate-save window the archive needs to stay consistent
            self._mark_write()

    def _read(self, tool):
        """Load only the records this principal may read.

        The ACL decision runs first, against the per-workspace ACL index,
        and the archive is asked for that id set - so a hidden record is
        never materialised by a retrieval path, let alone ranked and then
        discarded. Writes deliberately use _load_raw: a hidden record must
        never be dropped by a filtered read-modify-write.

        The harness policy's visible() still runs afterwards for the old
        declarative `hide` rules; the space ACL is not a post-filter.
        """
        records = self._load(tool)
        return self.policy.visible(self.user, tool, records)

    def capabilities(self):
        """What every installed tool declares it may do, for inspection.

        This is the manifest the access policy enforces, read from the same
        specs the engine dispatches on, so the list a person sees cannot
        drift from the list that is checked. The built-in surfaces are in it
        for the same reason: the archive's ability to forget is a capability
        like any other, and while it was missing from here the policy was
        refusing it in the dark.
        """
        specs = dict(BUILTIN_SPECS)
        specs.update(self.tools)
        return rebar_access.manifest(specs)

    def _path(self, tool, kind="archive"):
        t = self.tools[tool]
        if kind == "archive":
            p = os.path.join(self.data, t["archive"])
            # realpath, not abspath: a symlink inside the workspace named
            # like an archive would otherwise pass the lexical check and
            # read or write the file it points at.
            if os.path.dirname(os.path.realpath(p)) != \
                    os.path.realpath(self.data):
                raise ValueError("archive %r escapes the user data dir"
                                 % t["archive"])
            return p
        return os.path.join(self.data, "journal_%s.jsonl" % tool)

    def _acl_mode(self):
        try:
            return space_acl.acl_mode()
        except ValueError as exc:
            # a misconfigured mode is loud but never opens the archive
            sys.stderr.write("rebar-acl: %s - enforcing\n" % exc)
            return "enforce"

    def _acl_principal(self):
        return "user:%s" % (getattr(self, "actor", None) or self.user)

    def _acl_store(self, tenant):
        return space_acl.RelationStore(
            getattr(self, "root", os.path.dirname(os.path.dirname(self.data))),
            tenant)

    def _visible_ids(self, tool):
        """(allowed ids, indexed ids) for this principal, or None for every row.

        None is the conservative legacy answer: an archive with no ACL
        index has never been through a Phase 2 write, and workspace
        isolation is exactly the boundary it had before.  Once the index
        exists it is complete by construction (every _save rewrites it for
        the whole archive), so an id absent from it is not a row this
        workspace can be holding.
        """
        if self._acl_mode() != "enforce":
            return None
        rows = sqlite_store.acl_rows(self.data, tool)
        if not rows:
            return None
        principal = self._acl_principal()
        stores, allowed = {}, set()
        for row in rows:
            tenant = row.get("tenant") or ""
            store = stores.get(tenant)
            if store is None:
                store = stores[tenant] = self._acl_store(tenant)
            if space_acl.row_can(row, principal, "read", store):
                allowed.add(str(row.get("record_id")))
        return allowed, {str(row.get("record_id")) for row in rows}

    def _load(self, tool):
        """The tool's rows this principal may read (the prefiltered read)."""
        decided = self._visible_ids(tool)
        if decided is None:
            return attest.read("record", self._load_raw(tool))
        keep, indexed = decided
        return attest.read("record", self._load_raw(tool, keep_ids=keep, indexed_ids=indexed))

    def _load_raw(self, tool, keep_ids=None, indexed_ids=None):
        """The tool's rows off disk, or none when no archive exists yet.

        A person who has never written to a tool has no file for it, and that
        is the ordinary state rather than an error: the read used to raise, so
        a query against a tool whose archive had been removed crashed the turn
        instead of answering "nothing on record", and the mirror fallback that
        exists exactly for a missing local record could never run.

        `keep_ids` bypasses the cache and asks the store for that id set
        (`indexed_ids` keeps an unindexed legacy row, see sqlite_store): it is
        the prefilter's arm, used by _load.  Internal mutation paths call this
        without it and see the whole archive.
        """
        stage = self.__dict__.get("_turn_stage")
        rows = stage.read(tool) if stage else None
        if rows is not None:
            if keep_ids is None:
                return rows
            return [r for r in rows if str(r.get("id")) in keep_ids
                    or str(r.get("id")) not in (indexed_ids or ())]
        if keep_ids is not None:
            loaded = sqlite_store.load_records(self.data, tool,
                                               keep_ids=keep_ids,
                                               indexed_ids=indexed_ids)
            if loaded is None:
                return []
            _normalize_ids(loaded[1])
            return _snapshot(loaded[1])
        _cache = getattr(self, "_load_cache", None)
        if _cache is None:
            _cache = self._load_cache = {}
        _mutable = self._in_write_transaction()

        ver = sqlite_store.get_version(self.data, tool)
        if ver is None:
            return []
        _key = ("sqlite", ver)
        _hit = _cache.get(tool)
        if _hit is not None and _hit[0] == _key:
            return copy.deepcopy(_hit[1]) if _mutable else _snapshot(_hit[1])
        loaded = sqlite_store.load_records(self.data, tool)
        if loaded is None:
            return []
        ver, records = loaded
        _normalize_ids(records)
        _key = ("sqlite", ver)
        if _mutable:
            _cache[tool] = (_key, copy.deepcopy(records))
            return records
        _cache[tool] = (_key, records)
        return _snapshot(records)

    # -- staged turns: see core_py/staging.py ------------------------------
    _STAGED_METHODS = ("handle", "turn", "loop_lane", "do_create", "do_edit", "do_delete", "_read", "_load",
                       "_verify", "_with_evidence")

    # what a turn leaves armed on the controller: a confirmation, a plan, "that one"
    _TURN_ATTRS = ("pending", "plan", "_route_state", "_last_record", "_last_ask", "_last_code",
                   "_last_create_duplicate", "_last_export", "_last_list", "_last_question",
                   "_last_tool", "_pending_files", "_pending_cache", "_pending_seen", "_pending_seen_slot")

    def _turn_memory(self):
        return {a: copy.copy(self.__dict__[a]) for a in self._TURN_ATTRS if a in self.__dict__}

    def _turn_restore(self, held):
        for a in self._TURN_ATTRS:
            if a in held:
                self.__dict__[a] = copy.copy(held[a])
            else:
                self.__dict__.pop(a, None)

    def documents_find(self, text, among=()):
        """Which of the loaded files does `text` describe (organ/graph/which_file.py)? Reads only, plain data.
        `among`: only these names."""
        import datetime
        from organ.graph import which_file as describe
        none = {"files": [], "sure": False, "told": False, "kind_only": False, "other": [], "asks": text, "itself": False}
        if not (among or describe.mentions(text) or re.search(r"\w\.[A-Za-z0-9]{1,5}\b", text)):
            return none
        if self.docs is None:
            self._docs_reload()
        if self.docs is None:
            return none
        now, ctx, held = datetime.datetime.now().astimezone(), self.docs["ctx"], {}
        for path in self.docs["files"]:
            name = os.path.basename(path)
            if os.path.exists(path) and (not among or name in among):
                held[name] = describe.Held(name, datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone())
        rust, names = ctx.get("rust"), ctx.get("rust_filemap") or {}
        contents = (lambda word: {os.path.basename(names[h["doc_id"]]) for h in rust.search_hits(word, k=50, doc_ids=ctx.get("rust_doc_ids")) if h.get("doc_id") in names}) if rust else None
        got = describe.find(text, list(held.values()), now, contents)
        out = [{"name": n, "changed": describe.changed(held[n], now), "why": [[c.word, c.way] for c in got.why[n]]} for n in got.files]
        attest.read("table", [x for f in out for x in (f["name"], f["changed"])])
        return {"files": [f["name"] for f in out], "about": out, "sure": got.sure, "told": got.told, "kind_only": got.kind_only, "other": list(got.other), "asks": describe.without(text, got), "itself": describe.itself(text, got)}

    def documents_named(self, text):
        """The text with a loaded file said by its words ("the garden plan") given its whole name."""
        from organ.graph import which_file as describe
        if self.docs is None:
            self._docs_reload()
        return describe.named(text, [os.path.basename(f) for f in self.docs["files"]]) if self.docs else text

    def _own_document(self, text):
        """One loaded file is named, and it is writing, not a program."""
        from organ.graph.which_file import KINDS
        got = self.documents_find(text)
        return got["sure"] and got["told"] and got["files"][0].rsplit(".", 1)[-1].lower() not in KINDS["script"]

    def _own_path(self, text):
        """Where the one loaded file this names is kept, when it is writing and not a program."""
        if not self._own_document(text):
            return None
        name = self.documents_find(text)["files"][0]
        return next(f for f in self.docs["files"] if os.path.basename(f) == name)

    def _describes_file(self, text, named=False):
        got = self.documents_find(text)
        return got["told"] and (named or not any("." in word for f in got["about"] for word, _way in f["why"]))

    def _docs_only(self, names):
        """The loaded archive as if it held only these files."""
        docs, ctx = self.docs, self.docs["ctx"]
        ids = sorted(i for i, n in (ctx.get("rust_filemap") or {}).items() if os.path.basename(n) in names)
        return {**docs, "files": [f for f in docs["files"] if os.path.basename(f) in names], "ctx": {**ctx, "rust_doc_ids": ids}}

    def documents_answer(self, question, judged=(), kept=(), tables=(), only=()):
        """One round of reading the loaded documents for the documents move of the big loop. Reads
        only. `judged` holds the passage ids of earlier rounds. Returns plain data, as it crosses to
        a tool server: the answer or None, the ids now judged, how many were new, and why.
        `tables` were read as tables and do not hold what was asked: a row of one is no answer.
        `only`: the files to read, by name; none given means all."""
        from core_py.handle_gates import _docs_first_open_answer
        reading = {"judged": set(judged), "new": 0, "kept": list(kept)}
        if only and self.docs is None:
            self._docs_reload()
        whole = self.docs if only else None
        if whole is not None:
            self.docs = self._docs_only(set(only))
        try:
            answer = _docs_first_open_answer(self, question, reading)
        finally:
            if whole is not None:
                self.docs = whole
        if answer and answer.get("source") in tables:
            answer = None
        attest.read("document", reading.get("read"))
        return {"answer": answer, "judged": sorted(reading["judged"]), "new": reading["new"], "kept": reading["kept"],
                "status": reading.get("status"), "why": reading.get("why")}

    def warm_models(self):
        """Load what a web or document turn reads, with one small pass through each, so that
        the first person to ask does not wait for it."""
        web_passage_reranker = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'web_passage_reranker')
        concept = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded', 'concept')
        engine = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded', 'engine')
        reader, ranker, verifier = engine._models()
        reader.answer("warm", ["warm"])
        ranker("warm", ["warm"])
        verifier("warm", ["warm"])
        for name in concept.ENABLED:
            concept.embed(name, ["warm"])
        if os.environ.get("REBAR_WEB_FIND_CE", "1") != "0":
            web_passage_reranker.score_pairs("warm", ["warm"])

    def web_look(self, question, seconds, token=None):
        """The web run, here for the same reason: its reader, ranker and checker are the ones the
        decision head and the documents move already hold. Loaded twice, a web question took the
        server past 4 GB."""
        web_research = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'web_research')
        started = time.time()
        hold = self._web_runs.pop(token) if token else {}      # an unknown token is a bug: raise
        got = web_research.run_find_research(question, timeout_s=seconds, hold=hold)
        if got.get("more"):     # the run stays here: pages do not cross to the caller and back
            token = token or uuid.uuid4().hex
            runs = self.__dict__.setdefault("_web_runs", {})
            runs[token] = hold
            while len(runs) > 4:
                runs.pop(next(iter(runs)))
            got = {**got, "token": token}
        steps = (got.get("diagnostics") or {}).get("web_loop") or []       # for measuring speed
        row = {"s": round(time.time() - started, 2), "steps": [
            {k: x.get(k) for k in ("step", "took", "rank", "outcome")} for x in steps]}
        if observe.enabled("trace", "web"):
            row = {"q": question, **row}
        observe.record("web", row, "web", level="debug")
        return got

    def judge_answer(self, question, reply):
        """The decision head's score for a quoted reply (None when nothing is quoted): run here,
        where the models it reads are loaded."""
        from organ.graph.judge import judge
        return judge(question, reply)

    def _own_records_note(self, text, got):
        """"No tool" for a question about their own records says so, and that the web is not asked."""
        if not (isinstance(got, dict) and got.get("status") == "abstain" and got.get("reason") == "no_tool"
                and self._personal_ask(text) and self._surface("web").get("may_answer_personal") is not True):
            return got
        from core_py.handle_core import _store_could_hold

        note = say(None, "refusal.own_records")
        if _store_could_hold(text, self.tools):
            return {**got, "note": got.get("note") or note}
        return {"status": "abstain", "reason": "no_record", "detail": say(None, "refusal.not_in_records"),
                "note": note}

    def loop_lane(self, name, text):
        """One of the engine's jobs as a move of the big loop, or None when it is not that job.
        The same screens the engine puts before them apply; a pending question is the engine's."""
        if name == "records":
            return self._records_lane(text)
        if name == "entries":
            return self._entries_lane(text)
        if getattr(self, "pending", None) and name != "compound":
            return None
        hostile = self._hostile_screen(text)
        if hostile is not None:
            return hostile
        checked = self._negation_screen(text, text.lower().strip())
        neg = checked[0]
        if neg is not None:
            return neg
        if len(checked) > 2 and checked[1]:
            text = checked[1]
        if name == "received":
            fresh = getattr(self, "_received_sources", None) or self._docs_read_received_ready(text)     # or pointed at again
            self._tables_lack = None
            got = (fresh and self._docs_command(text, text.lower().strip())) or self._docs_file_business(text)
            lack, self._tables_lack = self._tables_lack, None
            got = got or lack
            if got and (got.get("refused") or got.get("status") != "done") and not got.get("file_read"):
                return {**got, "tables": [os.path.basename(f) for f in self._docs_data_files()]}
            return got
        if name in ("shell", "models_a", "models") and self._describes_file(text, name != "shell"):
            return None         # "show me the 2025 file": a description is no path, and says which file to read
        if name in ("code", "shell") and "/" not in text and self._own_document(text):
            return None         # what a letter says is in no program, and its name alone is no path to run
        if name == "read_back":         # nothing else was asked of what was handed over: what it holds
            return self._docs_read_received() if getattr(self, "_received_sources", None) else None
        if name == "export":
            return self._export_command(text, text.lower().strip())
        if name == "database":
            return self._database_command(text, text.lower().strip())
        if name == "document_commands":
            return self._docs_command(text, text.lower().strip())
        if name == "digest":            # one of their files, in short
            path = self._own_path(text)
            return None if path is None else __import__("core_py.summarize_cmd", fromlist=["file_turn"]).file_turn(path, text)
        if name == "summarize":
            if path := self._own_path(text):
                from core_py.summarize_cmd import asks_summary, file_turn
                return file_turn(path, text) if asks_summary(text) else None
            read_received = False
            try:
                read_received = bool(
                    getattr(self, "_docs_read_received_ready",
                            lambda _text: False)(text))
            except Exception:
                _fell_back()
                read_received = False
            if not read_received:
                from core_py.summarize_cmd import summarize_turn
                return summarize_turn(self, text, text.lower().strip())
            return None
        if name == "research":
            from core_py.handle_gates import WEB_RE
            if WEB_RE.search(text):
                r = self._web_answer(text)
                if r is not None:
                    return r
            try_route_web_research = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.web_research', 'try_route_web_research')
            self.web_turn_begin()          # a search it asks for is noted, not made: the web move's
            try:
                got = try_route_web_research(self, text)
            finally:
                wanted = self.web_turn_end()
            return {"wants": wanted} if wanted else got
        if name == "shell":
            r = self._safe_bash_host_turn(text)
            if r is not None:
                return r
            r = self._safe_bash_request(text, text.lower().strip())
            if r is not None:
                from core_py import explain_route
                rescued = explain_route.rescue(self, text, r)
                if rescued != r:
                    return rescued
                docs_result = self._docs_command(text, text.lower().strip())
                if docs_result is not None:
                    docs_rescued = explain_route.rescue(self, text, docs_result)
                    if docs_rescued != docs_result:
                        return docs_rescued
                    return None
            return r
        if name == "currency":
            from core_py.currency_words import conversion_candidate
            if not conversion_candidate(text):
                return None
            return self._currency_command(text, text.lower().strip())
        if name == "calculator":
            return self._calculator_command(text, text.lower().strip())
        if name == "code":
            return self._code_turn(text)
        if name == "conversation":
            return self._conversation_turn(text, text.lower().strip())
        if name == "compound":
            from core_py.handle_core import _one_conditional
            if _one_conditional(text):
                return None
            clauses = self._split_commands(text)
            if len(clauses) <= 1:
                return None
            if self._one_callable_whole(text, clauses):
                return None
            from core_py import subturn
            return subturn.parts(self, clauses)
        if name == "referents":
            from core_py import referents
            from core_py.handle_core import _shell_shaped
            if _shell_shaped(text, self.tools.values()):
                return None
            low = text.lower().strip()
            if (re.match(r"^(?:is port \d{1,5} \w+|which [\w.+-]+ is on the "
                         r"path|where is [\w.+-]+|git (?:status|diff|log)\b)",
                         low)
                    or re.search(r"\s--help$|^man [\w.+-]+|"
                                 r"^(?:show |list )?(?:the )?processes|^df\b",
                                 low)):
                try:
                    if self._safe_bash_host_turn(text) is not None:
                        return None
                except Exception:
                    _fell_back()
                    pass
            offer = referents.take_offer(self)
            if not offer:
                return None
            from core_py.summarize_cmd import claims_payload
            claimed = False
            try:
                claimed = claims_payload(text, self.turn_payload())
            except Exception:
                _fell_back()
                claimed = False
            if claimed:
                self._ref_steps = []
                return None
            if (not _shell_shaped(text, self.tools.values())
                    and self._declared_shortlist_leader(text)):
                return None
            if len(re.findall(r"[A-Za-z0-9_]+", text)) >= 10:
                return None
            if getattr(self, "_pending_files", None):
                return None
            steps = list(getattr(self, "_ref_steps", []))
            self._ref_steps = []
            return {"status": "ask", "tool": "referents",
                    "question": offer,
                    "note": say(None, "refusal.reply_number"),
                    "resolved": steps}
        if name == "learn":
            return self._learn_command(text, text.lower().strip())
        if name == "plan":
            if getattr(self, "_in_plan", False):
                return None
            return self._plan_turn(text, text.lower().strip())
        if name == "machine":
            return self._handle_machine(text, text.lower().strip())
        if name == "autoweb":
            return self._autoweb_cmd(text)
        if name == "window":
            return self._window_cmd(text)
        if name == "doc_window":
            return self._doc_window_cmd(text)
        if name == "docwindow":
            return self._docwindow_cmd(text)
        if name == "web_offer":
            low = text.lower().strip()
            r = self._web_offer_gate(text, low)
            if r is not None:
                return r
            from core_py.offers import typed_command
            offer = typed_command(text)
            if offer == "web":
                ask = getattr(self, "_last_ask", None)
                if ask:
                    self._web_accepted = True
                    w = self._web_lookup(ask, resort=True)
                    if isinstance(w, dict) and w.get("status") == "done":
                        return w
                    return {"status": "abstain", "reason": "no_tool",
                            "detail": "no web answer for: %s" % ask}
            elif offer == "mistake":
                return {"status": "smalltalk",
                        "reply": say(None, "gate.rephrase")}
            return None
        if name == "askback":
            return self._askback_gate(text, text.lower().strip())
        if name == "stock":
            return self._handle_stock(text, text.lower().strip())
        if name == "definition":
            return self._definition_turn(text)
        if name == "explain_early":
            from core_py import explain_route
            return explain_route.early_turn(self, text)
        if name == "models_a":
            return self._handle_models_a(text, text.lower().strip(), text)
        if name == "models":
            return self._handle_models_b(text, text.lower().strip(), text)
        if name == "followup":
            return self._elaboration_turn(text)
        if name == "route":
            return self._own_records_note(text, self._execute_route(text, text.lower().strip(), text))
        if name == "claim":
            claim_verify = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'claim_verify')
            return claim_verify.verify(self, text)
        from core_py import explain_route
        missed = {"status": "abstain", "reason": "no_record"}
        if name == "explain":
            missed["reason"] = sorted(explain_route._RESCUE_REASONS)[0]
            got = explain_route.rescue(self, text, missed)
        elif name == "evidence":
            try_cq_semantic_fallback = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_chat_fallback', 'try_cq_semantic_fallback')
            got = try_cq_semantic_fallback(self, text, missed)
        else:
            raise ValueError("unknown lane %r" % name)
        if got.get("status") == "done":
            return got
        if name == "evidence" and got.get("reason") in (
                "unresolved_referent", "not_answerable_from_archive"):
            return got
        return None

    def _entries_lane(self, text):
        """What the person's saved entries say in their own words: an invoice kept as a line of text has
        no amount field to add up, but it can be read. The same reader and checks as for documents."""
        engine = __import__("organ_portal", fromlist=["resolve"]).resolve("organ.grounded", "engine")
        concept = __import__("organ_portal", fromlist=["resolve"]).resolve("organ.grounded", "concept")
        spans = [(value, name) for name in self.tools for row in (self._load(name) or ()) if isinstance(row, dict)
                 for key, value in row.items() if key != "id" and isinstance(value, str) and len(value.split()) >= WRITTEN]
        if not spans:
            return None
        if len(spans) > READ_AT_ONCE:       # the nearest in meaning
            near = concept.embed("multi", [t for t, _ in spans]) @ concept.embed("multi", [text], query=True)[0]
            spans = [spans[i] for i in near.argsort()[::-1][:READ_AT_ONCE]]
        attest.read("record", [t for t, _ in spans])
        got = engine.from_spans(text, spans)
        if got.get("status") == "done":
            return got
        best = max((got.get("why") or {}).get("sentences") or (), key=lambda s: s["p"], default=None)
        if best is None or best["p"] < 0.5:     # more likely not the line that says it
            return None
        return {"status": "abstain", "tool": "docs", "nearest": best["text"], "store": next(n for t, n in spans if best["text"] in t)}

    def _records_lane(self, text):
        """The records path: undo, a pending gate, connected databases, then a declared tool route."""
        low = text.lower().strip()
        r = self._undo_command(text, low)
        if r is not None:
            return r
        r = self._pending_gate(text, low)
        if r is not None:
            return r
        hostile = self._hostile_screen(text)
        if hostile is not None:
            return hostile
        checked = self._negation_screen(text, low)
        neg = checked[0]
        if neg is not None:
            return neg
        if len(checked) > 2:
            text = checked[1]
        if len(checked) > 2:
            low = checked[2]
        if hasattr(self, "_strip_polite_wrapper"):
            stripped = self._strip_polite_wrapper(text)
            if stripped != text:
                text = stripped
                low = text.lower().strip()
        from core_py.handle_core import _shell_shaped
        from core_py.handle_gates import WEB_RE, HELP_RE, STATUS_RE
        if _shell_shaped(text, self.tools.values()):
            return None
        if WEB_RE.search(text) or HELP_RE.search(low) or STATUS_RE.search(low):
            return None
        if getattr(self, "_asks_stock", lambda _t: False)(text):
            return None
        from core_py.small_talk import reply as _small_talk_reply
        if _small_talk_reply(text) is not None:
            return None
        if len(self._split_commands(text)) > 1:
            return None
        if self._plan_split(text):
            return None
        import importlib as _importlib
        _plan = _importlib.import_module("tools.plan_layer")
        if (_plan.PLAN_SPLIT_RE.search(text)
                or any(rx.match(text.strip()) for rx in _plan.PLAN_IF_RES)
                or _plan.PLAN_OFFSET_RE.search(text)):
            return None
        _learn = _importlib.import_module("tools.learn_cmd_basics")
        if any(rx.match(text) for rx in (
                _learn.LEARN_TEACH_QUOTED_RE, _learn.LEARN_MEANS_RE,
                _learn.FORMAT_CODE_RE, _learn.LEARN_QUERY_RE,
                _learn.LEARN_LIST_RE, _learn.LEARN_FORGET_RE,
                _learn.LEARN_SESSION_RE, _learn._LEARN_SESSION_GATE)):
            return None
        if self._code_commands_look_like(text):
            return None
        r = self._database_command(text, low)
        if r is not None:
            return r
        if not (self._declared_shortlist_leader(text) or self.route(text)):
            return None
        return self._execute_route(text, low, text)

    def answer_value(self, question, text):
        """The words of `text` that answer `question`, verbatim; "" when the reader finds none."""
        _models = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded.engine', '_models')
        found = _models()[0].answer(question, [text])[0]
        if found is None:
            return ""
        return text[found.start:found.end].strip(" .,;:\u201c\u201d\"")

    def _prepare_referents(self, text):
        """Expand a pronoun/reference before any move reads the sentence."""
        if getattr(self, "pending", None):
            return text
        read_received = False
        try:
            read_received = bool(
                getattr(self, "_docs_read_received_ready",
                        lambda _text: False)(text))
        except Exception:
            _fell_back()
            read_received = False
        if read_received:
            return text
        from core_py import referents
        expanded, steps = referents.expand(self, text)
        self._ref_steps = steps or []
        if hasattr(self, "_handle_rewrites"):
            rewrites = self._handle_rewrites(expanded, expanded.lower().strip())
            if isinstance(rewrites, tuple) and rewrites:
                expanded = rewrites[0]
        return expanded

    def stage_open(self):
        self._parked_stage = staging.Stage()
        self._turn_points = []

    def staged_call(self, method, args=(), kwargs=None):
        """One engine call with its writes held in the open stage."""
        if method not in self._STAGED_METHODS:
            raise ValueError("method %r cannot run staged" % method)
        previous = self.__dict__.get("_turn_stage")
        self._turn_stage = self._parked_stage
        try:
            with staging.using(self._parked_stage):     # for work that asks, such as indexing
                return getattr(self, method)(*args, **(kwargs or {}))
        finally:
            self._turn_stage = previous

    def stage_savepoint(self):
        self._turn_points.append(self._turn_memory())
        return self._parked_stage.savepoint()

    def stage_rollback(self, point):
        self._parked_stage.rollback(point)
        self._turn_restore(self._turn_points[point])

    def stage_changes(self, point):
        return self._parked_stage.changes(point)

    def stage_discard(self):
        self._parked_stage.discard()
        self._parked_stage = None

    def stage_commit(self):
        """Write what was not rolled back. Refused whole if a touched archive moved."""
        stage = self._parked_stage
        self._parked_stage = None
        if not (stage.rows or stage.journal):
            stage.commit_other()
            return
        with self._turn_lock():
            for tool, entry in stage.rows.items():
                if sqlite_store.get_version(self.data, tool) != entry["version"]:
                    raise staging.ChangedUnderneath(tool)
            for tool, entry in stage.rows.items():
                self._mark_write()
                self._save(tool, entry["rows"])
            for args in stage.journal:
                self._journal(*args)
        stage.commit_other()

    def _save(self, tool, records):
        """Write the archive to SQLite and refresh the load cache.

        Before the write: new records get their owner/space/tenant metadata
        (the conservative default is the workspace's own space), every row's
        ACL index entry is rebuilt, and a changed row is checked against the
        writer's role. The metadata and the index are written in the same
        transaction as the archive, so retrieval can never see a version of
        one without the other.
        """
        with self._write_guard():
            old = self._load_raw(tool)
            self._acl_before_save(tool, old, records)
            stage = self.__dict__.get("_turn_stage")
            if stage:
                stage.save(tool, old, records, sqlite_store.get_version(self.data, tool))
                return
            index = [space_acl.acl_index_row(r, self.user) for r in records]
            ver = sqlite_store.save_records(self.data, tool, records,
                                            acl_rows=index)
            _cache = getattr(self, "_load_cache", None)
            if _cache is None:
                _cache = self._load_cache = {}
            _cache[tool] = (("sqlite", ver), copy.deepcopy(records))

    def _acl_before_save(self, tool, old, records):
        """Stamp new rows, refuse an unauthorised change, index every row."""
        mode = self._acl_mode()
        actor = self._acl_principal()
        old_by_id = {str(r.get("id")): r for r in old if isinstance(r, dict)}
        for rec in records:
            rid = str(rec.get("id"))
            if rid in old_by_id:
                continue
            if rec.get("space"):
                continue
            space = self._active_space()
            if (space_acl.space_type(space) == "personal"
                    and space_acl.org_of_workspace(self.user)):
                raise rebar_access.AccessDenied(
                    "records", "create",
                    "personal records stay in the personal workspace; "
                    "choose a shared space in an organisation workspace")
            tenant = space_acl.tenant_of_space(space) or \
                space_acl.tenant_of_workspace(self.user)
            rec.setdefault("owner", getattr(self, "actor", None) or self.user)
            rec["tenant"] = tenant
            rec["space"] = space
            rec.setdefault("acl", [])
        if mode != "enforce":
            return
        new_by_id = {str(r.get("id")): r for r in records if isinstance(r, dict)}
        changed = [r for rid, r in new_by_id.items()
                   if old_by_id.get(rid) != r]
        changed += [r for rid, r in old_by_id.items() if rid not in new_by_id]
        for rec in changed:
            row = space_acl.acl_index_row(rec, self.user)
            store = self._acl_store(row.get("tenant") or "")
            # A record's owner may change it, but ownership is not a way into
            # a space: a new row has to enter through the space's own write
            # relation (or an explicit ACL grant), or a reader could create
            # one and become its owner.
            check = dict(row)
            if str(rec.get("id")) not in old_by_id:
                check["owner"] = ""
            if not space_acl.row_can(check, actor, "write", store):
                raise rebar_access.AccessDenied(
                    tool, "write",
                    "you do not have write access to record %s"
                    % row.get("record_id"))

    def _turn_active(self):
        return getattr(_TURN_STATE, "held", None) == \
            os.path.abspath(self.data)

    def _in_write_transaction(self):
        return bool(getattr(_TURN_STATE, "writing", False)) \
            and self._turn_active()

    def _ensure_write_lock(self):
        """Take the cross-process WRITE lock for the rest of this turn.

        A turn that only reads never calls this: readers share `_turn_scope`'s
        lock and run beside each other. The first mutation in a turn takes the
        exclusive lock before it loads anything and keeps it until the turn
        ends, so load-mutate-save stays one critical section across processes.
        Returns whether the lock is held.
        """
        if not self._turn_active():
            return False
        if getattr(_TURN_STATE, "write_fh", None) is not None:
            return True
        os.makedirs(self.data, exist_ok=True)
        fh = open(os.path.join(self.data, ".write.lock"), "a+")
        try:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except Exception as _e:
                sys.stderr.write(
                    "rebar: write file lock unavailable (%s); the archive "
                    "rename is still atomic but a concurrent writer may "
                    "lose an update\n" % _e)
                fh.close()
                return False
            _TURN_STATE.write_fh = fh
            return True
        except BaseException:
            fh.close()
            raise

    def _mark_write(self):
        """Record that this turn mutates and take the write lock."""
        if not self._turn_active():
            return
        _TURN_STATE.writing = True
        self._ensure_write_lock()

    def _turn_state_snapshot(self):
        """The thread-local turn frame, for a nested turn on another
        workspace: that nesting must restore the outer frame, not clobber
        it (the outer turn would otherwise silently lose its write lock)."""
        return (getattr(_TURN_STATE, "held", None),
                getattr(_TURN_STATE, "depth", 0),
                bool(getattr(_TURN_STATE, "writing", False)),
                getattr(_TURN_STATE, "write_fh", None),
                bool(getattr(_TURN_STATE, "exclusive", False)))

    def _restore_turn_state(self, prev):
        (_TURN_STATE.held, _TURN_STATE.depth, _TURN_STATE.writing,
         _TURN_STATE.write_fh, _TURN_STATE.exclusive) = prev

    def _release_write_lock(self):
        """Drop this frame's exclusive lock, if it took one."""
        wfh = getattr(_TURN_STATE, "write_fh", None)
        _TURN_STATE.write_fh = None
        _TURN_STATE.writing = False
        if wfh is not None:
            try:
                import fcntl
                fcntl.flock(wfh.fileno(), fcntl.LOCK_UN)
            except Exception:
                _fell_back()
                pass
            wfh.close()

    @contextlib.contextmanager
    def _write_guard(self):
        """Exclusive window for one save.

        Inside a turn the write lock is held to turn end (the load that fed
        this save happened under it). Outside a turn there is no transaction
        to protect, so a short lock around the write itself is all that can be
        offered - and all that was ever offered to a direct caller, since the
        old turn lock only existed inside the retired handle pipeline.
        """
        if self._turn_active():
            self._ensure_write_lock()
            yield
            return
        os.makedirs(self.data, exist_ok=True)
        fh = open(os.path.join(self.data, ".write.lock"), "a+")
        locked = False
        try:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except Exception as _e:
                sys.stderr.write("rebar: write file lock unavailable (%s)\n"
                                 % _e)
            yield
        finally:
            if locked:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    _fell_back()
                    pass
            fh.close()

    @contextlib.contextmanager
    def _turn_scope(self):
        """A turn's locks: in-process turn state, then a SHARED file lock.

        `self._lock` stays exclusive for the whole turn on purpose. A ToolCtl
        carries its turn state on the instance (`_route_state`, `pending`,
        `_last_record`, the docs ask-back), so two turns in one process would
        overwrite each other's half-finished decisions; in-process concurrency
        therefore stays 1 until that state moves off the instance, which is a
        much larger refactor than this one. What changed is the cross-process
        lock: it used to be EXCLUSIVE for the whole turn - decoder and web I/O
        included - so every process queued behind every other even when nobody
        was writing.

        Now every turn takes `.turn.lock` SHARED, so read-only turns (and the
        slow I/O of a turn that has not written yet) run beside each other,
        and the first mutation upgrades to an EXCLUSIVE `.write.lock` before it
        loads, held to turn end. An external process that still takes
        `.turn.lock` exclusively (the tick timer) keeps its old semantics: it
        excludes the shared holders exactly as before, and it cannot overlap a
        writer because a writer keeps its shared `.turn.lock` until it is
        done. Archive reads stay safe beside a writer because `_save` replaces
        the file atomically.

        Re-entrant per thread, like the lock it replaces: a compound turn
        re-enters `handle()` once per clause.
        """
        with self._lock:
            if self._turn_active():
                _TURN_STATE.depth = getattr(_TURN_STATE, "depth", 1) + 1
                try:
                    yield
                finally:
                    _TURN_STATE.depth -= 1
                return
            prev = self._turn_state_snapshot()
            os.makedirs(self.data, exist_ok=True)
            fh = open(os.path.join(self.data, ".turn.lock"), "a+")
            locked = False
            try:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                    locked = True
                except Exception as _e:
                    # no fcntl (not POSIX): the in-process lock still holds,
                    # so degrade rather than refuse to serve - but say so,
                    # because cross-process exclusion is gone without it
                    sys.stderr.write(
                        "rebar: turn file lock unavailable (%s); falling "
                        "back to the in-process lock\n" % _e)
                _TURN_STATE.depth = 1
                _TURN_STATE.held = os.path.abspath(self.data)
                _TURN_STATE.writing = False
                _TURN_STATE.write_fh = None
                _TURN_STATE.exclusive = False
                try:
                    yield
                finally:
                    self._release_write_lock()
            finally:
                self._restore_turn_state(prev)
                if locked:
                    try:
                        import fcntl
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        _fell_back()
                        pass
                fh.close()

    @contextlib.contextmanager
    def _turn_lock(self):
        """One turn at a time, across threads AND across processes.

        `self._lock` already serializes turns inside this process, but the
        tick timer (jobs_tick.py) and any script are separate processes
        doing the same load-mutate-save, and an interleaved read-modify-write
        silently drops a record. An advisory lock on the user's directory
        closes that. Re-entrant per thread: a turn that calls back into the
        engine must not try to take the same file lock twice, which would
        deadlock against itself.
        """
        held = getattr(_TURN_STATE, "held", None)
        same = held is not None and held == os.path.abspath(self.data)
        if same and getattr(_TURN_STATE, "exclusive", False):
            _TURN_STATE.depth = getattr(_TURN_STATE, "depth", 1) + 1
            try:
                yield
            finally:
                _TURN_STATE.depth -= 1
            return
        if same:
            # A shared turn scope is active. Upgrading the shared flock to
            # exclusive can deadlock against another shared holder, so take
            # the writer lock the mutation path uses instead; it is held to
            # turn end, exactly like a writer's.
            self._mark_write()
            yield
            return
        prev = self._turn_state_snapshot()
        os.makedirs(self.data, exist_ok=True)
        fh = open(os.path.join(self.data, ".turn.lock"), "a+")
        locked = False
        try:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except Exception as _e:
                # no fcntl (not POSIX): the in-process lock still holds, so
                # degrade rather than refuse to serve - but say so, because
                # cross-process exclusion is silently gone without it
                sys.stderr.write("rebar: turn file lock unavailable (%s); "
                                 "falling back to the in-process lock\n" % _e)
            _TURN_STATE.depth = 1
            _TURN_STATE.held = os.path.abspath(self.data)
            _TURN_STATE.writing = False
            _TURN_STATE.write_fh = None
            _TURN_STATE.exclusive = True
            yield
        finally:
            self._release_write_lock()
            self._restore_turn_state(prev)
            if locked:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    _fell_back()
                    pass
            fh.close()

    def _journal(self, tool, action, before, after):
        stage = self.__dict__.get("_turn_stage")
        if stage:
            stage.journal.append((tool, action, copy.deepcopy(before), copy.deepcopy(after)))
            return
        jsonl.append(self._path(tool, "journal"),
                     {"tool": tool, "action": action,
                      "before": before, "after": after})
        # Episodic memory is written here because every mutation ends here,
        # which keeps the writer in one place instead of one per action.
        try:
            self._totem_mirror_event(tool, action, before, after)
        except Exception as e:
            sys.stderr.write("rebar totem event mirror failed: %s\n" % e)
        # A tool that keeps facts in memory is mirrored here for the same
        # reason. It used to hang off two branches of the text path, so a fact
        # created any other way was never remembered: the store stayed empty
        # while the facts were being taught.
        if (self.tools.get(tool) or {}).get("totem_mirror"):
            try:
                if action == "create" and after:
                    self._totem_mirror_create(tool, after)
                elif action == "edit" and after:
                    self._totem_mirror_update(tool, after)
                elif action == "delete" and before:
                    self._totem_mirror_delete(tool, before)
            except Exception as e:
                sys.stderr.write("rebar totem fact mirror failed: %s\n" % e)

    def _save_registry(self):
        path = _shared.REG
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        try:
            mode = os.stat(path).st_mode & 0o777
        except OSError:
            mode = 0o644
        fd, tmp = tempfile.mkstemp(prefix=".registry-", suffix=".tmp",
                                   dir=parent)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(self.registry, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._dkw = None  # registry changed: distinctive cache invalid
        self._gram_cache = None  # grammar tokens changed with it
        self._spec_bm25_cache = None

    @contextlib.contextmanager
    def _registry_lock(self):
        """Cross-process exclusion around shared-registry mutations."""
        parent = os.path.dirname(os.path.abspath(_shared.REG))
        os.makedirs(parent, exist_ok=True)
        fh = open(_shared.REG + ".lock", "a+")
        locked = False
        try:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except Exception as _e:
                sys.stderr.write("rebar: registry lock unavailable (%s); "
                                 "continuing with in-process lock\n" % _e)
            yield
        finally:
            if locked:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    _fell_back()
                    pass
            fh.close()

    def _reload_registry(self):
        """Refresh the in-memory registry from disk while under _registry_lock."""
        if self._injected:
            return
        try:
            with open(_shared.REG, encoding="utf-8") as fh:
                disk = json.load(fh)
        except FileNotFoundError:
            return
        if not isinstance(disk, dict) or not isinstance(disk.get("tools"), list):
            return
        self.registry = disk
        self.tools = {t["name"]: t for t in disk["tools"] if isinstance(t, dict)
                      and t.get("name")}
        self._dkw = None
        self._gram_cache = None
        self._spec_bm25_cache = None

    def _journal_registry(self, action, spec):
        jsonl.append(os.path.join(self.data, "journal_registry.jsonl"),
                     {"action": action, "spec": spec,
                      "user": self.user, "when": BASE_DATE})

    def register_tool(self, spec):
        """Install a validated tool spec at runtime. Returns a response
        dict; errors come back as a list, never an exception, so chat and
        MCP callers can show them. On any refusal the registry and the
        data dirs are left exactly as they were."""
        if self._injected:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": say(None, "refusal.bench_registry")}
        # admin gate: the shared registry is cross-user state - the
        # policy must grant it. Returns a response (never raises) so
        # MCP direct calls and chat confirms both get a clean refusal.
        ok, note = self.policy.allowed(self.user, {
            "kind": "admin", "tool": "admin", "action": "register_tool",
            "mutation": True,
            "spec": spec if isinstance(spec, dict) else None})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "admin", "action": "register_tool",
                    "note": note}
        if not isinstance(spec, dict):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "a tool spec must be a JSON object"}
        with self._lock:
            with self._registry_lock():
                self._reload_registry()
                resp = self._register_tool_locked(spec)
        return resp

    def _register_tool_locked(self, spec):
        errs = []
        names = {t.get("name") for t in self.registry["tools"]
                 if isinstance(t, dict)}
        prefixes = {t.get("id_prefix") for t in self.registry["tools"]
                    if isinstance(t, dict)}
        archives = {t.get("archive") for t in self.registry["tools"]
                    if isinstance(t, dict)}
        name = spec.get("name")
        prefix = spec.get("id_prefix")
        archive = spec.get("archive")
        if isinstance(name, str) and name in names:
            errs.append("a tool named '%s' already exists" % name)
        if isinstance(prefix, str) and prefix in prefixes:
            errs.append("id_prefix '%s' is already in use" % prefix)
        if isinstance(archive, str) and archive in archives:
            errs.append("archive file '%s' already belongs to another tool"
                         % archive)
        kw_owners = {}
        for t in self.registry["tools"]:
            if not isinstance(t, dict):
                continue
            for k in t.get("keywords") or []:
                kw_owners.setdefault(k, set()).add(t.get("name") or "?")
        kws = spec.get("keywords")
        clashes = sorted(k for k in (kws if isinstance(kws, list) else [])
                         if isinstance(k, str) and k in kw_owners)
        if clashes:
            errs.append("keyword(s) %s already route to %s - routing keywords "
                        "must be unique per tool"
                        % (", ".join(clashes),
                           ", ".join(sorted({o for k in clashes
                                             for o in kw_owners[k]}))))
        # The archive existence check inside validate_tool needs the empty
        # file to exist first. A spec is user-editable input, so the name is
        # checked against the data dir BEFORE any disk is touched: an
        # archive of "../outside.json" must never reach the parent, and a
        # nested "sub/widget.json" must abstain instead of raising from a
        # missing directory. The provisional file is rolled back unless the
        # tool is actually registered.
        ap = None
        made = False
        keep = False
        try:
            if not errs:
                if not isinstance(archive, str) or not archive:
                    errs.append("archive must be a plain .json filename in "
                                "the user data dir")
                else:
                    ap = os.path.join(self.data, archive)
                    if os.path.dirname(os.path.abspath(ap)) != \
                            os.path.abspath(self.data):
                        errs.append("archive %r escapes the user data dir"
                                    % archive)
                        ap = None
                    elif not os.path.exists(ap):
                        try:
                            with open(ap, "w") as fh:
                                made = True
                                json.dump([], fh)
                        except OSError as e:
                            errs.append("archive %r cannot be used: %s"
                                        % (archive, e))
            errs += validate_tool(spec, self.data)
            if errs:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "; ".join(errs), "errors": errs}
            self.registry["tools"].append(spec)
            try:
                self._save_registry()
            except BaseException:
                # the shared file is the registry: a failed save must not
                # leave this process believing the tool exists
                try:
                    self.registry["tools"].remove(spec)
                except ValueError:
                    pass
                raise
            keep = True
            self.tools[spec["name"]] = spec
            self._spec_bm25_cache = None
            self._journal_registry("register", spec)
            _rctx = TurnContext(text="", user=self.user, engine=self,
                                spec=spec, name=spec.get("name"))
            self._fire("on_register", _rctx, raise_errors=False)
            return {"status": "done", "tool": spec["name"],
                    "action": "register", "keywords": spec["keywords"],
                    "nouns": spec.get("nouns", {}),
                    "archive": spec["archive"]}
        finally:
            if made and not keep:
                try:
                    os.remove(ap)
                except OSError:
                    pass

    def unregister_tool(self, name):
        """Remove a tool definition from the shared registry. The user's
        archive file and journal are DATA - they stay on disk untouched;
        re-registering the same name later picks them up again."""
        if self._injected:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": say(None, "refusal.bench_registry")}
        # admin gate (see register_tool - response, never raises)
        ok, note = self.policy.allowed(self.user, {
            "kind": "admin", "tool": "admin", "action": "unregister_tool",
            "mutation": True, "name": name})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "admin", "action": "unregister_tool",
                    "note": note}
        with self._lock:
            with self._registry_lock():
                self._reload_registry()
                resp = self._unregister_tool_locked(name)
        return resp

    def _unregister_tool_locked(self, name):
        if name not in self.tools:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no tool named '%s' is registered" % name}
        spec = self.tools[name]
        if spec.get("locked"):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": say(None, "refusal.locked_entry", store=attest.read("table", name))}
        old_tools = self.registry["tools"]
        self.registry["tools"] = [t for t in old_tools
                                  if not (isinstance(t, dict)
                                          and t.get("name") == name)]
        try:
            self._save_registry()
        except BaseException:
            # keep the in-memory registry in step with the file it failed
            # to update, or the next register/save would drop the tool
            self.registry["tools"] = old_tools
            raise
        del self.tools[name]
        self._journal_registry("unregister", spec)
        _rctx = TurnContext(text="", user=self.user, engine=self,
                            spec=spec, name=name)
        self._fire("on_unregister", _rctx, raise_errors=False)
        return {"status": "done", "tool": name, "action": "unregister",
                "archive": spec["archive"],
                "note": "records and journal stay on disk in %s" % self.data}

    def _spec_from_chat(self, m):
        """Chat grammar -> minimal spec: item/keyword field, full CRUD,
        the given routing keywords, the given specific nouns (records are
        only created when a request names one - the abstention doctrine),
        and the tool's own name as the generic noun. Anything richer
        (money/date fields, hard fields, Totem mirroring) is a
        programmatic register_tool call."""
        def words(blob):
            return [w.strip().lower() for w in re.split(r",|\band\b", blob)
                    if w.strip()]

        def expand(kws):
            # routing matches keywords on word boundaries, so 'my workouts'
            # must not fail to route on the singular 'workout': add the
            # regular s-variant of every chat-given keyword (irregular and
            # y-endings are left alone - the collision check still covers
            # the expanded list)
            out = list(kws)
            for k in kws:
                if k.endswith(("s", "y")):
                    continue
                if k + "s" not in out:
                    out.append(k + "s")
            return out

        name = re.sub(r"[^a-z0-9_-]+", "_", m["name"].strip().lower()).strip("_")
        nouns = words(m["nouns"]) if m["nouns"] else []
        return {"name": name,
                "keywords": expand(words(m["kws"])),
                "archive": "%s.json" % name,
                "actions": ["create", "edit", "delete", "query"],
                "id_prefix": (name[:2] or "u"),
                "fields": {"item": "keyword"},
                "nouns": {"specific": nouns, "generic": [name]}}
