"""The docs layer: folder -> archive -> consumer QA (ToolCtl mixin)."""
import json
import os
import re
import sys

from core_py.shared import BUILTIN_SPECS, _ABSENT, _MODEL_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(_MODEL_DIR) if _MODEL_DIR else os.path.dirname(HERE)

DOCS_MAX_FILES = 8000

def _docs_cap():
    # tool_ctl.DOCS_MAX_FILES is the historical patch point (suites set the
    # cap there); read through it so the override reaches this mixin
    tc = sys.modules.get("rebartools.tool_ctl")
    return getattr(tc, "DOCS_MAX_FILES", DOCS_MAX_FILES) if tc else DOCS_MAX_FILES

DOCS_MAX_BYTES = 200 * 1024 * 1024
DOCS_DOC_EXT = {".md", ".txt", ".rst", ".csv", ".json"}
# generated artifacts that carry no prose but poison retrieval (a mkdocs
# search index matched "what is my office" with keyword tables); the llms.txt
# convention files are compiled duplicates of the whole corpus - measured in
# dbwarden: llms-full.txt outranked every real file on "which file talks
# about X" because it literally contains all of them
DOCS_JUNK_BASENAMES = {"search.json", "search_index.json", "sitemap.json",
                       "llms.txt", "llms-full.txt", "llms-condensed.txt"}
# build and dependency trees: node_modules/target/dist hold vendored or
# generated copies of the same source (a Python dist/ is a built duplicate
# of src/, a Rust target/ is tens of thousands of artifacts). They blow the
# 2000-file cap on real repos and their duplicated text turns single answers
# into conflicts, so the walker never enters them.
DOCS_SKIP_DIRS = {"node_modules", "target", "dist", "build", "__pycache__",
                  "release"}
# ---------- jobs model: standing orders (megaplan 432, the time gap) ----------
# A job is a standing order confirmed ONCE: {kind, schedule, budget,

DOCS_RE = re.compile(
    r"\b(?:read|load|ingest|index|open)\s+(?:the\s+|my\s+)?(?:whole\s+|entire\s+)?"
    r"(?:docs?|documents?|files?|notes?|archive|folder|directory|markdown|"
    r"repos?|repositories|everything)\s+"
    r"(?:in|from|at|under)\s+(.+?)\s*$", re.I)
# whole-repo mode: "read the whole repo at <path>" means code AND documents
# as one corpus - the docs-only heuristic (100+ documents => documents only)
# is skipped so .py sources are ingested alongside the .md corpus.
DOCS_ALL_RE = re.compile(
    r"\b(?:everything|whole|entire|repo|repository|all files|"
    r"source tree|code and docs)\b", re.I)
DOCS_BARE_RE = re.compile(
    r"\b(?:read|load|ingest|index|open)\s+([^\s*<>|]*/[^\s*<>|]+?)\s*$", re.I)
DOCS_ANSWER_RE = re.compile(
    r"\banswer(?:\s+questions)?\s+(?:from|about|based on|using)\s+(.+?)\s*$", re.I)
# file save: "save this file/report with the Xs" - a received upload
# moves into the named kind folder of the documents tree ("with the
# reports" -> documents/reports/); "with the others" infers the kind
# from the file's own name or type
DOCS_SAVE_RE = re.compile(
    r"\b(?:save|file|keep|put|store)\s+(?:this|that|the|it)\b"
    r"[^.?!]*?\b(?:with|among|next\s+to)\s+(?:the\s+|my\s+|our\s+)?"
    r"(.+?)\s*[.?!]*$", re.I)
DOCS_FORGET_RE = re.compile(
    r"\b(?:forget|clear|drop|unload)\b[^.?!]*\b(?:docs?|documents?|archive|"
    r"files?|notes?)\b", re.I)
# One named document. The target has to carry an extension, because "forget my
# notes" is as likely to mean the whole archive as one file, and guessing wrong
# here deletes the wrong thing.
DOCS_FORGET_ONE_RE = re.compile(
    r"\b(?:forget|drop|unload)\b\s+(?:the\s+|my\s+|our\s+)?"
    r"([\w][\w .\-]{0,80}?\.(?:md|markdown|txt|rst|pdf|docx?|html?|csv|json))\b",
    re.I)
# a trailing "make me a summary" rides on a real question ("What is X?
# Make me a summary"): answer the question, refuse the summary honestly
DOCS_SUMMARY_RE = re.compile(
    r"\b(?:make|give|write|create|do)\s+(?:me\s+)?(?:a\s+|an\s+)?"
    r"(?:short\s+|brief\s+|quick\s+)?(?:summary|overview|tl;?dr)\b"
    r"[^.?!]*[.?!]?\s*$", re.I)

# Routing guard: turns that obviously belong to the code lane or the
# research lane must never be answered from the documents archive. With an
# archive loaded, every utterance reaches _docs_answer through the
# handle_gates gate, so code/research prompts were answered with archive
# prose or "nothing on record". Returning None from _docs_answer/_docs_diagram
# defers to the code/research lanes instead.
_CODE_INTENT_RE = re.compile(
    r"\b(?:python|javascript|typescript|golang|rust|java|c\+\+|ruby|php|"
    r"swift|kotlin|haskell|sql|bash|shell|perl|lua|regex|stack ?trace|"
    r"compiler|debug(?:ging)?|refactor|unit test|codebase|bug|error)\b"
    r"|\b(?:write|create|generate|build|implement|fix|debug|refactor)"
    r"\s+(?:me\s+|us\s+)?(?:a\s+|an\s+|the\s+)?(?:\w+\s+){0,3}?"
    r"(?:code|function|script|program|algorithm|class|method|app|cli|api|"
    r"component|module|sort|filter|parse|compute|convert|validate|merge|"
    r"split|query)\b"
    r"|\b(?:function|script|program|algorithm|code)\b", re.I)
_RESEARCH_INTENT_RE = re.compile(
    r"\b(?:research|investigate|investigation|survey|compare|comparison|"
    r"analys[ey]|analysing|latest|news|trend|statistic|statistics|"
    r"history of|what happened|current events|research papers?|papers?|"
    r"search the web|search online|web search)\b", re.I)

def _docs_non_doc_intent(text):
    """True when the turn clearly belongs to the code or research lane."""
    if not text:
        return False
    low = text.lower()
    return bool(_CODE_INTENT_RE.search(low)
                or _RESEARCH_INTENT_RE.search(low))



JOIN_STOP = set("what which where when why how who whose does did doing is "
                "are was were be been the this that these those a an of for "
                "and or but to in on at by with from about into over under "
                "my your our their his her its i you he she it we they me "
                "him her them us please tell explain describe show list "
                "mean means work works working".split())

from core_py.shared_words import DOCS_NO, DOCS_YES  # noqa: F401  (vocab lives in system/)



# "how does X work" is the explain question in working clothes; a family
# plural ("how do the G series work") is left alone - the roster branch
# owns it
HOW_WORKS_RE = re.compile(
    r"^\s*how\s+(?:do|does|did|can)\s+(?:the\s+|a\s+|an\s+|my\s+)?"
    r"(.+?)\s+(?:work|works|working|operate|operates|operating|"
    r"function|functions|functioning)\s*\??\s*$", re.I)


DIAGRAM_CMD = re.compile(
    r"\b(?:make|create|draw|show|generate|give|diagram|flowchart)\b"
    r"[^.?!]{0,40}\b(?:diagram|flowchart)\b\s*"
    r"(?:of|for|about|on|explaining|to explain)?\s*(.*)$", re.I)
DIAGRAM_ANAPHORA = {"", "it", "that", "this", "them", "those", "these",
                    "explaining it", "of it", "about it", "that one",
                    "the same thing", "it please", "please"}


class DocsMixin:
    def _docs_manifest_path(self):
        return os.path.join(self.data, "docs_manifest.json")

    def _docs_drop(self):
        """Release the loaded archive, including its Rust organ process.

        Every path that discards ``self.docs`` (forget, re-ingest, archive
        reset) goes through here: dropping the dict alone leaves the organ
        daemon running with the archive open."""
        docs = getattr(self, "docs", None)
        self.docs = None
        if not isinstance(docs, dict):
            return
        ctx = docs.get("ctx")
        if not isinstance(ctx, dict):
            return
        rust = ctx.pop("rust", None)
        if rust is not None:
            try:
                rust.close()
            except Exception:
                pass

    def close(self):
        """Close the document archive and its Rust organ process."""
        self._docs_drop()

    def __del__(self):
        try:
            self._docs_drop()
        except Exception:
            pass

    def _docs_modules(self):
        # lazy import: numpy/sklearn only load once an archive is actually used,
        # so the stdlib-only suites and a bare ToolCtl stay import-hermetic
        # the network and its ingestion live in model/ in the engine repo,
        # and at the repo root in older checkouts: search both
        roots = [PARENT, os.path.join(PARENT, "model")]
        try:
            for _root in roots:
                if _root not in sys.path:
                    sys.path.insert(0, _root)
            try:
                import ingest
            except ImportError:
                ingest = _ABSENT
            try:
                import consumer_extract
            except ImportError:
                consumer_extract = _ABSENT
            if ingest is _ABSENT:
                # say what is actually wrong: a bare tool server has no docs
                # model, and "no readable files" would blame the user's folder
                raise RuntimeError(
                    "the docs layer is not importable from %s - this build "
                    "carries records only" % " or ".join(roots))
            return ingest, consumer_extract
        except Exception as e:
            raise RuntimeError(
                "docs layer unavailable (%s); the server needs the venv python "
                "with numpy+sklearn" % e) from e

    def _docs_source(self, tx, hdr):
        """The file an answer came from, and the part of it that said so.

        A citation naming the whole book is true and useless: the person still
        has to find the passage themselves. Ingest records which section each
        span belongs to (a heading chain, or a PDF page), so this looks the
        passage back up in the archive and says where it was read. A document
        that declared no sections returns the filename alone, because naming a
        section nobody wrote dresses a guess up as a citation.
        """
        ctx = (getattr(self, "docs", None) or {}).get("ctx") or {}
        doc, secs = ctx.get("doc") or b"", ctx.get("sections") or []
        if not secs or not tx:
            return hdr
        try:
            at = doc.find(tx.encode("latin-1"))
        except (UnicodeEncodeError, AttributeError):
            return hdr
        if at < 0:
            return hdr
        for s in secs:
            if s.get("start", 0) <= at < s.get("end", 0):
                part = (s.get("section") or "").strip()
                return "%s > %s" % (hdr, part) if part else hdr
        return hdr

    def _docs_collect(self, path, everything=False):
        path = os.path.expanduser(path.strip().strip("'\"").rstrip(".,;:!?"))
        if os.path.isdir(path):
            out = []
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs
                                  if not d.startswith(".")
                                  and d not in DOCS_SKIP_DIRS
                                  and not os.path.islink(os.path.join(root, d)))
                for f in sorted(files):
                    # a symlinked file can point outside the approved root
                    # (a downloaded repo's link into /etc or a home dir)
                    if not f.startswith(".") and \
                            not os.path.islink(os.path.join(root, f)):
                        out.append(os.path.join(root, f))
            # whole-repo mode: every file in the tree, docs-only heuristic off
            if everything:
                return path, out, False, ""
            # a repo root is 40k files of code and fixtures with the
            # architecture prose living in its ~1k documents; when a folder
            # holds 100+ document files, "Read <repo>" means the documentation
            # corpus. A code folder (no documents) reads everything.
            docs = [f for f in out
                    if os.path.splitext(f)[1].lower() in DOCS_DOC_EXT
                    and os.path.basename(f).lower()
                    not in DOCS_JUNK_BASENAMES]
            junk = len([f for f in out
                        if os.path.basename(f).lower() in DOCS_JUNK_BASENAMES])
            if len(docs) >= 100:
                note = ""
                if junk:
                    note = ("skipped %d generated files (search indexes)"
                            % junk)
                if len(docs) > _docs_cap():
                    # a generated-site corpus (9k+ documents, node_modules
                    # included) still means its REAL docs: keep the
                    # shallowest files - the hand-written tree beats the
                    # vendored depth - and say exactly what was left out
                    docs.sort(key=lambda p: (p[len(path):].count("/"), p))
                    kept = docs[:_docs_cap()]
                    note = ("took the %d shallowest documents of %d - "
                            "deeper files were left out"
                            % (len(kept), len(docs))) + ("; " + note
                                                        if note else "")
                    return path, kept, True, note
                return path, docs, True, note
            return path, out, False, ""
        if os.path.isfile(path):
            return path, [path], False, ""
        return path, None, False, ""

    def _docs_ingest(self, path, everything=False):
        # docs gate: ingestion reads files from the host - the policy
        # sees the path and may scope a principal to allowed roots
        ok, note = self.policy.allowed(self.user, {
            "kind": "docs", "tool": "docs", "action": "ingest",
            "mutation": True, "path": path,
            "spec": BUILTIN_SPECS["docs"]})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "docs", "action": "ingest", "note": note}
        src, files, docsonly, note = self._docs_collect(path, everything)
        if files is None:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "docs path not found: %s" % src}
        excluded = self._docs_excluded()
        if excluded:
            if os.path.isfile(src):
                # reading that very file again is asking for it back
                self._docs_include(os.path.basename(src))
            else:
                # a forgotten file stays forgotten when its folder is read
                files = [f for f in files
                         if os.path.basename(f).lower() not in excluded]
        if len(files) > _docs_cap():
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "docs folder exceeds %d files" % _docs_cap()}
        ingest, _ce = self._docs_modules()
        kept, skipped, total = [], [], 0
        for f in files:
            try:
                if os.path.getsize(f) > DOCS_MAX_BYTES:
                    skipped.append({"file": os.path.basename(f),
                                    "error": "larger than the archive cap"})
                    continue
            except OSError:
                pass
            try:
                blob, _kind = ingest.read_file(f)
            except Exception as e:
                skipped.append({"file": os.path.basename(f), "error": str(e)[:120]})
                continue
            total += len(blob)
            if total > DOCS_MAX_BYTES:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "docs archive exceeds %d MB"
                                  % (DOCS_MAX_BYTES // 1024 // 1024)}
            kept.append(f)
        if not kept:
            detail = "no readable files in %s" % src
            if not files:
                # told apart from unreadable, because the answer to "read it
                # again" is different when the file was forgotten on purpose
                detail = "every file in %s is forgotten" % src
            return {"status": "abstain", "reason": "no_tool", "detail": detail}
        try:
            doc, L, ctx = ingest.ingest_files(kept)
        except Exception as exc:
            # The organ refusing its own archive (a truncated document whose
            # length disagrees with the manifest is one) is an answer, not a
            # crash: the caller gets a named refusal and the running archive
            # is left untouched, instead of a 500 that hides which step failed.
            _why = "%s: %s" % (type(exc).__name__, exc)
            if len(_why) > 400:
                _why = _why[:397] + "..."
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the document archive refused the ingest (%s). "
                              "Repair the archive (rebar-organ init into a "
                              "fresh directory) and try again." % _why}
        # a re-ingest replaces the archive: close the previous organ first
        self._docs_drop()
        self.docs = {"doc": doc, "L": L, "ctx": ctx, "files": kept,
                     "skipped": skipped, "source": src}
        # manifest: a fresh instance lazily re-ingests the same folders, so
        # the archive survives restarts (files are re-read, so edits are
        # picked up). Entries merge per path with their own mode and the
        # forgotten list survives (overwriting it resurrected forgotten
        # files on the next ingest of their folder).
        _mp = self._docs_manifest_path()
        _man = {}
        try:
            _old = json.load(open(_mp))
            if isinstance(_old, dict):
                _man = _old
        except Exception:
            pass
        _entries = []
        _seen_src = set()
        for _e in (_man.get("paths") or []):
            if isinstance(_e, (list, tuple)) and len(_e) == 2:
                _p, _ev = str(_e[0]), bool(_e[1])
            else:
                _p, _ev = str(_e), bool(_man.get("everything"))
            if _p not in _seen_src:
                _seen_src.add(_p)
                _entries.append([_p, _ev])
        if src not in _seen_src:
            _entries.append([src, bool(everything)])
        _tmp = _mp + ".tmp"
        with open(_tmp, "w") as _fh:
            json.dump({"paths": _entries,
                       "forgotten": _man.get("forgotten") or []}, _fh)
        os.replace(_tmp, _mp)
        try:
            remembered = self._documentary_memory(doc, ctx.get("sections"),
                                                 kept)
        except Exception as e:
            sys.stderr.write("rebar documentary mirror failed: %s\n" % e)
            remembered = {"written": 0, "reason": "failed"}
        r = {"status": "done", "tool": "docs", "action": "ingest",
             "files": len(kept), "bytes": len(doc), "source": src,
             "documents_only": docsonly, "skipped": skipped,
             "memory": remembered}
        if note:
            r["note"] = note
        return r

    def _docs_reload(self):
        if self.docs is not None or not os.path.exists(self._docs_manifest_path()):
            return
        try:
            man = json.load(open(self._docs_manifest_path()))
            for entry in man.get("paths", []):
                if isinstance(entry, (list, tuple)) and len(entry) == 2:
                    p, ev = str(entry[0]), bool(entry[1])
                else:  # legacy flat paths + one global mode
                    p, ev = str(entry), bool(man.get("everything"))
                self._docs_ingest(p, ev)
        except Exception as e:
            sys.stderr.write("rebar docs reload failed: %s\n" % e)

    def _docs_excluded(self):
        """The file names this archive is not holding any more.

        The manifest lists folders, so a restart re-ingests everything in them.
        A document forgotten on its own would come back on the next start unless
        the forget is written down, and a forget that lasts until the next start
        is not a forget.
        """
        try:
            man = json.load(open(self._docs_manifest_path()))
        except Exception:
            return set()
        if not isinstance(man, dict):
            return set()
        return {str(n).strip().lower() for n in (man.get("forgotten") or [])
                if str(n).strip()}

    def _docs_include(self, name):
        """A forgotten file that is ingested again rejoins the archive.

        The exclusion is what keeps a forgotten file out when its folder is read
        again, so it has to be withdrawn when the owner asks for that file by
        name, or the request would be silently ignored by its own record.
        """
        try:
            man = json.load(open(self._docs_manifest_path()))
        except Exception:
            return
        if not isinstance(man, dict):
            return
        held = [n for n in (man.get("forgotten") or []) if isinstance(n, str)]
        kept = [n for n in held if n.lower() != name.lower()]
        if len(kept) == len(held):
            return
        man["forgotten"] = kept
        try:
            json.dump(man, open(self._docs_manifest_path(), "w"))
        except Exception as e:
            sys.stderr.write("rebar docs exclusion write failed: %s\n" % e)

    def _docs_forget(self, name=None):
        ok, note = self.policy.allowed(self.user, {
            "kind": "docs", "tool": "docs", "action": "forget",
            "mutation": True, "spec": BUILTIN_SPECS["docs"]})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "docs", "action": "forget", "note": note}
        name = os.path.basename(str(name or "").strip()) or None
        if name:
            # One document. The index holds the whole archive as one body, so it
            # is dropped and rebuilt on the next use without this file, and the
            # name goes into the manifest because the manifest records folders:
            # without the exclusion the file reads straight back on the restart.
            self._docs_drop()
            try:
                man = json.load(open(self._docs_manifest_path()))
            except Exception:
                man = {}
            if not isinstance(man, dict):
                man = {}
            held = [n for n in (man.get("forgotten") or []) if isinstance(n, str)]
            if name.lower() not in [n.lower() for n in held]:
                held.append(name)
            man["forgotten"] = held
            man.setdefault("paths", [])
            try:
                json.dump(man, open(self._docs_manifest_path(), "w"))
            except Exception as e:
                sys.stderr.write("rebar docs exclusion write failed: %s\n" % e)
            try:
                forgotten = self._totem_forget_documentary([name])
            except Exception as e:
                sys.stderr.write("rebar totem docs forget failed: %s\n" % e)
                forgotten = {"forgotten": 0, "reason": "failed"}
            return {"status": "done", "tool": "docs", "action": "forget",
                    "document": name, "memory": forgotten}
        self._docs_drop()
        if os.path.exists(self._docs_manifest_path()):
            os.remove(self._docs_manifest_path())
        # The index is not the memory. Every section written at ingest lives in
        # the store under its own id, and clearing the manifest left all of it
        # answering questions about documents that had just been forgotten, so
        # the forget reaches the memory as well and says how much it removed.
        try:
            forgotten = self._totem_forget_documentary()
        except Exception as e:
            sys.stderr.write("rebar totem docs forget failed: %s\n" % e)
            forgotten = {"forgotten": 0, "reason": "failed"}
        return {"status": "done", "tool": "docs", "action": "forget",
                "memory": forgotten}

    def _docs_tree(self):
        return os.path.join(self.data, "documents")

    def _docs_inbox_files(self):
        """Inbox contents oldest-first, so the newest received file is
        the natural target of a follow-up 'save it with the others'."""
        d = os.path.join(self._docs_tree(), "inbox")
        if not os.path.isdir(d):
            return []
        out = []
        for n in os.listdir(d):
            p = os.path.join(d, n)
            if os.path.isfile(p):
                out.append((n, p))
        out.sort(key=lambda np: os.path.getmtime(np[1]))
        return out

    def _docs_receive(self, files):
        """Copy received (name, path) uploads into documents/inbox and
        make the documents tree part of the searchable archive."""
        import shutil
        inbox = os.path.join(self._docs_tree(), "inbox")
        os.makedirs(inbox, exist_ok=True)
        kept = []
        for name, src in files or []:
            try:
                if not os.path.isfile(src):
                    continue
                leaf = os.path.basename(name or "file")
                dst = os.path.join(inbox, leaf)
                stem, ext = os.path.splitext(leaf)
                i = 2
                while os.path.exists(dst):
                    dst = os.path.join(inbox, "%s-%d%s" % (stem, i, ext))
                    i += 1
                shutil.copy2(src, dst)
                kept.append(leaf)
            except Exception:
                continue
        if kept:
            self._docs_cover_tree()
        return kept

    def _docs_cover_tree(self):
        """The documents tree (uploads and kind folders) joins the
        archive manifest, so searches cover every filed file."""
        tree = self._docs_tree()
        mp = self._docs_manifest_path()
        try:
            man = json.load(open(mp))
        except Exception:
            man = {}
        if not isinstance(man, dict):
            man = {}
        paths = [p for p in man.get("paths", []) if p != tree]
        man["paths"] = paths + [tree]
        json.dump(man, open(mp, "w"))
        # a loaded archive must see the new tree on its next search
        if self.docs is not None:
            self._docs_drop()

    def _docs_kind_folder(self, target, name):
        """The folder a save names: 'the reports' -> reports; 'the
        others' infers the kind from the file's own name or type."""
        words = re.sub(r"\b(?:the|my|our|other|others|same|files?|"
                       r"docs?|documents?)\b", " ", (target or "").lower())
        words = re.sub(r"[^a-z0-9 -]", " ", words).split()
        if words:
            return " ".join(words)[:40]
        low = os.path.basename(name or "").lower()
        for hint, folder in (("report", "reports"),
                             ("invoice", "invoices"),
                             ("receipt", "receipts"),
                             ("ticket", "tickets"),
                             ("photo", "photos"),
                             ("note", "notes")):
            if hint in low:
                return folder
        ext = os.path.splitext(low)[1].lstrip(".")
        return {"txt": "notes", "md": "notes"}.get(ext, "documents")

    def _docs_save(self, target):
        ok, note = self.policy.allowed(self.user, {
            "kind": "docs", "tool": "docs", "action": "save",
            "mutation": True, "spec": BUILTIN_SPECS["docs"]})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "docs", "action": "save", "note": note}
        inbox = self._docs_inbox_files()
        if not inbox:
            return {"status": "abstain", "reason": "no_subject",
                    "tool": "docs", "action": "save",
                    "detail": "no received file to save - attach one "
                              "first"}
        import shutil
        pend = set(self._pending_files or [])
        pick = [np for np in inbox if np[0] in pend] or [inbox[-1]]
        folder = self._docs_kind_folder(target, pick[0][0])
        dst_dir = os.path.join(self._docs_tree(), folder)
        os.makedirs(dst_dir, exist_ok=True)
        moved = []
        for n, p in pick:
            dst = os.path.join(dst_dir, n)
            stem, ext = os.path.splitext(n)
            i = 2
            while os.path.exists(dst):
                dst = os.path.join(dst_dir, "%s-%d%s" % (stem, i, ext))
                i += 1
            shutil.move(p, dst)
            moved.append(dst)
        self._docs_cover_tree()
        self._pending_files = []
        return {"status": "done", "tool": "docs", "action": "save",
                "folder": folder, "files": [os.path.basename(p)
                                            for p in moved],
                "path": moved[0] if len(moved) == 1 else dst_dir}

    def _docs_command(self, text, low):
        m = DOCS_SAVE_RE.search(text)
        if m:
            return self._docs_save(m.group(1).strip().strip(".,;:!?"))
        one = DOCS_FORGET_ONE_RE.search(text)
        if one:
            # a named file, not the archive: the review asks that one document be
            # forgettable, and the whole-archive forget is the blunt version
            return self._docs_forget(one.group(1).strip())
        if DOCS_FORGET_RE.search(text):
            # A forget with no archive loaded is a finished forget, not a
            # sentence this engine cannot read. Abstaining here answered "forget
            # my documents" with no_tool, which handed a destructive instruction
            # to the web fallback and left whatever an earlier ingest had written
            # into memory exactly where it was.
            return self._docs_forget()
        m = (DOCS_BARE_RE.search(text) or DOCS_RE.search(text)
             or DOCS_ANSWER_RE.search(text))
        if not m:
            # a GUI may paste the folder's CONTENT after the read command; the
            # command itself is then only the first line
            first = text.split("\n", 1)[0]
            m = (DOCS_BARE_RE.search(first) or DOCS_RE.search(first)
                 or DOCS_ANSWER_RE.search(first))
        if not m:
            # last resort: GUI wrappers, filler words ("read the file in
            # ..."), trailing punctuation - a read-ish message naming an
            # EXISTING folder must ingest it, never fall through to a bare
            # "no tool matched" abstain
            if re.search(r"\b(?:read|load|ingest|index|open|use|point)\b", low):
                for cand in re.finditer(r"[~/][^\s'`\"()\[\]{},;]+", text):
                    p2 = os.path.expanduser(cand.group(0).rstrip(".,;:!?"))
                    if os.path.isdir(p2) or os.path.isfile(p2):
                        return self._docs_ingest(
                            p2, bool(DOCS_ALL_RE.search(text)))
            return None
        path = m.group(1)
        # a captured non-path ("answer questions about philosophy") must fall
        # through to normal routing, not abort; a path-LIKE capture that does
        # not exist is a missing folder (a garbled paste) and gets said so
        # instead of rendering as a bare "I won't answer that"
        p = os.path.expanduser(path.strip().strip("'\"").rstrip(".,;:!?"))
        if not os.path.exists(p):
            if "/" in p or p.startswith("~"):
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "path not found: %s" % p}
            return None
        return self._docs_ingest(path, bool(DOCS_ALL_RE.search(text)))

    def _personal_memory_question(self, text):
        """A first-person question whose answer may live in the archive.

        Possessive tool questions ("show my reminders") are excluded by
        shape: this only names interrogative first-person turns, which
        the ordinary docs gate deliberately leaves to the tool pipeline.
        """
        low = (text or "").strip().lower()
        if not re.search(
                r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|we|we're|we've|"
                r"our|us)\b", low):
            return False
        return bool(re.match(
            r"^(?:what|which|who|whom|where|when|why|how|did|do|does|"
            r"is|are|was|were|can|could|would|should|have|has|had|"
            r"i|my|we|our)\b", low))

    def _docs_answer(self, text, depth=False, memory_only=False):
        """Consumer QA over the loaded archive. Answer/conflict -> response dict;
        abstain -> None with the reason stashed for the final no_tool note."""
        if _docs_non_doc_intent(text):
            return None   # code/research lane owns this turn
        # read gate: a principal may be barred from the archive entirely
        ok, note = self.policy.allowed(self.user, {
            "kind": "docs", "tool": "docs", "action": "query",
            "mutation": False, "spec": BUILTIN_SPECS["docs"]})
        if not ok:
            self._docs_note = "the access policy denies the document " \
                              "archive for this workspace"
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "docs", "action": "query", "note": note}
        if self.docs is None:
            self._docs_reload()
            if self.docs is None:
                return None
        _ingest, ce = self._docs_modules()
        # a trailing summary request rides on a real question: answer the
        # question, refuse the summary explicitly - silently ignoring half
        # of what was asked is not honest
        want_note = False
        q = text
        ms = DOCS_SUMMARY_RE.search(text)
        if ms:
            q = text[:ms.start()].strip(" ,;:.?!")
            if not q:
                return None      # a pure summary request: the pipeline abstains
            want_note = True
        # "how does X work" is the explain question in working clothes:
        # rewrite into the measured explain path. A family plural ("how
        # do the G series work") stays as written - the roster branch owns
        # it; a bare pronoun resolves to the last docs topic.
        mh = HOW_WORKS_RE.match(q)
        if mh:
            subj = mh.group(1).strip()
            if not re.match(r"^[a-z][\s-]*(?:series|rules|family|class|"
                            r"group)s?\s*$", subj.lower()):
                if subj.lower() in ("it", "that", "this", "they", "you"):
                    subj = (self._docs_topic or "").strip()
                    if not subj:
                        return {"status": "abstain", "reason": "no_tool",
                                "detail": "work out of what? the thread of "
                                "the last question is not on record - name "
                                "the subject"}
                self._docs_topic = subj
                q = "explain %s" % subj
                depth = True
        # a possessive anaphor binds to the last what-is subject: after
        # "what is H064", "explain its architecture" is about H064, not
        # whatever the archive ranks first for "architecture" alone
        if (self._docs_topic and re.search(r"\b(?:its|it)\b", q)
                and re.search(r"\b(?:explain|describe|architecture|"
                              r"diagram|flow|pipeline|scope)\b", q)):
            tail = re.sub(r"\b(?:can|could|you|please|explain|"
                          r"describe|tell|me|about|its|it|the|of|is|"
                          r"what|how)\b", " ", q.lower())
            tail = " ".join(tail.split()).strip(" ?!.,")
            if tail:
                q = "%s %s" % (self._docs_topic, tail)
            else:
                q = "what is %s" % self._docs_topic
        try:
            if memory_only:
                status, value, span = ce.answer_memory(
                    q, self.docs.get("doc") or self.docs["ctx"].get("doc"))
            else:
                status, value, span = ce.answer(
                    q, self.docs["L"], self.docs["ctx"], depth=depth)
                if status == "abstain":
                    mstatus, mvalue, mspan = ce.answer_memory(
                        q, self.docs.get("doc") or self.docs["ctx"].get("doc"))
                    if mstatus == "answer":
                        status, value, span = mstatus, mvalue, mspan
        except Exception as e:
            sys.stderr.write("rebar docs answer failed: %s\n" % e)
            self._docs_note = "docs layer error: %s" % e
            return None
        if status == "abstain" and value == "unknown question type":
            # unrouted question shape: answer extractively from retrieved
            # spans (cited) instead of surfacing the routing failure
            status, value, span = self._docs_fallback(q, ce)
        if status == "abstain" and not memory_only and "code" in q.lower():
            # A code question reaches this layer only because no record tool
            # matched it, and the archive is prose: quoting a manual passage
            # as the answer pretends the passage is the code asked for. The
            # pipeline's code lane owns these turns, so the layer hands the
            # turn back instead of letting the archive overrule it.
            self._docs_note = None
            return None
        if status == "abstain":
            self._docs_note = value
            # a list request ("list all Z series rules") is unambiguous - the
            # docs layer owns it; falling through to a "list" keyword of the
            # shopping tool would answer the wrong question
            # q_list lives in consumer_answer; the flat import path (this
            # layer imports consumer_extract as a bare module) does not
            # re-export it, so resolve it from either module instead of
            # silently dropping every list request to the tool layer
            q_list = getattr(ce, "q_list", None)
            if q_list is None:
                try:
                    from organ.consumer.consumer_answer import q_list
                except Exception:
                    q_list = None
            try:
                if q_list and q_list(q):
                    return {"status": "abstain", "reason": "no_tool",
                            "detail": "documents say: %s" % value}
            except Exception:
                pass
            return None
        if isinstance(span, tuple):
            src = self._docs_source(span[0], span[1])
        elif isinstance(span, list):
            src = [self._docs_source(s[0], s[1]) if isinstance(s, tuple)
                   else s for s in span]
        else:
            src = None
        self._docs_note = None
        self._docs_last = q      # a bare depth follow-up re-asks this
        # the topic is STICKY: "explain X" or a diagram answer keeps the
        # last what-is subject alive for "how does it work" / "diagram it"
        mt = re.match(r"what (?:is|are|was|were) (.+?)(?:\s*\?|$)", q, re.I)
        if mt:
            self._docs_topic = mt.group(1).strip()
        self.docs_cta = None
        # record every ident this question touched as shown: a later ask-back
        # proposing one of them is a loop, and gets stripped from the answer.
        # the SAME repair the model applies to the question ("R 104" -> R104)
        # must apply here, or a spaced ident records nothing and the loop
        # breaker goes blind
        nq = " ".join(q.split())
        nq = re.sub(r"\b([A-Z])[\s\-\.]{1,2}(\d{1,4})\b", r"\1\2", nq)
        for idt in re.findall(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b", nq):
            low = idt.lower()
            if low not in self.docs_shown:
                self.docs_shown.append(low)
        if len(self.docs_shown) > 24:
            self.docs_shown = self.docs_shown[-24:]
        mc = re.search(r"Want to know about \*{0,2}([A-Za-z][A-Za-z0-9]*)\*{0,2}\?\s*$",
                       value or "")
        if mc:
            cta = mc.group(1)
            if cta.lower() in self.docs_shown:
                # the ask-back must not loop back to a term this session
                # already showed (R104 -> R099 -> R104)
                value = value[:mc.start()].rstrip(" \n")
            else:
                # a follow-up ("yes") resolves to this question
                self.docs_cta = cta
        if want_note:
            value += ("\n\n*(I don't write summaries - this is the grounded "
                      "extract from the archive.)*")
        # the knowledge join: what the user personally put on record rides
        # along with the document answer, cited - never mixed into it
        try:
            join = self._docs_join(q, value)
            if join:
                value += "\n\n" + join
        except Exception as e:
            sys.stderr.write("rebar docs join failed: %s\n" % e)
        return {"status": "done" if status == "answer" else "conflict",
                "tool": "docs", "action": "query", "value": value, "source": src}

    def _docs_fallback(self, q, ce):
        """Extractive fallback for question shapes consumer_extract does not
        route (it abstains "unknown question type", consumer_extract.py:213):
        retrieve the top spans and quote the sentences sharing content words
        with the question. Returns (status, value, span) in answer()'s
        shape, or a named abstention when retrieval yields nothing usable."""
        if getattr(ce, "ranked_spans", None) is None:
            return ("abstain",
                    "unknown question type (no retrieval path)", None)
        try:
            spans = ce.ranked_spans(q, self.docs["L"], self.docs["ctx"], k=5)
        except Exception:
            spans = []
        if not spans:
            return ("abstain",
                    "unknown question type: no document retrieved", None)
        stop = {"what", "which", "when", "where", "who", "with", "from",
                "that", "this", "about", "does", "have", "been", "were"}
        words = [w for w in re.findall(r"[a-z0-9]{4,}", q.lower())
                 if w not in stop]
        picked, used = [], []
        for tx, fname in spans:
            body = tx.split("\n", 1)[1] if "\n" in tx else tx
            for s in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")):
                s = s.strip()
                if s and any(w in s.lower() for w in words):
                    picked.append(s)
                    used.append((tx, fname))
                    if len(picked) >= 3:
                        break
            if len(picked) >= 3:
                break
        if not picked:
            return ("abstain",
                    "unknown question type: retrieved spans share no "
                    "sentence with the question", None)
        return ("answer", " ".join(picked)[:600], used)

    def _docs_join(self, q, value):
        """The knowledge join (plan B1, 07/12/26): relate the archive's
        answer to the user's own records - taught facts first, other
        archives and the Totem mirror to follow. Purely lexical, stage 1:
        a shared content word between the QUESTION and a record's topic
        names the relation; every attachment carries its citation; no
        match is silence, and the join NEVER edits or qualifies the
        document answer - it only appends what the user personally put
        on record. Conflict claims need semantic judgment (the pair
        scorer, B3) - a missing value in the doc text is evidence of a
        different subject far more often than of a contradiction."""
        if "facts" not in self.tools:
            return None
        qw = set(w for w in re.findall(r"[a-z0-9]{4,}", q.lower())
                 if w not in JOIN_STOP)
        lines, attached = [], set()
        if qw:
            for r in self._read("facts"):
                title = str(r.get("title", ""))
                tw = set(re.findall(r"[a-z0-9]{4,}", title.lower()))
                if not (qw & tw):
                    continue
                attached.add(title)
                lines.append("%s = %s" % (title, r.get("value")))
                if len(lines) >= 3:
                    break
        # stage 2 (plan B3): the trained pair scorer bridges same-subject
        # records whose surface vocabulary is disjoint from the question -
        # the lexical stage cannot see those. Gated by REBAR_PAIRS=1; the
        # scorer's own battery gate (pair_battery.json) demands zero wrong
        # joins on traps, and its failures fail-safe to "not related".
        if (os.environ.get("REBAR_PAIRS") == "1" and len(lines) < 3
                and value):
            try:
                try:
                    import pair_scorer
                except ImportError:
                    pair_scorer = _ABSENT
                if pair_scorer.available():
                    # the scorer's doc side is the answer's definitional
                    # first sentence - the battery's span shape - not the
                    # whole rendered answer (markdown headers stripped:
                    # the scorer was trained on clean sentences)
                    _body = "\n".join(
                        ln for ln in value.strip().splitlines()
                        if not ln.startswith("#")
                        and not ln.startswith("*from"))
                    span = re.split(r"(?<=[.!?])\s", _body.strip())[0]
                    for r in self._read("facts"):
                        title = str(r.get("title", ""))
                        if not title or title in attached:
                            continue
                        if pair_scorer.related(span, title,
                                               r.get("value")):
                            attached.add(title)
                            lines.append("%s = %s"
                                          % (title, r.get("value")))
                            if len(lines) >= 3:
                                break
            except Exception as e:  # never let the join break an answer
                sys.stderr.write("pair scorer join failed: %s\n" % e)
        if not lines:
            return None
        return "Related from your notes: " + "; ".join(lines) \
            + " (facts, your own record)"

    def _docs_diagram(self, text):
        """A diagram request over the archive: the grounded extract for the
        subject becomes a mermaid outline (topic -> its sentences). An
        anaphor tail ("make a diagram explaining it") diagrams the last
        answered topic; no topic, no match, or a thin extract is an honest
        abstain - the model never invents diagram content."""
        if _docs_non_doc_intent(text):
            return None   # code/research lane owns this turn
        m = DIAGRAM_CMD.search(text)
        if not m:
            return None
        if self.docs is None:
            self._docs_reload()
            if self.docs is None:
                return None   # no archive: fall through to the normal pipeline
        tail = re.sub(r"[^\w\s-]", " ", m.group(1) or "").strip().lower()
        if tail in DIAGRAM_ANAPHORA:
            subject = self._docs_topic
            if subject is None:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "nothing to diagram yet - ask about "
                                  "something first, then say diagram it"}
        else:
            subject = tail
        _ing, ce = self._docs_modules()
        try:
            status, value, span = ce.answer("what is %s" % subject,
                                            self.docs["L"], self.docs["ctx"])
        except Exception as e:
            sys.stderr.write("rebar docs diagram failed: %s\n" % e)
            return None
        if status != "answer" or not span:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "documents say: no grounded extract for %s"
                              % subject}
        # the raw span text, not the model's formatted whatis answer
        # (that one carries a title line, meta and bullets - sentences of
        # THAT would be markdown fragments, not archive sentences)
        raw = span[0] if isinstance(span, tuple) else (
            span[0][0] if isinstance(span, list) and span else "")
        raw = re.sub(r"^###.*?\n", "", raw or "", flags=re.S)
        src = span[1] if isinstance(span, tuple) else (
            span[0][1] if isinstance(span, list) and span else None)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw)
                 if len(s.strip()) > 20][:6]
        if len(sents) < 2:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the extract for %s is a single point - the "
                              "text answer stands; a diagram would add "
                              "nothing" % subject}
        def _lbl(s):
            s = (s.replace('"', "'").replace("[", "(")
                 .replace("]", ")").replace("{", "(").replace("}", ")")
                 .replace("\n", " "))
            return (s[:58] + "...") if len(s) > 60 else s
        lines = ["flowchart TD", '  R["%s"]' % _lbl(subject)]
        for i, s in enumerate(sents, 1):
            lines.append('  R --> N%d["%s"]' % (i, _lbl(s)))
        self._docs_note = None
        return {"status": "done", "tool": "docs", "action": "diagram",
                "subject": subject, "value": "\n".join(lines), "source": src}
