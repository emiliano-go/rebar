"""Handle gates: machine requests, stock, pending confirm, ask-backs,
rewrites, early commands and model layers (ToolCtl mixin)."""
from core_py.loud import fell_back as _fell_back
import os
import re

from core_py.shared_words import DOCS_NO, DOCS_YES, PLAN_CMD, WEB_OFFER_YES
from core_py.shared import (CREATE_TOOL_RE, DSH_TIME_RE, DSH_TITLE_RE, HELP_RE,
                     NO_STOCK_ADVICE, REMOVE_TOOL_RE, STATUS_RE, WEB_RE,
                     CREATE_VERBS, DELETE_VERBS, EDIT_VERBS, QUERY_VERBS,
                     _ABSENT, _depth_followup, _now_iso, _verb_hit, pure_confirm,
                     pure_decline, session_title, stock_statement)
from core_py.shared_words import asks_on_hand, declares_stock
from core_py import code_commands
from core_py import code_ground
from core_py import memory_gate
from core_py import small_talk
from core_py.ar import ar_command
from core_py.rebar_access import AccessDenied
from core_py.voice_lines import say

_REBAR_CODE = None
_REBAR_PR = None

_DOC_QUERY_STOP = {
    "the", "a", "an", "my", "our", "your", "their", "its", "this", "that",
    "these", "those", "what", "who", "when", "where", "which", "why", "how",
    "much", "many", "do", "does", "did", "is", "are", "was", "were", "be",
    "list", "show", "give", "me", "please", "all", "any", "of", "in", "on",
    "at", "to", "for", "and", "or", "with", "from", "about", "have", "has",
    "i", "we", "you", "it", "can", "could", "would", "should", "there",
}


_ANAPHOR_PERSON_RE = re.compile(r"\b(?:she|he|her|him|they|them|hers|his|theirs)\b", re.I)
_ANAPHOR_THING_RE = re.compile(
    r"\b(?:it|this\s+one|that\s+one|(?:the\s+)?(?:first|second|third|last)\s+one)\b"
    r"|#[1-9]\b"
    r"|\bthat(?=\s*[?!.,;]?$|\s+(?:yet|already|still|too|now)\b)",
    re.I,
)
_ANAPHOR_GENERIC_WORDS = frozenset((
    "i", "me", "my", "mine", "you", "your", "yours", "we", "us", "our", "ours",
    "she", "he", "her", "him", "hers", "his", "they", "them", "their", "theirs",
    "it", "its", "this", "that", "these", "those", "one", "ones",
    "first", "second", "third", "last",
    "did", "do", "does", "done", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "will", "would", "can", "could", "should", "may", "might",
    "what", "who", "whom", "whose", "when", "where", "why", "how", "which",
    "about", "with", "for", "to", "of", "in", "on", "at", "from", "by", "into",
    "the", "a", "an", "and", "or", "but", "if", "so", "not", "no", "yes",
    "already", "yet", "still", "ever", "just", "also", "too", "now", "then", "here", "there",
    "finish", "finished", "complete", "completed", "start", "started",
    "send", "sent", "say", "said", "tell", "told", "ask", "asked",
    "make", "made", "get", "got", "go", "went", "see", "saw", "look", "looked",
    "check", "checked", "update", "updated", "change", "changed", "move", "moved",
    "open", "opened", "close", "closed", "read", "write", "wrote",
    "approve", "approved", "cancel", "cancelled", "canceled",
    "delete", "deleted", "remove", "removed", "show", "find", "found",
    "work", "worked", "happen", "happened", "mean", "means", "meant",
    "fix", "fixed", "buy", "bought", "pay", "paid", "handle", "handled",
))


def _unresolved_anaphor_question(text, ctl=None):
    """Return a clarification question if `text` relies on unbound pronouns/ordinals
    with no concrete entity or topic noun, else None."""
    s = (text or "").strip()
    if not s:
        return None
    has_person = bool(_ANAPHOR_PERSON_RE.search(s))
    has_thing = bool(_ANAPHOR_THING_RE.search(s))
    if not (has_person or has_thing):
        return None
    # Check if any concrete non-generic word exists in the utterance
    words = re.findall(r"[a-z]+", s.lower())
    concrete = [w for w in words if w not in _ANAPHOR_GENERIC_WORDS and len(w) > 1]
    if concrete:
        return None
    # If session referent resolution already resolved an anaphor this turn, allow it
    res = getattr(ctl, "_referent_resolution", None) if ctl is not None else None
    if res is not None and getattr(res, "resolved", False):
        return None
    if has_person and has_thing:
        return say(None, "gate.who_which")
    if has_person:
        return say(None, "gate.who")
    return say(None, "gate.which")


def _docs_answer_relevant(text, answer):
    """Whether a docs result shares any content word with the question.

    The consumer ranks overlapping prose even for record-shaped turns such
    as "list all the issues", which then returns an unrelated collections
    snippet instead of the issues table. If the question has content words
    and none appears in the cited value/source, leave the turn to the record
    route. Generic interrogatives and list/show verbs are ignored so a real
    docs question still matches on its subject.
    """
    if not isinstance(answer, dict) or answer.get("status") != "done":
        return True
    terms = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
             if len(w) >= 2 and w not in _DOC_QUERY_STOP]
    if not terms:
        return True
    hay = " ".join(str(answer.get(k) or "") for k in
                   ("value", "source", "source_text")).lower()
    # One shared word is not enough: "capital" appears in many manuals. Every
    # content term of the question must appear, except that a long question
    # may miss one term in four.
    seen = [bool(re.search(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(w), hay))
            for w in terms]
    allowed_miss = len(terms) // 4
    return sum(1 for ok in seen if not ok) <= allowed_miss


_DOC_CONTEXT_RE = re.compile(
    r"\b(?:python|documentation|docs|manual|document|file|code|function|"
    r"class|module|library|api|explain|define|definition|according\s+to|"
    r"reference)\b", re.I)
_RECORD_ACTION_RE = re.compile(
    r"^\s*(?:please\s+)?(?:log|add|create|schedule|book|record|spend|buy|"
    r"mark|remove|delete|cancel|list|show|update|set|edit|change|move|"
    r"reschedule|cancel)\b", re.I)


def _docs_yields_to_record(controller, text, answer):
    """Record actions/lists win over weak docs matches such as Bash prose.

    "log an expense for taxi" matched the word "expense" in the Bash manual
    and was answered from the manual instead of creating the expense; the
    routed record tool has explicit action/list shape and no docs/code
    context, so the docs lane yields. A docs question ("what is a list in
    python") carries its own context and stays with the archive.
    """
    if _DOC_CONTEXT_RE.search(text or ""):
        return False
    try:
        route = controller.route(text)
    except Exception:
        _fell_back()
        route = None
    if not route or route in ("docs", "web"):
        return False
    if _RECORD_ACTION_RE.match(text or ""):
        return True
    low = text or ""
    return bool(re.search(r"\b(?:do|does)\s+i\s+have\b|"
                          r"\bwhat\b.*\bdo\s+i\s+have\b|"
                          r"\bhow\s+much\s+did\s+i\s+spend\b", low, re.I))

def _docs_first_open_answer(controller, text, reading=None):
    """Try the loaded source-document archive before any web lookup.

    This is the ordinary docs pipeline (`_docs_answer`, which runs the
    consumer QA/retrieval path and the archive's own citation/evidence
    checks).  Returns the grounded docs response, or None when the archive
    is unavailable, loading fails, or the docs path has no grounded answer
    (including its explicit `not_answerable_from_archive` verdicts).
    """
    docs = getattr(controller, "docs", None)
    if docs is None:
        try:
            manifest = controller._docs_manifest_path()
            if not os.path.exists(manifest):
                return None
            controller._docs_reload()
            docs = getattr(controller, "docs", None)
        except Exception:
            _fell_back()
            return None
    if not isinstance(docs, dict):
        return None
    fn = getattr(controller, "_docs_answer", None)
    if not callable(fn):
        return None
    try:
        ans = fn(text) if reading is None else fn(text, reading=reading)
    except Exception:
        _fell_back()
        return None
    if not isinstance(ans, dict):
        return None
    # Only a settled answer counts. A "conflict" means the documents disagree
    # with each other, not that they answer the question ("answers don't
    # agree" was returned for an unrelated capital question).
    if ans.get("status") != "done":
        return None
    if not str(ans.get("value") or "").strip():
        return None
    if not (ans.get("source") or ans.get("source_text") or ans.get("evidence")):
        return None
    if not _docs_answer_relevant(text, ans):
        return None
    try:
        if _docs_yields_to_record(controller, text, ans):
            return None
    except Exception:
        _fell_back()
        return None
    return ans


_PICK_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
                  "fifth": 5}

# A pick answers "Which one do you mean" - it is a short choice ("the second
# one", "the one with Ana"), never a new request. Without this guard any
# sentence that merely contained a candidate's word counted as a pick:
# "what invoices do i have" was read as choosing the invoice named
# "invoice", which armed a delete confirmation for the record the question
# was asking about, and the next "yes" would have removed it.
_PICK_REQUEST_RE = re.compile(
    r"^\s*(?:what|which|who|whom|whose|when|where|why|how|do|does|did|"
    r"is|are|was|were|can|could|would|should|will|list|show|tell|find|"
    r"give|search|export)\b", re.I)

# one step back, in the words a person uses for it: "undo", "undo that",
# "revert", "roll back", "take that back". Anything longer is a sentence
# with its own subject ("undo the milk edit") and is not this command.
_UNDO_RE = re.compile(
    r"^\s*(?:please\s+)?(?:undo|revert|roll\s*back"
    r"|take\s+(?:that|it)\s+back)"
    r"(?:\s+(?:that|it|this|the\s+last(?:\s+(?:change|action|one))?))?"
    r"\s*[.!?]*\s*$", re.I)



class HandleGatesMixin:
    def _undo_command(self, text, low):
        """Take back the last write, or cancel what is still pending.

        A pending change is a question on screen, not a mutation: undo
        answers it by dropping it, and never reaches past it to an older
        committed write the person is no longer looking at.
        """
        if not _UNDO_RE.match(text or ""):
            return None
        if self.pending:
            lost = dict(self.pending)
            self.pending = None
            if lost.get("label_ask"):
                self._label_settle(lost["label_ask"], "same")
            return {"status": "declined", "tool": lost.get("tool"),
                    "action": lost.get("action"),
                    "reply": say(None, "dropped", _extra=(text,))}
        return self.undo_last()

    def _local_rebar_code(self):
        """The compatibility copy of the code handlers, or None.

        Recognition never comes from here - the command grammar is
        core_py/code_commands.py. This module is only the explicit local
        fallback for execution/verification when no external rebar-code
        server is available (see core_py/rebar_code_client.py), so it is
        imported lazily and its absence is a quiet None: the caller then
        falls through instead of losing the command."""
        global _REBAR_CODE
        if not code_commands.code_mode_enabled():
            return None
        if _REBAR_CODE is not None:
            return _REBAR_CODE or None
        try:
            import rebar_code as _rc_mod
        except ImportError:
            _REBAR_CODE = False
            return None
        _REBAR_CODE = _rc_mod
        return _rc_mod

    def _local_code(self, name, files, text):
        """Run one handler from the local compatibility copy, if present."""
        rc = self._local_rebar_code()
        if rc is None:
            return None
        handler = getattr(rc, name, None)
        return handler(files, text) if handler is not None else None

    def _code_mode(self, kind, text, files=None, path=None, code=None,
                   security=False, local=None, template_root=None,
                   local_only=False, root=None):
        """External rebar-code over MCP, else the explicit local fallback."""
        if path is not None:
            # A code command reads a file the sentence named. The archive root
            # is where a relative target will actually resolve, so the policy
            # sees the same path the reader will open.
            check = str(path)
            if root and not os.path.isabs(check):
                check = os.path.join(root, check)
            ok, note = self.policy.allowed(self.user, {
                "kind": "tool", "tool": "code", "action": "read",
                "mutation": False, "path": check})
            if not ok:
                return {"status": "abstain", "reason": "access_denied",
                        "tool": "code", "action": kind, "note": note}
        from core_py import rebar_code_client as rcc
        return rcc.code_mode(kind, text, files=files, path=path, code=code,
                             security=security, local=local,
                             template_root=template_root,
                             local_only=local_only, root=root)

    def _archive_root(self):
        """The loaded archive's source directory, when it is one directory.

        Relative code targets are relative to it. In a worktree (or anywhere
        outside the external server's own repository) the server would
        otherwise resolve them against the wrong tree and review nothing.
        """
        src = (self.docs or {}).get("source")
        return src if isinstance(src, str) and os.path.isdir(src) else None

    def _path_request_denied(self, text, root=None, tool="code",
                             action="read", extra=()):
        """The policy's refusal for any real path this sentence names, or None.

        The code lanes (review, dev, PR) take a path out of free text and open
        it, so they have to put the same path in front of the policy the
        docs and database lanes do. Only tokens that exist on disk are
        checked: a date like 12/15/2026 is not a path, and checking it against
        a workspace root would turn a calendar into a traversal.
        """
        seen = []
        for tok in re.findall(r"[^\s'\"`]+", text or ""):
            cand = tok.strip("()[]{}<>,;:!?").lstrip("([{").rstrip(".,;:!?)]}")
            if not cand or not ("/" in cand or "\\" in cand
                                or cand.startswith(("~", "."))):
                continue
            p = os.path.expanduser(cand)
            if root and not os.path.isabs(p):
                p = os.path.join(root, p)
            try:
                if not os.path.exists(p):
                    continue
            except (OSError, ValueError):
                continue
            if p not in seen:
                seen.append(p)
        for p in list(extra or []) + seen:
            if not p:
                continue
            ok, note = self.policy.allowed(self.user, {
                "kind": "tool", "tool": tool, "action": action,
                "mutation": False, "path": p})
            if not ok:
                return note
        return None

    def _handle_machine(self, text, low):
        if DSH_TITLE_RE.search(low):
            return {"status": "smalltalk", "reply": session_title(text)}
        if DSH_TIME_RE.match(low):
            return {"status": "smalltalk", "reply": say(None, "gate.ready")}
        return None
    def _handle_stock(self, text, low):
        statement = stock_statement(text)
        if statement is not None:
            kept = self._remember_stock(*statement)
            if kept is not None:
                return kept
        if asks_on_hand(text):
            held = self._stock_held(text)
            if held is not None:
                return held
            from_list = self._on_hand_from_records(text)
            if from_list is not None:
                return from_list
        if self._asks_stock(text):
            return {"status": "abstain", "reason": "no_stock",
                    "advice": NO_STOCK_ADVICE}
        return None

    def _on_hand_from_records(self, text):
        """Answer how many/much of an item is held, when a list says it.

        A shopping-list row carries the quantity the owner asked to buy, so an
        on-hand question about that same item answers from the row instead of
        the stock refusal: with a quantity it says how many, and without one
        it says the quantity was never specified. Only list-like tools that
        declare a quantity field are consulted, so an expense's amount is not
        mistaken for a stock level.
        """
        low = (text or "").lower()
        m = re.search(r"\bhow (?:many|much)\s+(.+?)\s+(?:do|does)\s+i\s+have\b",
                      low)
        if m is None:
            m = re.search(r"\bhow (?:many|much)\s+(.+?)\s+(?:is|are)\s+left\b",
                          low)
        if m is None:
            m = re.search(r"\bhow (?:many|much)\s+(.+?)\s+left\b", low)
        if m is None:
            return None
        noun = re.sub(r"^(?:the|my|some)\s+", "", m.group(1).strip())
        noun = noun.strip(" .?!,")
        if not noun:
            return None
        forms = {noun}
        if noun.endswith("s"):
            forms.add(noun[:-1])
        else:
            forms.add(noun + "s")
        for name, spec in self.tools.items():
            spec = spec or {}
            fields = spec.get("fields") or {}
            # Which stores can answer an on-hand question, and what to call
            # them, is the tool's declaration (`on_hand`), not a name this
            # engine compares against: a new list tool answers by adding the
            # contract to its registry entry.
            contract = spec.get("on_hand") or {}
            qty_fields = [f for f in (contract.get("quantity_fields") or ())
                          if f in fields]
            if not contract or not qty_fields:
                continue
            recs = self._read(name)
            found = []
            for rec in recs:
                item = str(rec.get("item") or rec.get("title")
                           or rec.get("name") or "").strip()
                if item.lower() in forms:
                    found.append(rec)
            if not found:
                continue
            total = None
            unit = ""
            for rec in found:
                qty = next((rec.get(f) for f in qty_fields
                            if rec.get(f) is not None), None)
                if qty is None or isinstance(qty, bool):
                    continue
                try:
                    value = float(str(qty).strip())
                except ValueError:
                    continue
                total = value if total is None else total + value
                if not unit:
                    unit = str(rec.get("unit") or "").strip()
            item_name = str(found[0].get("item") or found[0].get("title")
                            or found[0].get("name") or noun).strip()
            label = contract.get("label") or name.replace("_", " ")
            if total is not None:
                amount = int(total) if total.is_integer() else total
                # The quantity comes from a list row, not from a measurement:
                # saying where it is kept is what makes "You have 2 tea" an
                # answer about the shopping list rather than a claim about the
                # cupboard. The list is a place things sit ON; a store (an
                # inventory) is one they sit IN.
                where = "%s your %s" % (contract.get("preposition") or "in",
                                       label)
                if unit:
                    reply = "You have %s %s of %s %s." % (
                        amount, unit, item_name, where)
                else:
                    reply = "You have %s %s %s." % (amount, item_name, where)
            else:
                reply = ("There's %s %s your %s, but no quantity is "
                         "specified." % (item_name,
                                         contract.get("preposition") or "in",
                                         label))
            return {"status": "done", "tool": name, "action": "query",
                    "records": found, "count": len(found),
                    "on_hand_reply": reply}
        return None
    def _pick_candidate(self, text, p):
        """The candidate an answer to "Which one do you mean" names, or None.

        An ordinal counts the list exactly as it was shown, and a candidate's
        own label ("the one with Bob") is accepted too. Anything else is not a
        pick: the caller keeps the ordinary pending rules.
        """
        cands = p.get("candidates") or []
        low = (text or "").lower()
        if "?" in low or _PICK_REQUEST_RE.search(low) \
                or _verb_hit(low, CREATE_VERBS + EDIT_VERBS + DELETE_VERBS
                             + QUERY_VERBS):
            # a question or a new command is not an answer to "Which one":
            # it is answered normally by the ordinary pending rules instead
            # of being turned into a write.
            return None
        m = re.search(r"\b(?:the\s+)?(first|second|third|fourth|fifth|"
                      r"\d+(?:st|nd|rd|th)?)\b", low)
        if m:
            word = m.group(1)
            if word[0].isdigit():
                n = int(re.match(r"\d+", word).group(0))
            else:
                n = _PICK_ORDINALS.get(word)
            if n and 1 <= n <= len(cands):
                return cands[n - 1]
        # ...or names the candidate by its own words ("the one with Ana").
        # The last content word is the discriminating one - a person, an item,
        # a title - and a word two candidates share is no choice at all, so a
        # tie stays unresolved rather than guessing.
        hits = []
        for rec, name in zip(cands, p.get("names") or []):
            stem = re.sub(r"\(.*?\)", "", str(name)).strip().lower()
            words = [w for w in re.findall(r"[a-z0-9']+", stem)
                     if len(w) > 2 and w not in ("the", "with", "one", "and")]
            if words and words[-1] in low:
                hits.append(rec)
        if len(hits) == 1:
            return hits[0]
        return None

    def _pending_gate(self, text, low):
        armed = self.pending
        if armed and armed.get("action") == "pick":
            picked = self._pick_candidate(text, armed)
            if picked is not None:
                self.pending = None
                self.pending = {"action": "delete",
                                "tool": armed.get("tool"),
                                "record": picked}
                label = (picked.get("item") or picked.get("title")
                         or picked.get("id"))
                return {"status": "pending_confirm",
                        "tool": armed.get("tool"), "action": "delete",
                        "record": picked,
                        "echo": "Delete '%s'? Say yes to go ahead, or no to cancel." % label}
        if self.pending:
            # display exceptions: help/status are read-only, so answering
            # them must not destroy a write the user is still deciding on.
            # The status card carries the pending, so mid-confirm the
            # user can always ask "what am I about to change?"
            if STATUS_RE.search(low):
                return self._status_card()
            if HELP_RE.search(low):
                return self._help_card()
            if pure_confirm(text):
                p = self.pending
                self.pending = None
                if p["action"] == "pick":
                    # a pick is not a write: there is nothing to confirm
                    # until one of the candidates has been chosen
                    self.pending = p
                    return {"status": "pending_confirm",
                            "tool": p.get("tool"), "action": "pick",
                            "candidates": p.get("names") or [],
                            "question": p.get("question"),
                            "reply": say(None, "gate.repick")}
                if p["action"] == "reconcile_goal":
                    return self._goal_execute(p["tool"], p["goal"])
                if p["action"] == "bash_write":
                    # the confined file plan was previewed when it was armed;
                    # a bare confirm is the only thing that executes it.
                    return self._safe_bash_execute(p)
                if p["action"] == "edit":
                    rec = self.do_edit(p["tool"], p["record"], p["changes"])
                    return self._plan_after_write(
                        {"status": "done", "tool": p["tool"], "action": "edit",
                         "record": rec}, p)
                if p["action"] == "delete":
                    ok = self.do_delete(p["tool"], p["record"])
                    return self._plan_after_write(
                        {"status": "done", "tool": p["tool"],
                         "action": "delete", "record": p["record"],
                         "removed": ok}, p)
                if p["action"] == "delete_many":
                    # One decision, every named record: the person already
                    # said which ones, so the gate is the single confirmation
                    # and the answer says exactly what was removed and what
                    # was not. A policy refusal is never swallowed into a
                    # partial count.
                    gone, kept, why = [], [], []
                    for rec in p.get("records") or []:
                        try:
                            if self.do_delete(p["tool"], rec):
                                gone.append(rec)
                            else:
                                kept.append(rec)
                                why.append("not on record")
                        except AccessDenied:
                            raise
                        except Exception as e:
                            _fell_back()
                            kept.append(rec)
                            why.append(str(e) or type(e).__name__)
                    out = {"tool": p["tool"], "action": "delete",
                           # not "records": that key is a claim the answer's
                           # rows are still in the store, and a delete's are
                           # not. The single delete keeps its `record` and so
                           # must this one.
                           "removed_records": gone,
                           "record": gone[0] if gone else None,
                           "removed": len(gone),
                           "status": "done" if not kept else "partial"}
                    if kept:
                        out["failed"] = kept
                        out["note"] = ("%d deleted, %d failed (%s)"
                                       % (len(gone), len(kept),
                                          "; ".join(why[:3])))
                    return out
                if p["action"] == "create":
                    rec = self.do_create(p["tool"], dict(p["changes"]))
                    if p.get("label_ask"):
                        # the answer settles this label: it is its own thing,
                        # so the same words never ask again
                        self._label_settle(p["label_ask"], "separate")
                    if p.get("novel"):
                        # a confirmed novel item is now a taught entity of
                        # this tool: the next add is immediate (no
                        # re-confirm) and mark/remove/edit can resolve it
                        # by name - extract treats learned nouns as
                        # specific nouns of the owning tool only
                        self._learn_get().append({"from": p["novel"],
                                                  "to": None,
                                                  "tool": p["tool"],
                                                  "created": _now_iso()})
                        self._learn_save()
                    return self._plan_after_write(
                        {"status": "done", "tool": p["tool"],
                         "action": "create", "record": rec}, p)
                if p["action"] == "register_tool":
                    return self.register_tool(p["spec"])
                if p["action"] == "unregister_tool":
                    return self.unregister_tool(p["name"])
                if p["action"] == "job_create":
                    self._authorize("jobs", "create")
                    job = p["spec"]
                    job["id"] = self._jobs_next_id()
                    job["enabled"] = True
                    self._jobs_get().append(job)
                    self._jobs_save()
                    return {"status": "done", "tool": "jobs",
                            "action": "create", "record": job,
                            "reply": say(None, "job.created", id=job["id"],
                                         desc=self._jobs_desc(job))}
                if p["action"] == "job_delete":
                    self._authorize("jobs", "delete")
                    kept = [j for j in self._jobs_get()
                            if j["id"] not in p["ids"]]
                    gone = [j["id"] for j in self._jobs_get()
                            if j["id"] in p["ids"]]
                    self._jobs_cache = kept
                    self._jobs_save()
                    return {"status": "done", "tool": "jobs",
                            "action": "delete",
                            "record": {"removed": gone},
                            "reply": say(None, "job.cancelled", ids=", ".join(gone))}
                if p["action"] == "alias_teach":
                    if p.get("re_teach"):
                        rt = p["re_teach"]
                        self._learn_cache = [
                            e for e in self._learn_get()
                            if e["from"].lower() != rt["from"].lower()]
                        self._learn_get().append(
                            {"from": rt["from"], "to": rt["to"],
                             "created": _now_iso()})
                        self._learn_save()
                        return {"status": "done", "tool": "learn",
                                "action": "edit",
                                "record": {"from": rt["from"],
                                           "to": rt["to"]},
                                "reply": say(None, "learn.saved", source=rt["from"],
                                             target=rt["to"])}
                    return self._learn_identity(p)
            # a bare refusal cancels the pending change, and says so. It is
            # read before the alias ask-back branch, whose answer handling
            # would otherwise teach "no" as the meaning of a word.
            if pure_decline(text):
                lost = dict(self.pending)
                self.pending = None
                if lost.get("label_ask"):
                    # "no" means it is the thing already on the list, so the
                    # same words never ask again either
                    self._label_settle(lost["label_ask"], "same")
                return {"status": "declined", "tool": lost.get("tool"),
                        "action": lost.get("action"),
                        "reply": say(None, "dropped", _extra=(text,))}
            if self.pending and self.pending.get("action") == "alias_teach" \
                    and not pure_confirm(text):
                # the ask's answer arrives as a normal message: learn it
                # and re-run the original request through every gate
                return self._learn_answer(self.pending, text)
            lost = dict(self.pending or {})
            self.pending = None
            # a plan command during a pending confirm declines the write and
            # runs in the same turn - cancel must never need two messages
            if self.plan is None or " ".join(re.sub(
                    r"[.!?,;:'\"]+", " ", low).split()) not in PLAN_CMD:
                # The pending change never executes on a mixed sentence -
                # that is the injection rule and it stays. But the turn is
                # still ANSWERED: dropping the gate and answering beats
                # replying "declined" to a question the user did ask, which
                # is how one lost "confirm" turned every follow-up into noise.
                # The pending gate re-dispatches the same user turn through
                # the whole pipeline. It is not a new clause, so it must not
                # fire turn hooks a second time: the outer _handle already
                # fired on_turn_start for this text and will fire on_turn_end
                # with the result this replay produces.
                _saved_replay = getattr(self, "_in_gate_replay", False)
                self._in_gate_replay = True
                try:
                    out = self.handle(text)
                finally:
                    self._in_gate_replay = _saved_replay
                if isinstance(out, dict) and "dropped" not in out:
                    out["dropped"] = {
                        "action": lost.get("action"),
                        "tool": lost.get("tool"),
                        "note": "not applied: only a bare confirmation "
                                "executes a pending change"}
                return out
        return None

    def _web_offer_gate(self, text, low):
        """The person's answer to a web offer, or None when none is pending.

        The offer is the question that was refused, kept on the instance so
        "yes" looks up that question and not whatever was said since. A
        message that is not yes/no/maybe expires the offer (the same rule the
        docs ask-back keeps): an offer must never fire on a later turn.
        """
        offered = getattr(self, "_web_offer", None)
        if not offered:
            return None
        nrm = " ".join(re.sub(r"[.!?,;:'\"]+", " ", low).split())
        if nrm not in DOCS_YES and nrm not in DOCS_NO and nrm not in (
                "maybe", "perhaps", "not sure", "i don't know",
                "i dont know") and nrm not in WEB_OFFER_YES:
            # a new request supersedes the offer before it is read: an old
            # pending offer must never answer a later "yes"
            self._web_offer = None
            return None
        if nrm in DOCS_YES or nrm in WEB_OFFER_YES:
            self._web_offer = None
            self._web_accepted = True
            w = self._web_lookup(offered, resort=True)
            if isinstance(w, dict) and w.get("status") == "done":
                return w
            self._web_offer = offered   # the lookup failed: keep asking
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no web answer for: %s" % offered}
        if nrm in DOCS_NO:
            self._web_offer = None
            return {"status": "smalltalk", "reply": say(None, "gate.web_offer_no", _extra=(text, offered))}
        return {"status": "smalltalk",
                "reply": say(None, "gate.web_offer_ask", _extra=(text, offered))}

    def _askback_gate(self, text, low):
        if self.docs_cta:
            nrm = " ".join(re.sub(r"[.!?,;:'\"]+", " ", low).split())
            if nrm in DOCS_YES:
                q = "what is %s" % self.docs_cta
                self.docs_cta = None
                self._docs_note = None
                return self._docs_answer(q)
            if nrm in DOCS_NO:
                topic = self.docs_cta
                self.docs_cta = None
                return {"status": "smalltalk", "reply": say(None, "gate.askback_no", _extra=(text, topic))}
            # NOTE: an anaphor follow-up ("explain its architecture") must
            # NOT bind here - the pending ask-back is a PROPOSAL the user
            # has not accepted; "its" refers to the subject actually
            # discussed (_docs_topic), which _docs_answer resolves.
            self.docs_cta = None

        # a bare "yes" after a list offer means the file: both formats are
        # generated and handed back as downloads. Checked before the
        # nothing-pending abstain below, which would otherwise eat it.
        if pure_confirm(text) and getattr(self, "_last_export", None):
            files = [self._write_export(f) for f in ("csv", "xlsx")]
            return {"status": "done", "tool": "databases",
                    "answer": "Here is the file: %s"
                              % ", ".join(f["path"] for f in files),
                    "downloads": files,
                    "evidence": [{"tool": "databases", "kind": "export",
                                  "downloads": files}]}

        # a bare confirm with no gate outstanding is a named abstain;
        # sentences that merely contain confirm words route normally
        if pure_confirm(text):
            # ...unless a repaired plan condition asked a yes/no question:
            # that gate runs before the plan layer, so answering "yes" here
            # used to abstain as a confirm with nothing pending and leave
            # the plan stuck in repair.
            awaits = getattr(self, "_plan_awaits_answer", None)
            if not (awaits and awaits()):
                return {"status": "abstain", "reason": "nothing_pending"}
        return None
    def _handle_rewrites(self, text, low):
        _raw = text
        _lt, _ls = self._learn_rewrite(text)
        if _lt != text:
            text = _lt
            low = text.lower().strip()

        # 1.75 session subject: a pronoun edit/delete ("move it to Monday")
        #      inherits the record the last turn touched, because the model
        #      never reads the conversation history
        #      cleared here, per clause, so a plan step without a pronoun
        #      never inherits the subject an earlier step armed
        self._anaphor_record = None
        _rt = self._resolve_anaphor(text)
        if _rt != text:
            text = _rt
            low = text.lower().strip()
        return text, low, _raw
    def _structured_open_answer(self, text):
        """Answer an out-of-archive question after trying the source docs.

        Ordering contract: the loaded source documents/archive are always
        attempted first through the ordinary docs pipeline.  Only when that
        path has no grounded docs answer (or the archive is unavailable or
        fails to load) may this method ask the full-model web reader/
        web-research paths (never a generation step).  The web path returns
        the grounded extract with its source; subjective questions carry an
        explicit uncertainty qualification.
        """
        # 1. Source documents first.  This runs before the web surface or
        #    policy checks, so a docs-grounded answer never needs web access.
        try:
            _docs_ans = _docs_first_open_answer(self, text)
            if _docs_ans is not None:
                self._docs_note = None
                return _docs_ans
        except Exception:
            _fell_back()
            pass
        # 2. Only when source docs genuinely fail: bounded web fallback.
        try:
            from organ.consumer import open_qa as _oq
        except Exception:
            _fell_back()
            return None
        try:
            if self._surface("web").get("level") != "external":
                return None
        except Exception:
            _fell_back()
            return None
        try:
            from core_py.shared import BUILTIN_SPECS
            ok, _note = self.policy.allowed(self.user, {
                "kind": "web", "tool": "web", "action": "query",
                "mutation": False, "spec": BUILTIN_SPECS["web"]})
        except Exception:
            _fell_back()
            # Policy failures must never widen access to the web.
            return None
        if not ok:
            return None
        from organ.web_research import run_grounded_research
        try:
            from organ.consumer import open_answer as _oa
        except Exception:
            _fell_back()
            _oa = None

        def research(qv):
            if getattr(self, "_web_by_loop", False):
                return self._web_later(qv)
            try:
                return run_grounded_research(qv, timeout_s=9.0,
                                             user=self.user)
            except Exception:
                _fell_back()
                return None

        def call(mode, qv):
            return research(qv) if mode == "research" else self._web_lookup(qv, resort=True)

        # Bounded multi-turn: first planned subquery through both organs;
        # if synthesis still has no usable claim, try the next subquery.
        candidates = []
        calls = 0
        sync = None
        plan = _oq.query_plan(text)
        for idx_plan, (qv, mode) in enumerate(plan[:3]):
            if idx_plan > 0 and candidates and sync is None:
                # only widen when the earlier pass did not synthesize
                pass
            other = "research" if mode == "web" else "web"
            for m in (mode, other):
                if calls >= 2 + idx_plan * 2 or calls >= 4:
                    break
                calls += 1
                res = call(m, qv)
                if isinstance(res, dict) and res.get("status") == "done":
                    c = dict(res)
                    c["query_mode"] = m
                    c["query"] = qv
                    candidates.append(c)
            if _oa is not None and candidates:
                try:
                    sync = _oa.synthesize(text, candidates)
                except Exception:
                    _fell_back()
                    sync = None
            if sync is not None:
                break
            if calls >= 4:
                break
        if sync is not None:
            out = {"status": "done", "tool": sync.get("tool") or "research",
                   "action": "query", "value": sync["value"],
                   "source": sync.get("source"),
                   "sources": sync.get("sources") or []}
            if sync.get("qualified") or _oq.is_subjective(text):
                out["qualified"] = True
            self._docs_note = None
            return out
        # Concise last-resort extract when strict synthesis found no claim.
        if _oa is not None and candidates:
            try:
                _fb = _oa.fallback_answer(text, candidates)
            except Exception:
                _fell_back()
                _fb = None
            if _fb is not None:
                out = {"status": "done", "tool": _fb.get("tool") or "web",
                       "action": "query", "value": _fb["value"],
                       "source": _fb.get("source"),
                       "sources": _fb.get("sources") or []}
                if _fb.get("qualified") or _oq.is_subjective(text):
                    out["qualified"] = True
                self._docs_note = None
                return out
        # Fallback to a raw usable organ extract (only if even the concise
        # fallback cannot produce a claim).  This still cites its source.
        for c in candidates:
            val = str(c.get("value") or "")
            srcs = c.get("sources")
            if isinstance(srcs, list) and srcs:
                src = str((srcs[0] or {}).get("url") or "") if isinstance(srcs[0], dict) else str(srcs[0])
            else:
                src = str(c.get("source") or "")
            if not _oq.result_usable(text, val, src, srcs):
                continue
            out = {"status": "done", "tool": c.get("query_mode") or c.get("tool") or "web",
                   "action": "query", "value": _oq.qualify(text, val),
                   "source": src}
            if srcs:
                out["sources"] = srcs
            if _oq.is_subjective(text):
                out["qualified"] = True
            self._docs_note = None
            return out
        return None

    def _handle_early(self, text, low):
        # Structured QA owns a question over a book/chapter/verse archive
        # once the archive is loaded: it either returns a typed, cited answer
        # or an explicit out-of-archive refusal. This runs before the
        # summarize, record-tool and generic definition lanes so those lanes
        # cannot answer a different question with a nearby passage.
        _docs = getattr(self, "docs", None)
        if _docs is None:
            try:
                if os.path.exists(self._docs_manifest_path()):
                    self._docs_reload()
                    _docs = self.docs
            except Exception:
                _fell_back()
                _docs = None
        if isinstance(_docs, dict):
            _ctx = (_docs.get("ctx") or {})
            try:
                from organ.consumer import structured_qa as _sqa
            except Exception:
                _fell_back()
                _sqa = None
            if _sqa is not None and _ctx.get("_structured_qa_index") is None:
                try:
                    _sqa.answer("", _ctx)
                except Exception:
                    _fell_back()
                    pass
            if _sqa is not None and _ctx.get("_structured_qa_index"):
                try:
                    _sq = _sqa.answer(text, _ctx)
                except Exception:
                    _fell_back()
                    _sq = None
                if _sq is not None:
                    if _sq[0] == "answer":
                        _span = _sq[2] if len(_sq) > 2 else None
                        _src = None
                        try:
                            if isinstance(_span, tuple) and len(_span) > 1:
                                _src = self._docs_source(_span[0], _span[1])
                            elif _span:
                                _src = str(_span)
                        except Exception:
                            _fell_back()
                            _src = None
                        self._docs_note = None
                        self._docs_last = text
                        return {"status": "done", "tool": "docs",
                                "action": "query", "value": _sq[1],
                                "source": _src}
                    if str(_sq[1]).startswith("not_answerable_from_archive"):
                        _open = self._structured_open_answer(text)
                        if _open is not None:
                            return _open
                        self._docs_note = _sq[1]
                        return {"status": "abstain", "reason": "not_answerable_from_archive",
                                "detail": "documents say: %s" % _sq[1]}
        # Generic document-structure route: counts/order/first-last/largest
        # questions over headings in any loaded document, not only scripture.
        if isinstance(_docs, dict) and _docs.get("doc"):
            try:
                _files = _docs.get("files") or []
                _src = os.path.basename(_files[0]) if _files else "documents"
                _gen = _sqa.answer_structure(text, _docs["doc"], _src) if _sqa is not None else None
            except Exception:
                _fell_back()
                _gen = None
            if _gen is not None:
                return _gen
        # summarize: the universal extractive summarizer owns a turn that
        # names a source it can read (a paste, a file/folder, a URL, a diff,
        # the last bash output). It runs before the docs layer, whose
        # "summarize..." verb was only ever refused, and before web lookup,
        # so an explicit source is never searched for as a query.
        _read_received = False
        try:
            _read_received = bool(
                getattr(self, "_docs_read_received_ready",
                        lambda _text: False)(text))
        except Exception:
            _read_received = False
        if not _read_received:
            from core_py.summarize_cmd import summarize_turn
            r = summarize_turn(self, text, low)
            if r is not None:
                return r
        if HELP_RE.search(low):
            return self._help_card()
        if STATUS_RE.search(low):
            return self._status_card()

        # 2. small talk: BARE greetings get a fixed steering reply.
        #    Exact-match on the normalized input only - "hi, add milk to
        #    the list" is a real request and routes normally. Responses are
        #    fixed data (registry), never generated; no feelings, no
        #    open-chat pretense - each reply steers to retrieval/tools.
        st = small_talk.reply(text)
        if st is None:
            # phrases the engine's registry knows beyond this table (who are
            # you, ...), where the composed engine class carries them
            registry_talk = getattr(self, "_smalltalk", None)
            st = registry_talk(low) if registry_talk else None
        if st:
            # "I can't check live weather" is only true where no forecast may be fetched
            if getattr(self, "_web_by_loop", False):
                from organ import web_weather

                if web_weather.asked(text) is not None and self.web_allowed(text):
                    return self._web_later(text)
            return {"status": "smalltalk", "reply": st}

        # 2.2 web lookup model: EXPLICIT web phrasing only ("search the
        #     web for X", "google X", "find X online"). A plain question
        #     never leaves the machine. The fetch goes through the local
        #     SearXNG proxy; the answer is an extractive condensation
        #     with cited URLs; nothing is recorded.
        if WEB_RE.search(text):
            r = self._web_answer(text)
            if r is not None:
                return r

        # 2.5 plan model: plan commands, repair amendments and composition
        #     (explicit sequencing or an implicit date-offset lookup) are
        #     owned here. Steps execute through _handle with the plan layer
        #     disabled, so each step passes the same gates a single request
        #     would - the plan never bypasses secret scans or confirms.
        if not self._in_plan:
            pc = self._plan_turn(text, low)
            if pc is not None:
                return pc

        # 3. docs layer: ingest/forget commands manage the archive; once an
        #     archive is loaded the consumer QA model answers FIRST and its
        #     abstains fall through to the checks below, with the reason kept
        #     for the final no_tool note. It runs BEFORE the unsupported list
        #     because "find the document..." now has an owner (the model);
        #     genuinely unsupported verbs ("summarize...", "rewrite...") still
        #     abstain there after the model declines them.
        self._docs_note = None
        # 2.8 calculator: plain arithmetic is computation, not retrieval.
        #     Answered here, before the archive/database/web owners, because
        #     none of them can compute and each would answer the nearest
        #     thing it has instead (the archive once quoted "Gaussian
        #     elimination plus back-substitution" for "17 plus 26").
        calc_turn = self._calculator_command(text, low)
        if calc_turn is not None:
            return calc_turn
        # 2.9 currency conversion: arithmetic over the bundled rate table,
        #     answered here so "convert 100 USD to EUR" never leaves for the
        #     docs archive, a database or the web.
        # only a sentence that is plausibly a conversion reaches the
        # conversion grammar: a bare figure with a preposition is not one
        # ("1500 miles in a year"), and the grammar's honest refusal for an
        # unknown currency would otherwise answer a question about miles.
        from core_py.currency_words import conversion_candidate
        # under the big loop currency conversion is the math move's own job
        # (plan steps still run inside the engine and keep using this path)
        cc = (self._currency_command(text, low)
              if conversion_candidate(text)
              and not (getattr(self, "_web_by_loop", False)
                       and not getattr(self, "_in_plan", False)) else None)
        if cc is not None:
            return cc
        # under the big loop document commands are a move of their own
        dc = None if getattr(self, "_web_by_loop", False) else self._docs_command(text, low)
        if dc is not None:
            return dc
        # 3.1 a business question the received data file can answer is owned
        #     by that file, before the record/database layer can route it to
        #     an unrelated connected table (or the web can answer it).
        fb = self._docs_file_business(text)
        if fb is not None:
            return fb
        rc = self._research_command(text, low)
        if rc is not None:
            return rc
        dbc = self._database_command(text, low)
        if dbc is not None:
            return dbc
    def _handle_models_b(self, text, low, _raw):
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
        # 3.5b-outline (rebar-code): 'outline <file>' / 'explain <file>' -
        #     the module structure as the parser sees it (docstring,
        #     imports, classes with methods, functions with spans). Every
        #     line comes from the AST; non-file-shaped targets fall
        #     through to the docs layer unchanged.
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
        # 3.5b-dev (rebar-dev, round 3 - built from measured usage,
        #     SO-2026 survey n=12,547): the ranked gaps - 'write tests
        #     for <file>' (58.1% of devs use agents for tests),
        #     'what broke'/'run the tests'/'debug' (debugging, 63.8%),
        #     'docstring coverage' (docs writing, 51.1%). Security
        #     review mode ('review X for security', 34.6% use / highest
        #     growth) rides the review layer. git stays read-only;
        #     nothing writes to the repository.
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
        # 3.5b review layer (rebar-code): 'review <file>' / 'lint <file>' /
        #     'review the app' - ruff + pyflakes + node --check + structural
        #     AST checks. Findings are engine-emitted only, ranked
        #     deterministically; an unresolvable target falls through to
        #     the normal pipeline unless it is clearly file-shaped
        #     (dot/slash/whole-phrase), in which case the honest abstain
        #     names what could not be resolved.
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
                # The archive was not open for the first parse (or was
                # smaller): parse again against its identifiers so a
                # mis-copied path is resolved before the policy and the
                # server see it.
                _rvc = (code_commands.review_command(
                            text, vocab=code_ground.vocab_from_files(
                                _files, root=_root)) or _rvc)
            _path = _rvc["path"]
            if _path is None and _rvc["fileish"] and _root:
                # "review the app" names the loaded archive, so the tree the
                # server should walk is its source, not the server's repo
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
                # The sentence carried code, not a path. Falling through let
                # "review this code: import os" be answered by whichever
                # record tool owns the word "review" (meetings), which is
                # neither the code nor an honest refusal.
                return rv or {"status": "abstain", "reason": "no_tool",
                              "tool": "code", "action": "review",
                              "note": "reviewing a code snippet is not "
                                      "available in this workspace"}
        # A past or change question asks for a value the facts record may no
        # longer hold: the store keeps the current value (and its own query
        # path reads the replaced window), while the archive kept what was
        # said before. When the archive is loaded and its memory reader
        # answers, that evidence is preferred; otherwise the record store's
        # own history path keeps the turn.
        if (memory_gate.history_question(text)
                and (self.docs is not None
                     or os.path.exists(self._docs_manifest_path()))):
            # A direct docs answer that is grounded and relevant already
            # holds the earlier value; keep it. Only when the ordinary lane
            # cannot answer does the whole-archive memory reader (with the
            # change clause removed) get asked.
            try:
                direct = self._docs_answer(text)
            except Exception:
                _fell_back()
                direct = None
            if (memory_gate.acceptable_answer(direct)
                    and _docs_answer_relevant(text, direct)):
                return direct
            got = self._archive_memory_only_answer(text)
            if memory_gate.acceptable_answer(got):
                got = dict(got)
                got["handoff"] = {
                    "from": "facts",
                    "why": ("the archive holds the earlier answer; the "
                            "facts store keeps the current value"),
                }
                return got
        # A taught personal fact outranks everything below for possessive
        # what-is questions: "what is my office" is the user's own ground
        # truth, not a document lookup. It is asked of the user's store
        # whether or not an archive is loaded, because the store is the
        # evidence and the archive is not.
        fp = (None if ((self._route_correction or {}).get("tool")
                       not in (None, self._topic_store()))
              else self._facts_first(text))
        if fp is not None:
            return fp
        if self.docs is not None or os.path.exists(self._docs_manifest_path()):
            if self.docs is None:
                # the archive is on disk but this process has not opened it
                # yet. The genre decides how a possessive question is read
                # just below, so it has to be known before that decision;
                # otherwise a transcript archive is treated as a records
                # store on every fresh session and "where did I go on my
                # family trip" routes to a travel tool that holds nothing.
                try:
                    self._docs_reload()
                except Exception:
                    _fell_back()
                    pass
            if self._docs_last is not None and _depth_followup(text):
                # a bare depth request ("more in depth explanation?") refers
                # to the previous docs answer, not to a new subject
                d = self._docs_answer(self._docs_last, depth=True)
                if d is not None:
                    return d
            # a possessive question ("what is on my shopping list") asks
            # about the user's own records; the archive never answers it.
            # The tool pipeline (and, on refusal, the intent decoder) owns
            # those, so a typo in a personal query can never be answered
            # with an irrelevant document citation.
            # A possessive question is normally a record question: "what is
            # on my shopping list" is the user's own store, not the archive.
            # But a transcript-shaped archive (a conversation log) IS the
            # person's own words - a first-person question about it is a
            # question about what they said, and refusing it because of the
            # pronoun would make the archive unreadable for exactly the
            # memories it holds. The genre is recorded at ingest, so the gate
            # can tell the two archives apart instead of guessing.
            _dialogue = bool(((self.docs or {}).get("ctx") or {})
                             .get("dialogue_turns"))
            _unres_q = _unresolved_anaphor_question(text, ctl=self)
            if _unres_q is not None:
                return {"status": "abstain", "reason": "unresolved_referent",
                        "question": _unres_q,
                        "detail": _unres_q}
            if _dialogue or not re.search(r"\b(?:my|our)\b", low):
                dg = self._docs_diagram(text)
                if dg is not None:
                    return dg
                d = self._docs_answer(text)
                _structured_ok = False
                if d is not None and not _docs_answer_relevant(text, d):
                    try:
                        from organ.consumer import structured_qa as _sqa
                        _ctx = (self.docs or {}).get("ctx") or {}
                        _sqa_res = _sqa.answer(text, _ctx)
                        _structured_ok = bool(_sqa_res and _sqa_res[0] == "answer")
                    except Exception:
                        _fell_back()
                        _structured_ok = False
                if d is not None and (_docs_answer_relevant(text, d) or _structured_ok) \
                        and not _docs_yields_to_record(self, text, d):
                    if (isinstance(d, dict)
                            and d.get("reason") == "fused_answer"):
                        # The fused policy refused the retrieval answer. The
                        # whole-archive memory reader is an independent
                        # reading; if it grounds an answer that passes the
                        # policy, accept it instead of keeping the refusal.
                        alt = self._archive_memory_only_answer(text)
                        if memory_gate.acceptable_answer(alt):
                            alt = dict(alt)
                            alt["handoff"] = {
                                "from": "docs",
                                "why": ("the retrieval answer was refused, and "
                                        "the archive memory reader grounded "
                                        "one"),
                            }
                            return alt
                    return d

        # 3.5b registry API: "create a tool called ..." / "remove the X
        #     tool" grow the model itself. Both pend behind the confirm
        #     gate - the shared registry is engine state, and its
        #     mutations are the biggest deal the engine can do.
        mct = CREATE_TOOL_RE.match(text.strip())
        if mct:
            spec = self._spec_from_chat(mct)
            self.pending = {"action": "register_tool", "spec": spec}
            return {"status": "pending_confirm",
                    "note": "register a new tool '%s' - keywords %s, nouns %s. "
                            "Tool definitions are shared across users; data "
                            "stays per-user. Reply confirm to register."
                            % (spec["name"], ", ".join(spec["keywords"]),
                               ", ".join(spec["nouns"]["specific"])
                               or "(none - creates will abstain until "
                                  "nouns exist)")}
        mrt = REMOVE_TOOL_RE.match(text.strip())
        if mrt:
            name = re.sub(r"[^a-z0-9_-]+", "_",
                          mrt["name"].strip().lower()).strip("_")
            if name not in self.tools:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "no tool named '%s' is registered" % name}
            self.pending = {"action": "unregister_tool", "name": name}
            return {"status": "pending_confirm",
                    "note": "remove the %s tool from the shared registry. "
                            "Its records and journal stay on disk. Reply "
                            "confirm to remove." % name}

        # 3.5c jobs model: standing orders - "schedule a daily digest at
        #     8am", "remind me to X at 6pm", "list my jobs", "cancel job
        #     j2". Creation and cancellation pend behind the confirm gate
        #     (they mutate a standing authorization); the grammars are
        #     anchored so requests without digest/reminder intent fall
        #     through to normal routing ("schedule a meeting" is the
        #     meetings tool, not a job).
        jc = self._jobs_command(text, low)
        if jc is not None:
            return jc

        # 3.5c2 accounts receivable: overdue, outstanding, aging and payment
        #     reconciliation are views over the invoices/payments rows, so
        #     they are answered from the store before the generic subject
        #     filter would read "overdue" as the name of a record.
        ar = ar_command(self, text, low)
        if ar is not None:
            return ar

        # 3.5d learn model: direct teach ("tech team means the
        #     development department"), alias queries and forgets. The
        #     ask-on-unknown flow pends alias_teach and is answered in
        #     the pending gate.
        lr = self._learn_command(_raw, _raw.lower().strip())
        if lr is not None:
            return lr

        # 3.5c a correction of intent: "no, that's the expenses tool" names
        #      the tool that should have answered. It sits before routing
        #      because it asks for no data, and after the learn grammar because
        #      "i meant X" there teaches a phrase rather than a tool.
        ic = self._intent_correction(_raw)
        if ic is not None:
            return ic
        return None
    def _handle_models(self, text, low, _raw):
        r = self._handle_models_a(text, low, _raw)
        if r is not None:
            return r
        return self._handle_models_b(text, low, _raw)


    def _asks_stock(self, text):
        """Whether a question asks what is on hand and nothing here can say.

        Naming a record type makes it that tool's question: "how many expenses
        do i have" counts rows and "do i have any meetings left" reads the
        calendar, so both are answered rather than refused. The stock refusal is
        for the thing itself, which no tool here holds.
        """
        if not asks_on_hand(text):
            return False
        low = (text or "").lower()
        if re.search(r"\bhow many\b", low):
            # "how many hives do i have" asks for the number of rows, which the
            # archive holds and can count. "how much milk do i have" asks for an
            # amount, which nothing here measures. One article is the whole
            # difference between a count and a quantity, and the tool's own name
            # cannot carry it: bees is asked about hives, and hive is not a name
            # bees declares for itself. A count is only answered when the
            # question names a kind of row some tool declares; "how many items do
            # i have" names nothing in particular, and answering it from whichever
            # store happened to route would be a wrong answer where a refusal is
            # at least an honest one.
            for spec in self.tools.values():
                routes = {str(k).lower() for k in (spec.get("keywords") or [])}
                declared = set()
                for key in ("nouns", "strong_keywords"):
                    val = spec.get(key) or {}
                    if isinstance(val, dict):
                        for names in val.values():
                            declared.update(str(n).lower() for n in (names or []))
                    elif isinstance(val, list):
                        declared.update(str(n).lower() for n in val)
                # only a record type that also routes counts: "hive" is how a
                # person asks about bees, while "item" names a column that
                # nothing routes on, and answering that from whichever store
                # happened to be picked would be worse than the refusal.
                for word in routes & declared:
                    if re.search(r"\b%s(?:s|es)?\b" % re.escape(word), low):
                        return False
            # A count that names no record type falls through to the rule below
            # instead of refusing here: "how many meetings do i have" names the
            # tool and is answered, and "how many items do i have" names neither
            # and keeps the refusal. Refusing at this point would have answered
            # the second and lost the first.
        for name in self.tools:
            for form in (name, name[:-1] if name.endswith("s") else name + "s"):
                if re.search(r"\b%s\b" % re.escape(form), low):
                    return False
        return not any(declares_stock(s) for s in self.tools.values())

    def _remember_stock(self, thing, qty):
        """Keep an amount the owner says they have, as a fact with its date.

        This is the bridge the stock refusal offers: there is no fridge system
        to ask, so the answer comes from what they tell us, cited to the day
        they said it. A fact is the right shape because it is asserted, not
        computed, and it lands in the same store, the same inspection surface
        and the same memory mirror as any other taught thing.
        """
        store = self._topic_store()
        if store is None:
            return None
        fields = (self.tools.get(store) or {}).get("fields") or {}
        old = next((r for r in self._read(store)
                    if str(r.get("title", "")).lower() == thing), None)
        if old is not None:
            was = str(old.get("value", "")).strip()
            if was.lower() == qty.strip().lower():
                # saying it twice is agreeing with the record, not changing it,
                # so it is answered rather than turned into a confirmation
                day = str(old.get("valid_from") or "")[:10]
                return {"status": "done", "tool": store, "action": "query",
                        "records": [old], "count": 1,
                        "note": "I already have %s as %s%s."
                                % (thing, was, (" from " + day) if day else "")}
            self.pending = {"action": "edit", "tool": store, "record": old,
                            "changes": {"value": qty}}
            return {"status": "pending_confirm", "tool": store,
                    "action": "edit",
                    "note": "%s is already %s. Say yes to change it to %s, or no to keep it."
                            % (thing, old.get("value", ""), qty)}
        changes = {"title": thing, "value": qty}
        if "source" in fields:
            changes["source"] = "user:" + self.user
        made = self.do_create(store, changes)
        # do_create returns the record itself (or a folded one); a caller
        # that only looked for "records" rendered a successful save as
        # "Saved: Nothing on record."
        recs = None
        if isinstance(made, dict):
            recs = made.get("records") \
                or ([made] if made.get("id") else None)
        return {"status": "done", "tool": store, "action": "create",
                "records": recs or [], "count": 1,
                "note": "kept: %s = %s. Ask for it and I will read it back "
                        "with the day you said it." % (thing, qty)}

    def _topic_store(self):
        """The registered tool that keeps one value per topic, or None.

        The store is a contract (`unique_topic` plus a `value` field), so the
        engine never names one: a registry that renames or replaces it moves
        every caller with it.
        """
        for name, spec in (self.tools or {}).items():
            spec = spec or {}
            if spec.get("unique_topic") and "value" in (spec.get("fields")
                                                        or {}):
                return name
        return None
