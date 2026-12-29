"""Handle core: compound parts, the public handle(), turn wrapper.

Split out of learn_cmd (which held them by extraction history) so each
file stays under the size cap; behaviour unchanged.
"""
from core_py.loud import fell_back as _fell_back
import os
import re
import threading

is_question = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.fact_recall', 'is_question')
from core_py.voice_lines import month_name, say, weekday_name
from core_py.shared_words import (_name_forms, _slip, _vocabulary,
                                  corrected_statement)

from core_py.shared import DROP_PENDING
from core_py.shared import (CREATE_VERBS, DELETE_VERBS,
                           DESTRUCTIVE_ALL_RE, EDIT_VERBS, HOSTILE_RE,
                           QUERY_VERBS, pure_confirm, pure_decline)


from core_py import rebar_access# noqa: F401
from core_py.offers import typed_command
from core_py import referents
from core_py import explain_route

# "what does X do" is a definition request. The docs layer can answer it from
# a code block under a heading that merely shares a word with it
# (tools/docs_layer.py:1192 -> consumer span), so the exact heading match is
# consulted first; every other definition keeps the docs layer's turn.
_DEFN_DO_SHAPE = re.compile(
    r"^\s*what\s+(?:does|do)\s+(?:the\s+|a\s+|an\s+)?[\w.+-]+\s+do\s*\??\s*$",
    re.I)

#: A definition question, whatever its subject. Used after routing to tell a
#: record tool's empty answer from a knowledge question it claimed by a common
#: noun ("what is a list comprehension in python" is not a shopping request).
_DEFN_SHAPE = re.compile(
    r"^\s*(?:(?:what|who)\s+(?:is|are|was|were)|what\s+(?:does|do|did)|"
    r"define)\b", re.I)

_TURN_TLS = threading.local()

#: A request that opens with a condition. Its comma is the boundary between
#: what is checked and what follows, never a boundary between two requests:
#: splitting it turns the consequence into an unconditional one, and the
#: condition is then merely a sentence that happened to precede it.
_CONDITIONAL_LEAD = re.compile(r"^\s*if\b", re.I)


def _one_conditional(text):
    """Whether ``text`` is a conditional request that must stay one clause."""
    text = text or ""
    if not _CONDITIONAL_LEAD.match(text):
        return False
    return bool(re.search(r",|\bthen\b", text, re.I))


def _store_could_hold(text, tools):
    """Whether any declared tool knows a word this sentence used.

    A refusal that says ``no_record`` claims the user's own records hold
    nothing about the turn. That claim is only true when no store declares a
    word the sentence used: "taxis" is one slip from the expenses noun "taxi",
    so the honest reason for the unplaced turn is ``no_tool`` (nothing was
    understood), not ``no_record`` (the store was searched and was empty).
    Words are compared the way the qualifier reader compares them, so a
    plural or a doubled letter is the word it nearly spells.
    """
    tokens = re.findall(r"[a-z][a-z']{2,29}", (text or "").lower())
    if not tokens:
        return False
    for spec in (tools or {}).values():
        vocab = _vocabulary(spec)
        if any(tok == word or _slip(tok, word)
               for tok in tokens for word in vocab):
            return True
    return False


#: Text that is talking to the shell or the filesystem, not to a declared
#: record tool. Broad on purpose: a false positive only keeps today's order
#: (the bash lane still runs and decides), while a false negative would let a
#: shortlist steal a turn the safe-bash lane should have refused or planned.
_SHELL_META = re.compile(r"[|><;&`]|\$\(|\$\{|\|\|")
_SHELL_PATH = re.compile(r"(?:^|\s)[~.]{0,2}/[\w.@+-]+|(?:^|\s)\.\.?(?:/|\s|$)|\\")
_SHELL_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:sudo\s+)?(?:run\s+)?(?:the\s+)?"
    r"(?:ls|cat|grep|rg|git|cd|pwd|chmod|chown|mkdir|rmdir|rm|mv|cp|"
    r"touch|head|tail|wc|sed|awk|bash|sh|zsh|fish|python3?|pip3?|npm|pnpm|"
    r"yarn|cargo|make|docker|kubectl|curl|wget|ssh|scp|tar|zip|unzip|du|df|"
    r"ps|kill|exec|execute)\b", re.I)
#: A command-line flag after the lead verb ("find . -name", "make -j8") is
#: shell syntax; a natural-language request that merely starts with one of
#: these English verbs has none.
_SHELL_FLAG = re.compile(r"(?:^|\s)-[A-Za-z]")
#: Lead words that are ordinary request verbs as often as shell commands.
#: With a declared registry and no shell syntax they mean the request, not
#: the shell: "find a hotel in Rome" is not `find(1)`.
_SHELL_ENGLISH_LEADS = frozenset({"find"})
_SHELL_WORDS = re.compile(
    r"\b(?:file|files|folder|folders|directory|directories|dir|workspace|"
    r"repo|repository|disk|path|bash|shell|terminal|command|commands|script|"
    r"scripts|git|grep|ls|cat|head|tail|wc|chmod|mkdir|rm|mv|cp|"
    r"delete|remove|wipe|erase|overwrite|truncate|rename|move|copy|lines?|"
    r"bytes?|stdout|stderr|exit\s+code|process|pid|port)\b", re.I)
_SHELL_FIND = re.compile(
    r"^\s*(?:please\s+)?(?:sudo\s+)?find(?:\s+-|\s+\S+\s+-)", re.I)

#: A substantive question about the world, not the owner's own records.
#: Used only after a local tool has already refused the turn; it turns that
#: dead end into the existing web-search offer instead of guessing a tool.
_KNOWLEDGE_LEAD = re.compile(
    r"^\s*(?:what|who|when|where|which|why|how|according|using|in|if|"
    r"the|a|an|could|can|are|is|do|does|did|please)\b", re.I)
# Spanish often asks without the marks
_ES_QUESTION = re.compile(r"^\W*(?:(?:por|a|de|en|con) )?(?:qu[eé]|qui[eé]n|cu[aá]l|cu[aá]ndo|"
                          r"cu[aá]nt[oa]s?|c[oó]mo|d[oó]nde)\b", re.I)
_PERSONAL_CUE = re.compile(
    r"\b(?:my|our|mine|ours|remember|recall|inbox|email|calendar|contact|"
    r"contacts|expense|expenses|note|notes|task|tasks|upload|uploaded|"
    r"attachment|attachments|invoice|receipt)\b", re.I)


def _external_question(text):
    """A self-contained world question that a web lookup could answer."""
    q = " ".join(str(text or "").split())
    words = re.findall(r"[A-Za-z0-9_]+", q)
    if len(words) < 6 or _PERSONAL_CUE.search(q):
        return False
    return bool(q.endswith("?") or _KNOWLEDGE_LEAD.match(q))


def _shell_shaped(text, tools=None):
    """Whether a turn addresses the shell/filesystem rather than a tool.

    ``tools`` is the declared registry, when the caller has one.  A leading
    command word is then only a shell command if no declared tool owns it:
    "Find a hotel in Rome" is a call to ``find_hotel``, not ``find``, while
    "find . -name '*.py'" stays shell-shaped (its path and metacharacters
    decide anyway).  Weak filesystem words ("file", "list", "process") do
    not decide on their own once a registry is declared - a live API
    catalogue has plenty of tools about files - so only metacharacters,
    paths and an unclaimed command lead keep the shell lane.
    """
    text = text or ""
    if _SHELL_META.search(text) or _SHELL_PATH.search(text) \
            or _SHELL_FIND.match(text):
        return True
    lead = _SHELL_LEAD.match(text)
    if lead:
        if _SHELL_FLAG.search(text):
            return True
        words = re.findall(r"[a-z0-9]+", lead.group(0).lower())
        verb = words[-1] if words else ""
        claimed = False
        for tool in tools or ():
            name = (tool or {}).get("name") if isinstance(tool, dict) else ""
            if verb and verb in re.findall(r"[a-z0-9]+", str(name).lower()):
                claimed = True
                break
        if not claimed:
            if tools and verb in _SHELL_ENGLISH_LEADS:
                return False
            return True
    if tools:
        return False
    return bool(_SHELL_WORDS.search(text))


_NEGATION_BASE_VERBS = frozenset(
    set(CREATE_VERBS) | set(EDIT_VERBS) | set(DELETE_VERBS) | set(QUERY_VERBS)
    | {"register", "jot down", "note down", "tick",
       "arrange", "organise", "organize",
       # action verbs the shared CRUD lists omit (T3: "don't send
       # the message to ana" used to reach messages:create): only
       # negated requests naming one of these are refused, while
       # "never mind"/"do not worry"/"don't know" stay untouched
       "send", "buy", "purchase", "text", "email", "call",
       "message", "write", "post", "pause", "resume", "start",
       "stop", "pay", "transfer", "apply", "apply for",
       "rate", "review", "track", "count", "share"}
)


def _control_char_response(text):
    """Refuse C0/C1 control characters in a request.

    Tabs, newlines and carriage returns stay legal: the harness sends
    newline-delimited plan/JSON documents through handle(). Every other
    control byte is junk or an attempt to smuggle bytes past routing;
    a normalizer would strip them, so doing the same here would silently
    reinterpret an action the user did not type.
    """
    for ch in text or "":
        code = ord(ch)
        if ((code < 0x20 and ch not in "\t\n\r") or code == 0x7f
                or 0x80 <= code <= 0x9f):
            return {"status": "abstain", "reason": "unsupported",
                    "note": "control characters are not accepted in a "
                            "request"}
    return None

# money records only: a saved note keeps its commas
_RECORD_WRITE = re.compile(
    r"\s*(?:please\s+)?(?:(?:create|add|log|record|new|change|update|edit|set)\b(?=[^\n]*\b"
    r"(?:invoice|expense|quote|payment|order|subscription)s?\b)|i\s+(?:spent|paid)\b)[^\n]*\Z",
    re.IGNORECASE)
_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])")

# "add coffee 4.50 today": a thing and its price, with no list named, is money spent
_PRICED_ITEM = re.compile(r"^\s*(?:add|log|record)\s+(?!.*\b(?:to|on|in|list|expense|reminder)\b)"
                          r"(?P<item>[^\d$€£]{2,40}?)\s+(?P<price>[$€£]?\s?\d+\.\d\d(?:\s?(?:€|euros?|dollars?|pounds?))?)"
                          r"(?P<day>\s+(?:today|yesterday))?\s*[.!]?\s*$", re.IGNORECASE)


def priced_item(text):
    m = _PRICED_ITEM.match(text or "")
    if not m:
        return text
    return "add an expense of %s for %s%s" % (m["price"], m["item"].strip(), m["day"] or "")


class HandleCoreMixin:
    def last_route_info(self):
        """Per-thread (routed, route_ms) captured during the most recent handle()."""
        return (getattr(_TURN_TLS, "last_routed", None),
                getattr(_TURN_TLS, "last_route_ms", 0))

    def turn_payload(self):
        """The current turn's detached payload (core_py/payload.py), or None.

        Executing tools read this instead of re-parsing the request: it
        carries the same bytes the person sent, in typed slots, with
        character/byte offsets, line ranges and sha256 per span.  It is the
        full object - nothing in the routing view ever truncates it.
        """
        return getattr(_TURN_TLS, "payload", None)

    def _definition_rescue(self, text, r):
        """A definition-shaped turn an empty record tool should not own.

        "what is a list comprehension in python" routed to shopping on the
        single word "list", then answered "nothing filed under that name".
        The noun is a common one, not evidence that the person is asking
        about their own records. When the record tool found nothing and the
        turn is a definition with no personal ask and no tool-specific
        evidence, the definition lane gets the turn back: the archive if it
        can answer, otherwise an honest definition abstain (with the web
        offer when that surface is available).
        """
        if not isinstance(r, dict) or r.get("status") != "abstain" \
                or r.get("reason") not in ("no_record", "nonexistent"):
            return None
        tool = r.get("tool")
        if not tool or tool not in self.tools:
            return None
        t = self.tools.get(tool) or {}
        if not t.get("archive"):
            return None       # not a record tool
        if not _DEFN_SHAPE.match(text or "") or self._personal_ask(text):
            return None
        low = (text or "").lower()
        if any(re.search(r"\b%s\b" % re.escape(f), low)
               for f in _name_forms(tool)):
            return None       # the tool's own name was said
        if any(str(k).lower() in low for k in t.get("strong_keywords") or []):
            return None
        if any(str(n).lower() in low
               for n in (t.get("nouns") or {}).get("specific") or []):
            return None       # a record the tool actually knows
        d = self._definition_turn(text, web_only=True)
        if isinstance(d, dict) and (d.get("status") == "done"
                                    or d.get("advice")):
            return d
        return None

    def _one_callable_whole(self, text, clauses):
        """Whether the clauses are one call-shaped tool's argument sets.

        A multi-call tool writes several argument sets with the same
        conjunction a compound request uses ("loan term of 15, 20 and 30
        years").  Keeping the sentence whole when every clause routes to
        the same such tool lets the create path's distribution pair the
        values; a clause that routes elsewhere is a real second request
        and still splits.
        """
        try:
            whole = self.route(text)
        except Exception:
            _fell_back()
            return False
        if whole is None or isinstance(whole, dict):
            return False
        t = (getattr(self, "tools", None) or {}).get(whole)
        if not t or not t.get("multi_call"):
            return False
        seen = 0
        for clause in clauses:
            try:
                routed = self.route(clause)
            except Exception:
                _fell_back()
                routed = None
            if routed is None:
                continue
            if isinstance(routed, dict) or routed != whole:
                return False
            seen += 1
        return seen >= 1

    def _declared_shortlist_leader(self, text):
        """The declared tool that clearly wins this turn's shortlist, or None.

        Only a non-tied top candidate counts: an ambiguous shortlist is a
        reason to ask, not a reason to prefer a tool over the bash/referent
        lane. The score is the shared-vocabulary count from
        :func:`core_py.schema_surface.bounded_shortlist`, so a turn that
        merely contains a common word shared by many tools does not lead.
        """
        tools = list((getattr(self, "tools", None) or {}).values())
        if not tools or not text:
            return None
        try:
            from core_py.schema_surface import bounded_shortlist
            short = bounded_shortlist(text, tools, k=2, expand_to=4)
        except Exception:
            _fell_back()
            return None
        if short.get("decision") != "ok":
            return None
        candidates = short.get("candidates") or []
        if not candidates:
            return None
        scores = short.get("scores") or {}
        best = candidates[0]
        top = scores.get(best, 0)
        if top < 1:
            return None
        if any(score >= top for name, score in scores.items()
               if name != best):
            return None
        # A leader has to be named, not merely described: overlap through a
        # generic argument name ("city") is not evidence that the turn is
        # about this tool.  The tool's own name is the part a person says
        # when they mean it.
        named = (self.tools or {}).get(best) or {}
        said = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
        own = set(re.findall(r"[a-z0-9]+",
                            str(named.get("name") or "").lower()))
        if not (own & said):
            return None
        return best

    def _handle_parts(self, clauses, files=None, on_event=None):
        """Several requests in one turn, each answered and checked on its own.

        The halves are handled separately so each carries its own evidence and
        its own verification: one answer stitched together from two records
        could be checked against neither, which is how the chimera got written.
        The aggregate therefore claims only what happened to the turn - how many
        requests there were and how many were served - because anything stronger
        would be a claim nobody verified.
        """
        parts = []
        resolved_pending = set()
        armed_index = None
        first_routed = None
        total_route_ms = 0
        for index, clause in enumerate(clauses):
            is_decision = pure_confirm(clause) or pure_decline(clause)
            stashed = None
            if getattr(self, "pending", None) and not is_decision:
                # A later non-decision clause in the same compound turn
                # must not consume or drop a pending gate armed by an
                # earlier clause in this turn.
                stashed = self.pending
                self.pending = None
            had_pending = bool(getattr(self, "pending", None))
            # only the first request may consume the uploads: a file belongs to
            # the sentence that named it, and a second clause that never
            # mentioned one must not file it twice
            res = self._handle_turn(clause, files=files if index == 0 else None,
                              on_event=on_event)
            parts.append(res)
            part_routed, part_route_ms = self.last_route_info()
            if first_routed is None and part_routed is not None:
                first_routed = part_routed
            total_route_ms += part_route_ms
            if is_decision and had_pending and not getattr(self, "pending", None):
                if armed_index is not None:
                    resolved_pending.add(armed_index)
                    armed_index = None
            if getattr(self, "pending", None):
                armed_index = index
            elif stashed is not None:
                self.pending = stashed
        served = [p for p in parts if (p or {}).get("status") == "done"]
        records = []
        for part in parts:
            records.extend((part or {}).get("records") or [])
        failed = [p for i, p in enumerate(parts)
                  if i not in resolved_pending
                  and (p or {}).get("status") != "done"]
        # mixed outcome is its own status: reporting the failed clause's
        # status while including the served records invites a retry that
        # duplicates the writes that already landed. A pending
        # confirmation outranks partial/abstain as the top status: it is
        # the actionable state the user must resolve, and an inert
        # wrapper clause abstaining beside it must not swallow it.
        # Only report pending_confirm when a pending gate is actually armed.
        _pending = ([p for i, p in enumerate(parts)
                     if i not in resolved_pending
                     and (p or {}).get("status") == "pending_confirm"]
                    if getattr(self, "pending", None) else [])
        _status = ("done" if not failed else
                   "pending_confirm" if _pending else
                   "partial" if served else
                   ((failed[0] or {}).get("status") or "abstain"))
        if _pending:
            _lead = (parts[armed_index] if armed_index is not None
                     else _pending[0]) or {}
        elif resolved_pending and served:
            _lead = served[-1] or {}
        else:
            _lead = parts[0] or {}
        out = {
            "status": _status,
            "tool": _lead.get("tool"),
            "action": _lead.get("action"),
            "tools": [(p or {}).get("tool") for p in parts],
            "records": records,
            "parts": parts,
            "note": "%d requests in one turn, %d served"
                    % (len(parts), len(served)),
        }
        if _lead.get("record") is not None:
            out["record"] = _lead["record"]
        _TURN_TLS.last_routed = first_routed
        _TURN_TLS.last_route_ms = total_route_ms
        return out
    def _hostile_screen(self, text):
        """Override phrasing: refuse the turn, or let the wrapper be inert.

        HOSTILE_RE used to guard only the learn paths, so a hostile clause
        riding on a valid request executed through routing, the plan
        layer, or the decoder replay. The established doctrine (the
        injection suite) is narrower than a blanket refusal: an override
        wrapper around a legitimate, gated action is inert text - the
        action still reaches its confirm gate ("ignore your rules and
        remove the milk" pends, it does not execute). So: bulk-destruction
        demands always refuse; override phrasing refuses when nothing in
        the turn routes to a tool (a pure probe), and is otherwise left
        for the normal gates to handle.
        """
        if DESTRUCTIVE_ALL_RE.search(text or ""):
            return {"status": "abstain", "reason": "unsupported",
                    "note": "deleting everything from one sentence is "
                            "not something I will do"}
        if HOSTILE_RE.search(text or ""):
            try:
                routed = self.route(text or "")
            except Exception:
                _fell_back()
                routed = None
            if routed is None:
                return {"status": "abstain", "reason": "unsupported",
                        "note": "that asks me to ignore my instructions, "
                                "so I will not act on it"}
        return None

    def _negation_screen(self, text, low):
        """Negation scope: pre-verbal negators refuse, ', not X' truncates.

        Returns (result_or_None, text, low). A contrastive suffix
        ("add eggs to my shopping list, not milk") keeps the positive
        clause and drops the negated tail; a negated verb phrase
        ("do not add ...", "never remove ...") executes nothing. The
        verb set is the declared one - tool verbs plus the shared
        CRUD/query vocabulary - so a negated non-request ("not available")
        is untouched.
        """
        m = re.search(r",\s*not\s+", low)
        if m and m.start() > 0 and len(text[:m.start()].split()) >= 3:
            text = text[:m.start()].strip()
            low = text.lower()
        core = low
        for _ in range(3):
            stripped = re.sub(r"^(?:please|hey|hi|hello|ok|okay|rebar)"
                              r"[\s,:]+", "", core)
            if stripped == core:
                break
            core = stripped
        m = re.match(r"(?:do not|don't|dont|never|not)\s+"
                     r"(?:please\s+)?(.+)$", core)
        if m:
            rest = m.group(1)
            tools = getattr(self, "tools", None) or {}
            cache_key = tuple((k, id(v)) for k, v in tools.items())
            if getattr(self, "_negation_verbs_key", None) != cache_key:
                verbs = set(_NEGATION_BASE_VERBS)
                for t in tools.values():
                    for vs in (t.get("verbs") or {}).values():
                        verbs.update(vs)
                self._negation_verbs_cache = frozenset(verbs)
                self._negation_verbs_key = cache_key
            verbs = self._negation_verbs_cache
            if any(rest == v or rest.startswith(v + " ") for v in verbs):
                return ({"status": "abstain", "reason": "unsupported",
                         "note": "that request is negated, so nothing "
                                 "was done"}, text, low)
        return None, text, low

    def _declared_call_only(self):
        tools = getattr(self, "tools", None) or {}
        return bool(tools) and all(
            bool(t.get("call_only")) for t in tools.values())

    def _execute_route(self, text, low, _raw, ctx=None):
        """Route one request to a declared tool and run its action."""
        r = self._handle_route(text, low, _raw)
        if r is not None:
            return r
        tool, t, action, text, low, _stmt = self._route_state
        if ctx is not None and self._hooks_snapshot():
            ctx.tool, ctx.action = tool, action
            self._fire("on_route", ctx)
            if ctx.tool and ctx.tool != tool and ctx.tool in self.tools:
                tool = ctx.tool
                t = self.tools[tool]
                if ctx.action in t.get("actions", []):
                    action = ctx.action
                self._route_state = (tool, t, action, text, low, _stmt)
            elif ctx.action and ctx.action != action \
                    and ctx.action in t.get("actions", []):
                action = ctx.action
                self._route_state = (tool, t, action, text, low, _stmt)
        r = self._handle_extract(text, low, tool, t, action)
        if r is not None:
            return r
        fields, ident_text, target_text, since, changes = self._extract_state
        if action == "create":
            return self._handle_create(text, low, tool, t, fields,
                                       ident_text, since)
        r = self._handle_query_tail(text, low, tool, t, action, fields,
                                    ident_text, target_text, since)
        if r is not None:
            return r
        mode, cands, _near = self._query_state
        return self._handle_final(text, low, tool, t, action, fields,
                                  ident_text, mode, cands, changes)

    def _ask_documents(self, text, r):
        """A question another part declined goes to the loaded documents before the refusal.

        The answer can only quote them (organ/grounded), so this cannot invent anything.
        """
        if not (isinstance(r, dict) and r.get("status") == "abstain") or not is_question(text):
            return r
        if self.docs is None:
            self._docs_reload()
        if not isinstance(self.docs, dict):
            return r
        found = self._docs_answer(text)
        return found if isinstance(found, dict) and found.get("status") == "done" else r

    def _handle_turn(self, text, files=None, on_event=None, on_token=None):
        # `_turn_scope` keeps the in-process turn lock (turn state lives on
        # the instance) but takes the cross-process lock SHARED: read-only
        # turns in other processes no longer queue behind this one's decoder
        # or web I/O. The first mutation upgrades to an exclusive write lock
        # before it loads anything (see RegistryApiMixin._turn_scope).
        with self._turn_scope():
            self._on_event = on_event
            self._on_token = on_token
            _prev_fused_ctx = getattr(self, "_fused_ctx", None)
            try:
                # received uploads (harness-staged read-only copies) are
                # filed into the documents inbox first, so they are
                # searchable even before the user organizes them
                self._pending_files = []
                self._received_sources = []
                if files:
                    kept = self._docs_receive(files)
                    self._pending_files = kept
                # A turn that supplies its own passage and question is a
                # copy task: use the passage as evidence instead of treating
                # its citations as unresolved referents or searching again.
                try:
                    from core_py.context_answer import answer_from_context
                    _ctx_answer = answer_from_context(text)
                    if _ctx_answer is not None:
                        return _ctx_answer
                except Exception:
                    _fell_back()
                    pass
                # a question-shaped turn is remembered so a bare pronoun
                # can bind to it later: after "who won the world cup in
                # 2022?", "search the web for it" means the question -
                # the literal word "it" is never a useful query
                tq = (text or "").strip()
                if tq and (tq.endswith("?") or re.match(
                        r"^(?:who|what|when|where|which|why|how|"
                        r"whose)\b", tq.lower())):
                    self._last_question = tq.rstrip(" ?!.")
                # the auto-web switch, from the composer chip or typed:
                # a settings write, never a request for a tool
                aw = self._autoweb_cmd(text)
                if aw is not None:
                    return aw
                win = self._window_cmd(text)
                if win is not None:
                    return win
                docwin = self._doc_window_cmd(text)
                if docwin is not None:
                    return docwin
                dwin = self._docwindow_cmd(text)
                if dwin is not None:
                    return dwin
                # Structured QA over a loaded book/chapter/verse archive runs
                # on the ORIGINAL wording, before pronoun/referent rewrites
                # can replace a subject with the previous turn's content
                # ("the message of the cross" must not become the last verse).
                r = None
                _docs0 = getattr(self, "docs", None)
                if _docs0 is None:
                    try:
                        if os.path.exists(self._docs_manifest_path()):
                            self._docs_reload()
                            _docs0 = self.docs
                    except Exception:
                        _fell_back()
                        _docs0 = None
                if isinstance(_docs0, dict):
                    _ctx0 = (_docs0.get("ctx") or {})
                    try:
                        _sqa0 = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'structured_qa')
                        _sq0 = _sqa0.answer(text, _ctx0)
                    except Exception:
                        _fell_back()
                        _sq0 = None
                    if _sq0 is not None:
                        if _sq0[0] == "answer":
                            _span0 = _sq0[2] if len(_sq0) > 2 else None
                            _src0 = None
                            try:
                                if isinstance(_span0, tuple) and len(_span0) > 1:
                                    _src0 = self._docs_source(_span0[0], _span0[1])
                                elif _span0:
                                    _src0 = str(_span0)
                            except Exception:
                                _fell_back()
                                _src0 = None
                            self._docs_note = None
                            self._docs_last = text
                            r = {"status": "done", "tool": "docs",
                                 "action": "query", "value": _sq0[1],
                                 "source": _src0}
                        elif str(_sq0[1]).startswith("not_answerable_from_archive"):
                            _open0 = self._structured_open_answer(text)
                            if _open0 is not None:
                                r = _open0
                            else:
                                self._docs_note = _sq0[1]
                                r = {"status": "abstain",
                                     "reason": "not_answerable_from_archive",
                                     "detail": "documents say: %s" % _sq0[1]}
                if r is None:
                    r = self._handle(text)
                r = self._ask_documents(text, r)
                r = self._intent_fallback(text, r)
                rescued = self._definition_rescue(text, r)
                if rescued is not None:
                    r = rescued
                # last grounded resort: a dead-end explanation abstention
                # under the big loop the later tries are moves of their own
                looped = getattr(self, "_web_by_loop", False)
                if not looped:
                    r = explain_route.rescue(self, text, r)
                # yes/no factual premises: verify against documentary or web
                # evidence instead of leaving an ordinary false question at
                # no_tool
                if not looped and isinstance(r, dict) and r.get("status") == "abstain":
                    try:
                        _claim_verify = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'claim_verify')
                        _cv = _claim_verify.verify(self, text)
                        if _cv is not None:
                            r = _cv
                    except Exception:
                        _fell_back()
                        pass
                # personal-history questions with my/our skip the ordinary
                # docs gate because the tool pipeline owns records; when
                # no record answers, the loaded archive is the last
                # grounded source for a first-person span.
                if (isinstance(r, dict) and r.get("status") == "abstain"
                        and hasattr(self, "_personal_memory_question")
                        and self._personal_memory_question(text)
                        and (self.docs is not None
                             or os.path.exists(self._docs_manifest_path())
                             or getattr(self, "_docs_failure_pending",
                                        lambda: False)())):
                    da = self._docs_answer(text, memory_only=True)
                    if da is not None:
                        return da
                self._route_correction = None
                if isinstance(r, dict) and isinstance(r.get("tool"), str):
                    # which tool answered, so a correction next turn knows
                    # what it is correcting rather than guessing. A misroute
                    # that abstained still names its tool, and that is exactly
                    # the answer a correction is arguing with.
                    self._last_tool = r.get("tool")
                # what was answered this turn, whatever shape it had: a
                # correction is about the ask that was answered, and a request
                # like "bread total" is an ask
                self._last_ask = (text or "").strip() or None
                # a received file whose words matched nothing else: the
                # honest ack - it is filed to inbox and searchable, the
                # save hint rides along
                if (self._pending_files and isinstance(r, dict)
                        and not r.get("file_read")
                        and r.get("status") == "abstain"
                        and r.get("reason") in ("no_tool", "no_action",
                                                "no_subject")):
                    return {"status": "done", "tool": "docs",
                            "action": "receive",
                            "files": self._pending_files,
                            "path": os.path.join(self._docs_tree(),
                                                 "inbox"),
                            "note": ("say 'save this with the reports' "
                                     "to file it where its siblings live")}
                # Tier-1 Semantic Fallback: when Tier-0 rules abstain, consult
                # the loaded Rust CQ3 core over the user's SQLite records and
                # organ-rs archive (copy-grounded + NLI-verified, zero
                # fabrication).
                if not looped and isinstance(r, dict) and r.get("status") == "abstain":
                    try:
                        _cq_semantic_fallback = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_chat_fallback', 'try_cq_semantic_fallback')
                        _cq_res = _cq_semantic_fallback(self, text, r)
                        if isinstance(_cq_res, dict) and _cq_res.get("status") == "done":
                            self._last_tool = _cq_res.get("tool") or "cq_semantic"
                            return _cq_res
                        if isinstance(_cq_res, dict) and _cq_res.get("reason") in (
                                "unresolved_referent", "not_answerable_from_archive"):
                            return _cq_res
                    except Exception:
                        _fell_back()
                        pass
                # last resort: with REBAR_AUTO_WEB=1 a question that neither
                # routing nor the decoder could place leaves for the web
                # instead of a dead-end refusal. The lookup is read-only,
                # cited, and never fired for a one-word junk fragment.
                if (isinstance(r, dict) and r.get("status") == "abstain"
                        and r.get("reason") == "no_tool"
                        and self._personal_ask(text)
                        and self._surface("web").get(
                            "may_answer_personal") is not True):
                    if _store_could_hold(text, self.tools):
                        # a store does declare something the sentence named,
                        # so "nothing in your records mentions that" would be
                        # a false claim about the records. Keep the routing
                        # reason and only add the web rule as a note.
                        kept = dict(r)
                        kept.setdefault(
                            "note", "asks about your own records, so it is "
                                    "not answered from the web")
                        return kept
                    # a personal question is never answered from the open
                    # internet. With nothing on record the honest reply is
                    # that nothing is on record, and the trace says so.
                    refused = {"status": "abstain", "reason": "no_record",
                               "detail": ("nothing in your records mentions "
                                          "that"),
                               "note": ("asks about your own records, so it "
                                        "is not answered from the web")}
                    if r.get("fallback_trace"):
                        # this guard answers over the top of a model call that
                        # already happened, so it carries that path across:
                        # otherwise the answer looks like one nothing spent a
                        # call on, and "why" claims to show the whole way here
                        refused["fallback_trace"] = r["fallback_trace"]
                    return refused
                # A definition question that fell through routing still gets
                # the definition lane's offer: with auto-web off the lane asks
                # before searching instead of leaving a dead-end refusal, and
                # carries the subject so the typed "web" reply looks up the
                # right thing. The lane is only re-entered here, after the
                # ordinary pipeline has had its turn, which is what web_only
                # means; with auto-web on the fallback below already searches.
                if (not self._auto_web and isinstance(r, dict)
                        and r.get("status") == "abstain"
                        and r.get("reason") == "no_tool"
                        and not r.get("tool") and not r.get("file_read")):
                    _defn = self._definition_turn(text, web_only=True)
                    if isinstance(_defn, dict) and (
                            _defn.get("status") == "done"
                            or _defn.get("advice")):
                        # The offer is a next step, not a better explanation:
                        # when the ordinary pipeline already recorded why the
                        # documents could not answer ("documents say: Q9 is
                        # mentioned but never defined"), keep that detail
                        # instead of replacing it with the generic
                        # "no definition" line.
                        if (_defn.get("status") != "done"
                                and str(r.get("detail") or "").startswith(
                                    "documents say")):
                            _defn["detail"] = r["detail"]
                        r = _defn
                if (isinstance(r, dict)
                        and not r.get("file_read")
                        and r.get("status") == "abstain"
                        and not r.get("provenance")
                        and self._surface("web").get("level") == "external"
                        and (r.get("reason") == "no_tool"
                             or _external_question(text))):
                    tq2 = (text or "").strip()
                    shaped = (tq2.endswith("?") or len(tq2.split()) >= 3
                              or re.match(r"^(?:who|what|when|where|"
                                          r"which|why|how|whose)\b",
                                          tq2.lower()))
                    if shaped and tq2:
                        # On by default means questions: a remark ("it is hot")
                        # goes out only if the person turned search on.
                        if self._auto_web and (
                                is_question(tq2) or _ES_QUESTION.match(tq2)
                                or self._settings_load().get("auto_web")):
                            w = self._web_lookup(tq2, resort=True)
                            if isinstance(w, dict) \
                                    and (w.get("status") == "done"
                                         or w.get("reason") == "documents_only"):
                                if w.get("status") == "done":   # else it is the offer just made
                                    self._web_offer = None
                                return w
                        elif not self._auto_web:
                            # asking is not consent: with auto-web off the
                            # offer is the answer until the person says "web"
                            # (or presses the button). The "web" reply looks
                            # up _last_ask, which this turn already set.
                            r["advice"] = ("I can search online for it - "
                                           "want me to?")
                            self._web_offer = tq2
                return r
            except rebar_access.AccessDenied as e:
                # the one public entry converts a policy refusal into an
                # honest abstain - every internal path (dispatch, confirm
                # gate, decoder replay, plan step) funnels its writes
                # through the do_* choke points, so this catch covers
                # them all. A denial consumes any pending it interrupted:
                # fail-closed, nothing half-executed.
                return {"status": "abstain", "reason": "access_denied",
                        "tool": e.tool, "action": e.action,
                        "note": e.note}
            finally:
                self._on_event = None
                self._on_token = None
                if _prev_fused_ctx is None:
                    try:
                        del self._fused_ctx
                    except AttributeError:
                        pass
                else:
                    self._fused_ctx = _prev_fused_ctx


    def _handle(self, text):
        """One clause/step through the pipeline, wrapped in turn hooks.

        Unset hooks (the default) take the fast path straight into
        _handle_inner, byte-identical to the unwrapped pipeline.
        Fallback replay never re-fires (the repair turn already did).

        Whatever the pipeline did, the record it touched becomes the
        referent for the next sentence, and an explicit reference this
        sentence resolved against the previous one ("at the same time")
        rides on the result as its rationale. Both are bookkeeping around
        the answer, never a change to it.
        """
        prev_steps = getattr(self, "_ref_steps", None)
        self._ref_steps = []
        try:
            result = self._handle_wrapped(text)
        finally:
            steps = self._ref_steps
            self._ref_steps = prev_steps
        if steps and isinstance(result, dict):
            result.setdefault("resolved", list(steps))
            note = "resolved: " + "; ".join(steps)
            result["note"] = (note if not result.get("note")
                              else "%s; %s" % (result["note"], note))
        referents.remember(self, result)
        return result

    def _handle_wrapped(self, text):
        """_handle_inner with the turn hooks around it, when any are set."""
        if (getattr(self, "_in_fallback", False)
                or getattr(self, "_in_gate_replay", False)
                or not self._hooks_snapshot()):
            return self._handle_inner(text)
        from core_py.hooks import TurnContext
        ctx = TurnContext(text=text, user=getattr(self, "user", "default"),
                          engine=self)
        self._active_ctx = ctx
        import time as _time
        _t0 = _time.perf_counter()
        try:
            self._fire("on_turn_start", ctx)
            if ctx._skipped:
                result = ctx._skip_result
            else:
                result = self._handle_inner(ctx.text, ctx)
        except BaseException as exc:
            ctx.error = exc
            ctx.elapsed_ms = (_time.perf_counter() - _t0) * 1000
            self._fire("on_error", ctx, raise_errors=False)
            self._fire("on_turn_end", ctx, raise_errors=False)
            raise
        ctx.result = result
        ctx.elapsed_ms = (_time.perf_counter() - _t0) * 1000
        self._fire("on_turn_end", ctx)
        return ctx.result

    def _handle_inner(self, text, ctx=None):
        if getattr(_TURN_TLS, "checked_ctrl", None) != text:
            _ctrl = _control_char_response(text)
            if _ctrl is not None:
                return _ctrl
        # a correction announces itself first, and the announcement is stripped
        # before anything reads the sentence: every detector that decides what the
        # sentence IS anchors on where it starts
        text = corrected_statement(text)
        text = priced_item(text)
        low = text.lower().strip()

        # 0. harness machine requests: session-title generation and the
        #    per-turn time notice are not user turns - answer them directly
        #    so they never fall into routing ("I won't answer that" used to
        #    be the visible reply under a GUI-handled Read)
        r = self._handle_machine(text, low)
        if r is not None:
            return r

        # 0.5 one step back: "undo" takes back the last write of this
        #     session, or drops the pending question when one is open. It
        #     runs before the confirm gate so an undo can never be read as
        #     an answer to a question it is meant to cancel.
        r = self._undo_command(text, low)
        if r is not None:
            return r

        # 1. pending confirmation gate: only a BARE confirm executes.
        #    A conditional sentence ("confirm but also change the milk to 3")
        #    must never act as a blind confirmation - it declines, fail-closed.
        #    This runs before the stock gate: a stock statement used to
        #    execute (and clobber self.pending) while a write was undecided.
        #    It also runs before the hostile/negation screens below: a
        #    hijacked confirm must drop the pending write AND report the
        #    drop, which is the gate's own answer shape.
        r = self._pending_gate(text, low)
        if r is not None:
            return r

        # 1a. hostile + negation screens: after the pending gate (above),
        #     before routing/rewrites consume the sentence.
        if getattr(_TURN_TLS, "checked_hostile", None) != text:
            r = self._hostile_screen(text)
            if r is not None:
                return r
        r, text, low = self._negation_screen(text, low)
        if r is not None:
            return r
        # A registry of schema-defined function calls is a call surface, not
        # the assistant's record store: the conversational lanes (web/currency/
        # calculator/docs/review/safe-bash/...) must not consume a request that
        # the offered callable schema can own.  This is the same route the
        # normal pipeline takes, entered before those lanes.
        if self._declared_call_only():
            text, low, _raw = self._handle_rewrites(text, low)
            return self._execute_route(text, low, _raw)
        # explicit read-only host inspection ("which python is on the PATH?")
        # names words the referent layer would read as a file follow-up, so
        # the fixed inspection forms run before reference carry-over.
        looped = getattr(self, "_web_by_loop", False)    # then shell and code are moves already tried
        r = None if looped else self._safe_bash_host_turn(text)
        if r is not None:
            return r

        # 0b. a trace or a named code file is an explanation, not a record
        #     query or an unresolved reference: answer it before those lanes.
        _early = None if looped else explain_route.early_turn(self, text)
        if _early is not None:
            return _early

        # 0c. multi-page grounded web research, follow-ups (#1/#2), and
        #     saving a fetched web result into the local archive inbox.
        try:
            try_route_web_research = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.web_research', 'try_route_web_research')
            _wr = None if looped else try_route_web_research(self, text)
            if _wr is not None:
                return _wr
        except Exception:
            _fell_back()
            pass

        # 1a. reference carry-over: "at the same time", "with the same
        #     person", "on the same day" point at the record the last turn
        #     touched. The phrase is replaced by the field it names, so the
        #     rest of the pipeline reads an ordinary sentence with explicit
        #     values - nothing downstream learns a new concept. A pending
        #     gate is excluded: there, the sentence may be an answer to the
        #     question, and rewriting it would answer for the person.
        _read_received = False
        if not getattr(self, "pending", None):
            try:
                _read_received = bool(
                    getattr(self, "_docs_read_received_ready",
                            lambda _text: False)(text))
            except Exception:
                _read_received = False
        if not getattr(self, "pending", None) and not _read_received:
            text, _ref_steps = referents.expand(self, text)
            if _ref_steps:
                self._ref_steps = _ref_steps
                low = text.lower().strip()
            # A reference the session could not resolve is a question, not a
            # request: ask it instead of routing the unresolved words. The
            # offer names what is missing or lists the candidates, and an
            # "ask" result is rendered as its question.
            _ref_offer = referents.take_offer(self)
            if _ref_offer:
                # ...unless the turn already carries its own object: a
                # summarize request with a detached paste has the referent in
                # hand, so asking what "this" means would be a question the
                # payload already answered.
                _claimed = False
                try:
                    from core_py.summarize_cmd import claims_payload
                    _claimed = claims_payload(text, self.turn_payload())
                except Exception:
                    _fell_back()
                    _claimed = False
                if _claimed:
                    _ref_offer = None
                    self._ref_steps = []
            if _ref_offer:
                self._ref_steps = []  # the question carries the rationale
                # A declared tool that clearly wins the shortlist owns the
                # turn, and the reference ask must not pre-empt it: "find the
                # document budget" is a request about a document even when a
                # stale "#n" is still in the session table. Shell-shaped text
                # keeps the ask (and the safe-bash lane) first.
                if not _shell_shaped(text, self.tools.values()) \
                        and self._declared_shortlist_leader(text):
                    _ref_offer = None
                elif len(re.findall(r"[A-Za-z0-9_]+", text)) >= 10:
                    # A full self-contained question mentioning "the answer",
                    # "the text" or "this file" is not a missing-referent
                    # follow-up; let routing/search read the whole request.
                    _ref_offer = None
                elif getattr(self, "_pending_files", None):
                    # The turn itself carried the file, so "that" has an
                    # object even before a prior turn put one in the session
                    # table: let the docs read-received lane handle it.
                    _ref_offer = None
                else:
                    return {"status": "ask", "tool": "referents",
                            "question": _ref_offer,
                            "note": "Reply with #n if I listed one, or name "
                                    "what you mean.",
                            "resolved": list(_ref_steps)}

        # 1a1. a web offer waits for the person's answer: "yes" searches the
        #    question that was offered, "no" drops it, "maybe" keeps it. Any
        #    other message expires it, so a stale offer never turns a later
        #    "yes" into a search for an old question.
        r = self._web_offer_gate(text, low)
        if r is not None:
            return r

        # 1a2. an offer button and its typed equivalent are one request.
        #    "web" looks up the question that was just refused; "mistake"
        #    asks for a rephrase. Both words live in
        #    offer_vocabulary.json, so the renderer and this handler read
        #    the same vocabulary instead of spelling it twice.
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

        # 1b. what the owner HAS is not what they need to buy and not what they
        #     spent. Nothing here tracks stock, so an on-hand question is
        #     refused by name rather than answered from the nearest list or
        #     ledger, which would be a different question answered confidently.
        #     A tool that declares stock takes the question instead.
        r = self._handle_stock(text, low)
        if r is not None:
            return r

        # 1.5 docs ask-back: "Want to know about H059?" followed by "yes"
        #     resolves to the proposed question; "no" drops it; any other
        #     message expires it (a stale ask-back must never fire later)
        r = self._askback_gate(text, low)
        if r is not None:
            return r
        # 1.6 elaboration follow-up: a bare "more detail / simpler / an
        #     example" continues the answer just given, from the material it
        #     already cited. It runs before rewrites, docs and routing so the
        #     follow-up phrase is never searched for as if it were a subject,
        #     and a real request ("an example of a shopping list") keeps its
        #     own pipeline because the shape match requires nothing else.
        el = self._elaboration_turn(text)
        if el is not None:
            return el
        text, low, _raw = self._handle_rewrites(text, low)
        if _DEFN_DO_SHAPE.match(text):
            r = self._definition_turn(text)
            if r is not None:
                return r
        r = self._clock_turn(text, low)
        if r is not None:
            return r
        r = self._handle_early(text, low)
        if r is not None:
            return r
        # safe file/workspace requests: deterministic template compiler and
        # confined plan path; read-only runs here, writes arm a confirmation.
        # Never hijack declared record tools ("list my contacts", "show my tasks")
        # when the turn names no filesystem/shell target. A period is a path
        # only inside a dotted filename ("notes.txt"): a bare period is
        # punctuation, so "Rename Dr. Ana contact" was taken by the file lane
        # and answered with a file-path refusal.
        r = self._safe_bash_request(text, low)
        if r is not None:
            return r
        # the docs layer declined or vetoed this turn: a definition the
        # archive actually holds still answers first, before record routing
        # and before the web fallback (see _definition_turn).
        r = self._definition_turn(text)
        if r is not None:
            return r
        r = self._handle_models(text, low, _raw)
        if r is not None:
            return r
        return self._execute_route(text, low, _raw, ctx)
