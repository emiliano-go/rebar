"""Turn helper mixin used by the big-loop lanes and organ moves."""
from core_py.loud import fell_back as _fell_back
import os
import re
import threading

is_question = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.fact_recall', 'is_question')
from core_py.voice_lines import month_name, say, weekday_name
from core_py.shared_words import (_name_forms, _slip, _vocabulary,
                                  corrected_statement)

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

    def _names_a_store(self, text):
        """"all my expenses" has an end and is asked about entry by entry; "everything" has none."""
        said = set(re.findall(r"\w+", text.lower()))
        return any(name in said or name.rstrip("s") in said for name in self.tools)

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
        if DESTRUCTIVE_ALL_RE.search(text or "") and not self._names_a_store(text):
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
        if ctx is None:
            ctx = getattr(self, "_active_ctx", None)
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
