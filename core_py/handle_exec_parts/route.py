"""Route half of HandleExecMixin."""
from core_py.handle_exec_parts.common import *  # noqa: F401,F403
from core_py.handle_exec_parts.common import (_TURN_TLS, _date_words, _has_word, _noun_rx, _owned_lesson, _question_shape, _verb_hit, _verb_positions, _vocabulary, _without_date)  # noqa: F401

_CONDITIONAL_WRITE_GUARD_RE = re.compile(
    r"^\s*(?:"
    r"(?:if|when|whenever|suppose|supposing|assuming|in\s+case|provided\s+that)\b"
    r"|(?:check|see|tell\s+me|let\s+me\s+know|find\s+out|verify)\s+(?:if|whether)\b"
    r")",
    re.I,
)
_WRITE_ACTIONS = frozenset(("create", "edit", "delete"))


def _is_conditional_write(low: str, action: str) -> bool:
    return action in _WRITE_ACTIONS and bool(_CONDITIONAL_WRITE_GUARD_RE.match(low or ""))


class RouteMixin:
    def _prov_mark(self, key, value):
        stack = getattr(self, "_prov_stack", None)
        if stack:
            stack[-1][key] = value
    def _docs_failure_pending(self):
        """Whether a recorded archive failure should speak for this turn.

        Only while no archive is loaded: one that is loaded answers, and a
        stale record must never overrule it. The record is read through the
        docs layer that wrote it (the tool package), so an engine without
        that layer simply has no pending failure.
        """
        if getattr(self, "docs", None) is not None:
            return False
        state = getattr(self, "_docs_failure_state", None)
        if callable(state):
            try:
                return state() is not None
            except Exception:
                return False
        return bool(getattr(self, "_docs_failure", None))
    def _semantic_fallback(self, text):
        """Learned router, consulted only where keyword routing abstained.

        Off unless REBAR_SEMANTIC_FALLBACK=1, so nothing above this call pays
        for the import or the model load. Never raises: an unavailable or
        failing module leaves the caller on the unchanged no_tool path. The
        result is adopted only when the live registry declares both the tool
        and the action it produced.
        """
        if os.environ.get("REBAR_SEMANTIC_FALLBACK") != "1":
            return None
        try:
            from organ import semantic_route
            if not semantic_route.available():
                return None
            # The learned router carries the same 120-byte window as the
            # decoder: hand it the command with pasted payload detached,
            # instead of a request it must refuse unread (core_py/payload.py).
            from core_py import payload as _payload
            _routing_text, _view = _payload.routing_view(text)
            got = semantic_route.route(_routing_text, tools=self.tools)
            if not isinstance(got, dict):
                return None
            tool = got.get("tool")
            action = got.get("action")
            t = self.tools.get(tool)
            if t is None or action not in (t.get("actions") or ()):
                return None
            return tool, action
        except Exception:
            return None
    def _semantic_action_fallback(self, text, tool):
        """Learned action for a keyword-chosen tool whose rule action is None.

        Off unless REBAR_SEMANTIC_FALLBACK=1. Adopts ONLY the learned action,
        and only when the learned tool equals the keyword-chosen tool and the
        action is declared for that tool; it never changes the tool and never
        raises. When the learned tool differs, the caller keeps no_action.
        """
        if os.environ.get("REBAR_SEMANTIC_FALLBACK") != "1":
            return None
        try:
            from organ import semantic_route
            if not semantic_route.available():
                return None
            # The learned router carries the same 120-byte window as the
            # decoder: hand it the command with pasted payload detached,
            # instead of a request it must refuse unread (core_py/payload.py).
            from core_py import payload as _payload
            _routing_text, _view = _payload.routing_view(text)
            got = semantic_route.route(_routing_text, tools=self.tools)
            if not isinstance(got, dict):
                return None
            if got.get("tool") != tool:
                return None
            action = got.get("action")
            t = self.tools.get(tool)
            if t is None or action not in (t.get("actions") or ()):
                return None
            return action
        except Exception:
            return None
    def _relevance_index(self):
        """Cached catalogue index for the relevance score.

        Rebuilt when the tool set changes (names are the registry's
        identity); one index per ToolCtl, so a 369-tool stress catalogue is
        tokenized once, not once per turn.
        """
        tools = self.tools
        key = (len(tools), tuple(sorted(tools)))
        if getattr(self, "_rel_index_key", None) != key:
            from core_py.relevance import SpecIndex
            self._rel_index = SpecIndex(tools)
            self._rel_index_key = key
        return self._rel_index
    def _relevance_decision(self, text, t, tool):
        """(accept, probability, features) from the calibrated score.

        The threshold is an expected-utility operating point, not a count:
        REBAR_RELEVANCE_TAU moves it for an experiment without changing the
        score itself.
        """
        from core_py import relevance as _rel
        try:
            tau = float(os.environ.get("REBAR_RELEVANCE_TAU")
                        or _rel.TAU)
        except (TypeError, ValueError):
            tau = _rel.TAU
        try:
            accept, prob, feat = _rel.decide(
                text, t, self._relevance_index(), tau=tau)
        except Exception:
            # A decision layer that raises would take the whole turn down.
            # Failing closed keeps the abstention the rules already
            # produced; the score is an addition, never a requirement.
            return False, 0.0, {}
        self._prov_mark("relevance", "%.2f" % prob)
        return accept, prob, feat
    def _field_followup(self, text):
        rec = getattr(self, "_last_record", None)
        if not rec or not rec.get("id"):
            return None
        t = self.tools.get(rec.get("tool")) or {}
        fields = t.get("fields") or {}
        m = self._FOLLOW_FIELD_RE.match(text or "")
        if not m:
            return None
        field = m.group("field").lower()
        if field not in fields or field in ("id", "title", "item", "source"):
            return None
        value = m.group("value").strip()
        ftype = fields[field]
        fn = getattr(self, "ex_" + ftype, None)
        parsed = fn(value) if fn else None
        if parsed is None and ftype == "person":
            parsed = self._snap_person(value)
        if parsed is None:
            return None
        old = next((r for r in self._read(rec["tool"])
                    if r.get("id") == rec.get("id")), None)
        if old is None:
            return None
        changes = {field: parsed}
        self.pending = {"action": "edit", "tool": rec["tool"],
                        "record": old, "changes": changes}
        return {"status": "pending_confirm", "tool": rec["tool"],
                "action": "edit", "record": old, "changes": changes,
                "echo": "Edit '%s' -> %s? say confirm"
                        % (old.get("item", old.get("title", old["id"])),
                           changes)}
    def _memory_gate(self, text, tool=None, t=None, action=None,
                     outcome="no_tool"):
        """Hand a refused personal-history turn to the docs lane.

        A record store holds a structured subset of a person's history; when
        it holds no record (no_tool, no_record, nonexistent) the archive may
        still hold the evidence, and a false abstention is worse than a cited
        answer. Callers run this only on a refusal, so a store that answered
        is never pre-empted. A clear store command stays with its store: the
        turn names the store, the reading was decisive, and the archive is
        not that store. The docs lane applies its own access policy and
        returns None when it has no grounded answer, so the refusal survives
        instead of being papered over.
        """
        if outcome not in ("no_tool", "no_record", "nonexistent"):
            return None
        if not memory_gate.personal_history(text):
            return None
        if tool is not None and action != "query":
            # a write is a command even when it fails: the archive cannot
            # create, edit or delete the record the person asked for
            return None
        dominant = bool(tool is not None and self._route_is_dominant())
        if tool is not None and t is not None and dominant \
                and memory_gate.names_store(text, t):
            return None
        if not (self.docs is not None
                or os.path.exists(self._docs_manifest_path())
                or self._docs_failure_pending()):
            return None
        try:
            got = self._docs_answer(text)
        except Exception:
            return None
        if isinstance(got, dict) and got.get("reason") == "archive_unavailable":
            # The archive was expected and could not be read: that failure is
            # the answer, not something to paper over with the record store's
            # refusal it happened to follow.
            return got
        if not memory_gate.acceptable_answer(got):
            return None
        got = dict(got)
        got["handoff"] = {
            "from": tool or "none",
            "why": ("no record in %s, so the documents were read" % tool
                    if tool else
                    "no tool matched, so the documents were read"),
            "route_dominant": dominant,
        }
        return got

    def _chain_gate(self, text):
        """Hand a relation-chain question to the docs lane.

        "The spouse of the author of X" is answered by several statements,
        not by one record, and no record store owns it: when nothing routed
        the turn, the archive is the only place the hops can be read. The
        docs lane applies its own access policy and returns None when it has
        no grounded answer, so the refusal survives instead of being papered
        over.
        """
        if not (self.docs is not None
                or os.path.exists(self._docs_manifest_path())):
            return None
        try:
            from organ.consumer.relation_chain import chain_shape
        except Exception:
            try:
                from relation_chain import chain_shape
            except Exception:
                return None
        if not chain_shape(text):
            return None
        try:
            got = self._docs_answer(text)
        except Exception:
            return None
        if os.environ.get("REBAR_CHAIN_DEBUG"):
            import sys as _sys
            _sys.stderr.write("chain_gate: %r\n" % (got,))
        if not memory_gate.acceptable_answer(got):
            return None
        return got

    def _classify_action(self, text, low, tool, t, declared, _stmt,
                         _keyword_route_tool):
        """Action from CRUD verbs, tool verbs, statements and relevance."""
        if any(low.startswith(v) for v in QUERY_VERBS) \
                and "query" in t["actions"]:
            # a leading query word is a query only when the tool can read:
            # a call-shaped tool that cannot is still being asked to run
            # ("Find the hypotenuse ..."), so the declared verb family
            # below gets its say instead of an action_not_allowed refusal
            action = "query"
        elif _question_shape(low) and any(
                low.startswith(v) for v in
                CREATE_VERBS + EDIT_VERBS + DELETE_VERBS):
            # "add milk?" is a command with a question mark on it, not a
            # query: the imperative leads, so the trailing punctuation
            # cannot turn the write into a read that looks for a record
            # named "milk?" and answers nonexistent.
            for aname, verbs in (("create", CREATE_VERBS),
                                 ("delete", DELETE_VERBS),
                                 ("edit", EDIT_VERBS)):
                if any(low.startswith(v) for v in verbs):
                    action = aname if aname in t["actions"] else None
                    break
        elif _question_shape(low):
            # question-shaped text: read-only, no matter which verbs it
            # contains. A tool WITH a query action gets the query; a
            # call-shaped tool without one falls through to its declared
            # per-tool verbs below (its call IS the read-only compute)
            action = "query" if "query" in t["actions"] else None
        elif re.search(r"\bneeds?\s+to\s+go\s+on\s+(?:my|the|your)\b", low):
            # passive list frame ("milk needs to go on my shopping
            # list"): the destination, not a verb, carries the action -
            # without this the noun "list" misreads it as a query
            action = "create" if "create" in t["actions"] else None
        elif re.search(r"\bis\s+what\s+i\s+(?:spent|paid)\b", low):
            # cleft expense ("25 dollars on lunch is what i spent"): the
            # amount and item are already in the sentence, fronted
            action = "create" if "create" in t["actions"] else None
        elif PUT_OFF_RE.match(low):
            action = None
        else:
            # comma-fronted requests ("my shopping list to, add milk")
            # carry the verb in the trailing clause; the noun that fired
            # the route sits before the comma and is itself verb-shaped
            # ("list" is a query verb), so the earliest-verb rule would
            # misread the noun as the action. Classify on the trailing
            # clause when it starts with a CRUD verb; otherwise scan the
            # whole text as before.
            scan = low
            m = re.match(r"^[^,:]+[:,]\s*(\S+)", low)
            if m:
                lead = m.group(1)
                for _, verbs in ((None, CREATE_VERBS), (None, DELETE_VERBS),
                                 (None, EDIT_VERBS)):
                    if _verb_hit(lead, verbs):
                        scan = re.split(r"[:,]", low, maxsplit=1)[1].strip()
                        break
            action = None
            best = None
            # Exact verb names first; the inflection/slip pass only decides
            # when no group has an exact verb. 'reschedule' is an edit verb,
            # and letting the create pass match it to 'schedule' two slips
            # away turned rescheduling a meeting into a second meeting.
            for exact in (True, False):
                for name, verbs in (("create", CREATE_VERBS),
                                    ("delete", DELETE_VERBS),
                                    ("edit", EDIT_VERBS),
                                    ("query", QUERY_VERBS)):
                    p = _verb_positions(scan, verbs, exact=exact)
                    if p is not None and (best is None or p < best):
                        best = p
                        action = name
                if action is not None:
                    break
            # "we need <item>" is a create only when no explicit verb
            # matched and it is not a "we need to <verb>" wrapper.
            if action is None and "create" in t["actions"] \
                    and re.search(r"\bwe need\s+", scan) \
                    and not re.search(r"\bwe need to\b", scan):
                action = "create"
            # 4.4b a typo'd delete verb cannot be classified, but the
            #     "W X from Y" shape with W a near-miss of a delete verb
            #     is unmistakably a delete; the weak "list" noun must
            #     not turn it into a false query success. Classify it as
            #     the delete it plainly is instead of refusing: the
            #     confirm gate still asks before anything is removed,
            #     and a refusal here left the request unanswered with
            #     the store and the record both already identified.
            if action == "query" and " from " in scan:
                w = scan.split(" ", 1)[0]
                if not _verb_hit(w, QUERY_VERBS) and any(
                        self._edit_le(w, v, 2) for v in DELETE_VERBS):
                    action = "delete"
            # destination frame: an unknown verb in front of a value and a
            # destination ("register milk to my shopping list") is a
            # create - the query reading comes only from the noun "list"
            # itself firing as a query verb. Question-shaped text never
            # reaches here (classified above).
            if action == "query" and "create" in t["actions"] \
                    and re.search(r"\bto\s+(?:my|the|your)\s+"
                                  r"(?:shopping|reading)\s+list\b", scan):
                action = "create"
        # "assign the login issue to Pablo": assign is not a CRUD verb, but
        # a tool that declares an assignee reads it as an edit of that
        # field. Only when no other verb classified the turn - "open an
        # issue and assign it to Pablo" is still a create.
        if action is None and "edit" in t["actions"] \
                and "assignee" in (t.get("fields") or {}) \
                and re.search(r"\bassign(?:ed|ing)?\b", low):
            action = "edit"
            # the target after "to" is the assignee itself, not a value with
            # a field cue in front of it ("assign the login issue to Pablo")
            self._assign_target = True
        # 4.5 contract v2: per-tool verb overrides. A tool declaring
        # "verbs": {"create": [...]} classifies on its OWN vocabulary -
        # BFCL-style call verbs (calculate, find, get, ...) work without
        # teaching the model to create on "find my keys". Question-shaped
        # texts never reach here: relevance between a call and a
        # lookalike chit-chat question is semantic, and the syntactic
        # layer must refuse rather than guess (the decoder owns that gap)
        if action is None or action not in t["actions"]:
            # A generic CRUD reading the tool cannot perform is not a
            # decision: "get me the directions" reads as a query, and a
            # call-shaped tool has only its call. The tool's own declared
            # vocabulary gets to reclassify it.
            for aname, vlist in (t.get("verbs") or {}).items():
                if aname in t["actions"] and _verb_hit(low, vlist):
                    # call semantics: the request must name the tool's own
                    # vocabulary (ALL strong keywords hit, prefix-tolerant
                    # for code identifiers). "find the area of a circle"
                    # must NOT call calculate_triangle_area; the real
                    # benchmark relevance wall is semantic, and this is
                    # the honest syntactic floor under it.
                    # Compound (underscored) strong keywords are route
                    # handles (contract v3 full-name keywords), not
                    # spoken vocabulary - they are exempt from the
                    # all-hit requirement.
                    strong = [k for k in (t.get("strong_keywords") or [])
                              if "_" not in k]
                    if not strong or all(
                            re.search(r"\b%s" % re.escape(k), low)
                            for k in strong):
                        action = aname
                    break
        if action is None and "create" in t["actions"] \
                and re.search(r"\bexpense\s+of\s+\d", low):
            # "jot down an expense of 40 for dinner": the amount frame
            # carries the action when the verb is outside the vocabulary
            action = "create"
        if action is None and _stmt and tool == _stmt and "create" in t["actions"]:
            # the sentence stated a thing about the owner's own world instead
            # of asking for one, so it is a create with no create verb in it.
            # Only the store that claimed the sentence, and only its own
            # create, so a statement about a meeting still belongs to meetings.
            action = "create"
        if action is None and _keyword_route_tool == tool:
            learned_action = self._semantic_action_fallback(text, tool)
            if learned_action is not None:
                action = learned_action
        if action is None and declared and t.get("verbs") \
                and _keyword_route_tool == tool:
            # The router already chose this call-shaped tool from the
            # request's own words: a question about what it computes
            # ("what is the exact birthdate of ...") is that call in plain
            # English, not chit-chat.  Without this the turn abstained with
            # the right tool and no action, losing a call it had identified.
            from core_py.spec_evidence import evidence as _spec_ev
            _ev = _spec_ev(text, t)
            strong = [k for k in (t.get("strong_keywords") or [])
                      if "_" not in k]
            if (strong and all(re.search(r"\b%s" % re.escape(k), low)
                               for k in strong)) \
                    or (_ev["name_hits"] >= 1 and _ev["hits"] >= 1):
                action = next((a for a in declared if a in t["actions"]),
                              None)
        # Calibrated relevance is the decision at the margin: when the verb
        # and CRUD readings produced no usable action, the contract-evidence
        # score can still ground a call - and only then. It never overrides a
        # decision the rules already made, so the measured high-precision
        # refusals keep their verdict and the score only fills the gap they
        # leave. The action itself is chosen from the tool's own verb family
        # and declared fields, not from the model-wide CRUD reading that
        # just failed to apply.
        if (action is None or action not in t["actions"]) and declared:
            accept, _prob, _feat = self._relevance_decision(text, t, tool)
            if accept:
                from core_py.relevance import select_action
                chosen = select_action(text, t) or (
                    declared[0] if len(declared) == 1 else None)
                if chosen in t["actions"]:
                    self._prov_mark("action", "relevance")
                    action = chosen
        return action

    def _route_declared(self, tool, t, text, low, _stmt):
        """Declared-verb/action routing; returns a response, 'routed', or None."""
        declared = t.get("actions") or []
        if t.get("verbs"):
            from core_py.spec_evidence import evidence as _spec_ev
            strong = [k for k in (t.get("strong_keywords") or [])
                      if "_" not in k]
            _ev = _spec_ev(text, t)
            for aname, vlist in t["verbs"].items():
                if aname in declared and _verb_hit(low, vlist) \
                        and ((not strong or all(
                            re.search(r"\b%s" % re.escape(k), low)
                            for k in strong))
                             or (_ev["name_hits"] >= 1
                                 and _ev["hits"] >= 2)):
                    self._prov_mark("action", "declared_verb")
                    self._route_state = (tool, t, aname, text, low, _stmt)
                    return "routed"
        if len(declared) == 1 and call_grounded(text, t):
            self._prov_mark("action", "declared")
            self._route_state = (tool, t, declared[0], text, low, _stmt)
            return "routed"
        _authority = os.environ.get("REBAR_SPEC_AUTHORITY",
                                    "override").strip().lower()
        if len(declared) == 1 and str(t.get("description") or "").strip() \
                and _authority not in ("0", "off") \
                and (_authority in ("1", "all")
                     or getattr(self, "_route_spec_override", False)):
            return {"status": "abstain", "reason": "no_action",
                    "tool": tool}

        # 3.95 learned fallback action. Only a route adopted above has
        #      _semantic_action set; a declared action is used directly, and
        #      anything undeclared falls through to the verb rules below.
        if self._semantic_action is not None:
            if self._semantic_action in t["actions"]:
                self._prov_mark("action", "semantic")
                self._route_state = (tool, t, self._semantic_action,
                                     text, low, _stmt)
                return "routed"
            self._semantic_action = None
        return None

    def _handle_route(self, text, low, _raw):
        self._semantic_action = None
        self._assign_target = False
        self._route_correction = self._corrected_tool(_raw)
        follow = self._field_followup(text)
        if follow is not None:
            return follow

        # 3.5 unsupported phrasings (parts that do not exist own these)
        if _has_word(low, UNSUPPORTED):
            return {"status": "abstain", "reason": "unsupported"}

        # 3. route to a tool. A correction the owner already made about this
        #    exact question outranks the reading: they have said what they
        #    meant, and making them rephrase their own assistant teaches the
        #    owner nothing and the machine nothing either.
        self._route_correction = (self._corrected_tool(text)
                                  or self._route_correction)
        # a plainly stated fact about the owner's own world is something to
        # keep, not a question to look up. "my bike is blue" names no tool, and
        # the last resort used to hand that sentence to the open web. It is
        # classified once here, and only ever fills a route nothing else took
        # or promotes that same store's own create below.
        _stmt = self._personal_statement(text)
        # A strict memory hit outranks a keyword route for questions only. The
        # readers below refuse unless every content word of the question is in
        # the stored statement, so the hit is a citation rather than a guess;
        # but a tool name spoken in the question ("password for the harbour
        # accounts" routes to crm) used to win by order alone, and the answer
        # sitting in a document was never reached. Two guards keep this from
        # becoming a hijack: an owner's own routing correction still outranks
        # memory, and only question-shaped text qualifies - an imperative
        # ("add milk to my shopping list") always reaches its tool.
        if not self._route_correction and (
                _question_shape(low)
                or any(low.startswith(v) for v in QUERY_VERBS)):
            doc = (self._recalled_answer(text, ["rebar", "memory:documentary"],
                                         "documentary memory")
                   or self._recalled_answer(text, ["rebar", "memory:procedural"],
                                            "procedural memory"))
            if doc is not None:
                return doc
        _corr_tool = (self._route_correction or {}).get("tool")
        _keyword_route_tool = None
        if _corr_tool:
            tool = _corr_tool
            _TURN_TLS.last_routed = _corr_tool
            _TURN_TLS.last_route_ms = 0
            self._prov_mark("route", "correction")
        else:
            _t_route = time.perf_counter()
            _keyword_route_tool = self.route(text)
            _TURN_TLS.last_routed = _keyword_route_tool
            _TURN_TLS.last_route_ms = int((time.perf_counter() - _t_route) * 1000)
            tool = _keyword_route_tool or _stmt
            if _keyword_route_tool is not None:
                self._prov_mark("route", "doorman")
            elif _stmt is not None:
                self._prov_mark("route", "statement")
        _keyword_route_tool = (_keyword_route_tool
                               if isinstance(_keyword_route_tool, str) else None)
        if tool is None:
            # A document this install read is somewhere an answer can come from, and
            # nothing had ever asked it. Tried before the abstain and before the
            # decoder, because this is a read with a citation attached and not a
            # repair of anything.
            doc = (self._recalled_answer(text, ["rebar", "memory:documentary"],
                                         "documentary memory")
                   or self._recalled_answer(text, ["rebar", "memory:procedural"],
                                            "procedural memory"))
            if doc is not None:
                self._prov_mark("route", "memory")
                return doc
            learned = self._semantic_fallback(text)
            if learned is None:
                # nothing routed the turn: before refusing, a first-person
                # question about the owner's own history gets one grounded
                # read of the archive. It is a refusal-only handoff - a tool
                # that matched never reaches this line.
                da = self._memory_gate(text, outcome="no_tool")
                if da is not None:
                    return da
                da = self._chain_gate(text)
                if da is not None:
                    return da
                if self._docs_failure_pending():
                    answer = getattr(self, "_docs_failure_answer", None)
                    failed = answer("query") if callable(answer) else None
                    if failed is not None:
                        return failed
                r = {"status": "abstain", "reason": "no_tool"}
                if self._docs_note:
                    r["detail"] = "documents say: %s" % self._docs_note
                return r
            tool, self._semantic_action = learned
            self._prov_mark("route", "semantic")
        if isinstance(tool, dict):
            return {"status": "abstain", "reason": "tool_ambiguous",
                    "candidates": tool["ambiguous_tools"]}
        t = self.tools[tool]

        # 3.9 "take X off (of) my Y" is a delete in plain English: rewrite
        #     to the canonical phrasing so the classifier and the resolver
        #     see a delete, not a query
        mto = TAKE_OFF_RE.match(text.strip())
        if mto:
            text = "remove %s from %s" % (mto.group(1), mto.group(2))
            low = text.lower()

        # 3.9b a tool with one declared action is unambiguous when the
        #      request shares its contract (name plus another content
        #      term). Without that evidence the global verb classifier
        #      below keeps its action_not_allowed/no_action refusal, so a
        #      stray keyword hit cannot turn into a call.
        declared = t.get("actions") or []
        # a tool that declares its own verb family is call-shaped: when the
        # request speaks that family and every strong handle of the tool is
        # in it, the call's own action outranks the model-wide CRUD
        # classifier below ("find ..." must not lose to a one-slip query
        # reading of an ordinary word like "at least"). The strong-handle
        # requirement is the relevance evidence: a stray verb alone, with
        # nothing of the tool's own name, never authorizes a call.
        _res = self._route_declared(tool, t, text, low, _stmt)
        if _res == "routed":
            return None
        if _res is not None:
            return _res

        # 4. classify action from CRUD verbs (inflection-tolerant).
        #    a request that STARTS with a query word is a query regardless
        #    of later verbs ("show the records" must not become a create).
        #    among the other groups the EARLIEST verb position in the
        #    sentence wins, ties keep the create>delete>edit priority.
        action = self._classify_action(text, low, tool, t, declared,
                                      _stmt, _keyword_route_tool)
        if action is None:
            return {"status": "abstain", "reason": "no_action",
                    "tool": tool}
        if action not in t["actions"]:
            return {"status": "abstain", "reason": "action_not_allowed",
                    "tool": tool, "action": action}
        if _is_conditional_write(low, action):
            return {"status": "abstain", "reason": "unsupported",
                    "tool": tool, "action": action,
                    "detail": "conditional or hypothetical phrasing cannot trigger a write",
                    "note": "nothing was created or changed"}
        self._route_state = (tool, t, action, text, low, _stmt)
        return None
    def _create_precheck(self, text, tool, t, fields):
        if _is_conditional_write((text or "").lower(), "create"):
            return {"status": "abstain", "reason": "unsupported",
                    "tool": tool, "action": "create",
                    "detail": "conditional or hypothetical phrasing cannot trigger a write",
                    "note": "nothing was created or changed"}
        if t.get("secret_scan") and (SECRET_RE.search(text)
                                     or SECRET_SHAPE_RE.search(text)):
            # songe rule: keys and passwords are never learned. this
            # check runs FIRST so a secret-bearing request is always
            # refused AS a secret, whatever else it parses as
            return {"status": "abstain", "reason": "secret_refused",
                    "tool": tool,
                    "note": "secrets are never stored; nothing was saved"}
        # learn model, who slot: an unknown "with X" entity is not
        # silently dropped - a taught phrase fills the who, an
        # unknown one ASKS before creating a nameless record
        if "who" in t["fields"] and not fields.get("who"):
            wm = LEARN_WITH_RE.search(text)
            if wm:
                known = self._learned_match(wm.group(1))
                if known:
                    fields["who"] = known
                else:
                    ask = self._learn_ask(tool, wm.group(1), text)
                    if ask is not None:
                        return ask
        # value-hint hardening: a typed field that extracted nothing
        # while its value is visibly present (digits for money, a
        # capitalized name for person) means a typo broke the parser
        # (doollars, withh). Refuse instead of creating a broken
        # record; the intent decoder fallback can then repair the
        # phrasing and replay it through the same validators.
        for hf, hty in t["fields"].items():
            if fields.get(hf) or hty not in ("money", "person"):
                continue
            if hty == "money":
                if re.search(r"\d", text) \
                        and not RE_MONEY.search(text.lower()):
                    return {"status": "abstain", "reason": "no_value",
                            "tool": tool, "action": "create"}
            else:
                # a person hint only counts behind a (possibly typo'd)
                # "with": 'withh Leo' names someone the parser missed.
                # A stray capitalized word elsewhere ('the Clinic') can
                # be a place and must not block a generic-noun create.
                wm = re.search(r"\bwi[a-z]{0,3}\s+"
                               r"([A-ZÀ-ÖØ-Þ][^\W\d_]{2,}\b)",
                               text)
                if wm and wm.group(1).lower() not in CAP_STOP:
                    return {"status": "abstain", "reason": "no_value",
                            "tool": tool, "action": "create"}
        # The name a label-shaped create states after its colon is assigned
        # later by _create_names, but a required name field is checked here,
        # so "add a task: call mom" was refused as unnamed before the label
        # could be read. Read it first; _create_names then finds it set.
        name_f = ("item" if "item" in t["fields"]
                  else ("title" if "title" in t["fields"] else None))
        if name_f and not fields.get(name_f) and not t.get("unique_topic"):
            label = self._colon_label(text, t, name_f)
            if label:
                fields[name_f] = label
        # The footprint is the spec's declaration of what this call may
        # touch: a value outside it is a smuggled field, not an argument.
        from core_py.effects import (effect_line, footprint_violation,
                                    refusal_safe)
        bad, why = footprint_violation(t, fields)
        if bad:
            return {"status": "abstain", "reason": "footprint_violation",
                    "tool": tool, "action": "create", "fields": bad,
                    "note": why}
        # A destructive call the request never asked for is refused, not
        # executed: reaching a delete tool through a vague sentence is how a
        # read-shaped request destroys a record.
        if not refusal_safe(t, text, "create"):
            return {"status": "abstain", "reason": "destructive_unconfirmed",
                    "tool": tool, "action": "create",
                    "note": "%s is destructive and the request did not ask "
                            "for that; nothing was changed" % tool}
        missing = [rf for rf in REQ_FIELDS.get(tool, ())
                   if not fields.get(rf)]
        if missing:
            # The pre-call gate makes the next move explicit instead of
            # refusing blindly: retrieve a value that exists elsewhere, ask
            # one targeted question, or decline with a named reason.
            from core_py.call_gate import decide
            gate = decide(t, fields, text=text)
            if gate["outcome"] == "retrieve":
                return {"status": "abstain", "reason": "no_value",
                        "tool": tool, "action": "create", "gate": "retrieve",
                        "missing": missing,
                        "suppliers": gate.get("suppliers") or [],
                        "note": "a %s needs %s; %s can supply it - call that "
                                "first" % (tool, " and ".join(missing),
                                           ", ".join(gate.get("suppliers")
                                                     or ["another tool"]))}
            if gate["outcome"] == "decline":
                return {"status": "abstain", "reason": "no_tool_fits",
                        "tool": tool, "action": "create", "gate": "decline",
                        "missing": missing,
                        "note": "%s cannot be served with the current tools"
                                % tool}
            return {"status": "abstain", "reason": "no_value",
                    "tool": tool, "action": "create", "gate": "ask",
                    "missing": missing,
                    "note": "%s %s" % (gate.get("question")
                                      or "a %s needs %s" % (
                                          tool, " and ".join(missing)),
                                      effect_line(t, "create"))}
        return None
    def _person_surname(self, tool, text, noun, fields):
        """The surname after a person's first name, when the sentence has one.

        "Ana Silva" and "Ana Costa" are two people, but the keyword field kept
        only "ana", so the second create looked exactly like the first and a
        duplicate gate would have refused a real contact. A word that is
        grammar ("Ana with a birthday"), a date, or a value already bound to
        another field (the city in "Ana in Montevideo") is not a surname.

        Whether a tool names people this way is its own declaration
        (`surname_after_noun`), so the engine keeps one rule and no tool name.
        """
        if not noun or not (self.tools.get(tool) or {}).get(
                "surname_after_noun"):
            return ""
        m = _noun_rx(noun).search((text or "").lower())
        if not m:
            return ""
        rest = (text or "")[m.end():].strip()
        word = (rest.split() or [""])[0].strip(",.!?;:'\"")
        low = word.lower()
        if not re.fullmatch(r"[A-Za-z][A-Za-z'\-]+", word or ""):
            return ""
        if low in LEARN_STOP or low in DATE_WORDS:
            return ""
        if low in (self.tools.get(tool, {}).get("keywords") or []):
            return ""
        taken = {str(v).strip().lower() for v in fields.values()
                 if isinstance(v, str)}
        if low in taken:
            return ""
        return low
    def _colon_label(self, text, t, name_f):
        """The name a label-shaped create states after its colon.

        "add a goal: ship v2 due friday" names the goal "ship v2": the
        declared phrasing of several tools is literally "<verb> a <noun>:
        {title}", yet only registered nouns were read as names, so a goal
        with no registered noun was stored as "goal" and every later
        request about it was ambiguous. The tail is cut at the first cue
        for a field this tool actually declares, so "assign to Ana" stays an
        assignee instead of becoming part of the title.
        """
        m = re.match(r"^\s*(?P<head>[^:]+?)\s*:\s*(?P<tail>\S.*)$", text)
        if not m:
            return None
        head = m.group("head").strip().lower()
        last = head.split()[-1] if head.split() else ""
        nouns = t.get("nouns") or {}
        names = {str(n).lower() for n in
                 (nouns.get("specific") or []) + (nouns.get("generic") or [])}
        tool_name = str(t.get("name") or "").lower()
        names.update({tool_name, tool_name.rstrip("s")})
        if last not in names:
            return None
        tail = m.group("tail").strip()
        cues = []
        for field in t["fields"]:
            if field != name_f:
                cues.extend(self._LABEL_CUES.get(field, ()))
        if cues:
            cut = re.search(r"\s+(?:%s)\b" % "|".join(
                re.escape(c) for c in sorted(cues, key=len, reverse=True)),
                tail, re.IGNORECASE)
            if cut:
                tail = tail[:cut.start()]
        tail = tail.strip(" \t,;.!?-")
        # a tail that is only a figure or a state word is not a name
        if not tail or re.fullmatch(r"[\d\s.,]+", tail):
            return None
        return tail
    _FOLLOW_FIELD_RE = re.compile(
        r"^\s*(?P<field>[A-Za-z_]+)\s+(?:to\s+|is\s+)?(?P<value>.+?)"
        r"\s*[.!?]?\s*$")
    _LABEL_CUES = {
        "who": ("with",), "assignee": ("assign to", "assigned to"),
        "owner": ("owner",), "due": ("due",), "date": ("on", "for"),
        "time": ("at",), "location": ("in",), "amount": ("amount", "for"),
        "renewal": ("renewing", "renews"), "applied": ("applied",),
        "recipient": ("to",), "contact": ("with",), "value": ("worth",),
        "city": ("to", "in"), "carrier": ("via",),
    }
