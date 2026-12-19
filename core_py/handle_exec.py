"""Handle execution: routing, extraction, create and query dispatch
(ToolCtl mixin)."""
import json
import os
import re
import time

from core_py.shared import (CAP_STOP, CREATE_VERBS, DELETE_VERBS,
                     EDIT_VERBS, HOSTILE_RE, LEARN_CREATE_RE, LEARN_STOP,
                     LEARN_WITH_RE, NONAME_GEN, PUT_OFF_RE, QUERY_VERBS,
                     REQ_FIELDS, RE_MONEY, SECRET_RE, DATE_WORDS,
                     _question_shape,
                     TAKE_OFF_RE, UNSUPPORTED, _date_words, _has_word,
                     _noun_rx, _owned_lesson, _verb_hit, _verb_positions,
                     _vocabulary, _without_date, aggregate_plan, COMPARE_Q,
                     could_be_a_slip, group_rows, misspells_the_store,
                     names_the_store, possessive_tail, qualifier_word,
                     row_noun, slip_readings, subject_word, topic_text)
from core_py.handle_core import _TURN_TLS
from core_py.spec_evidence import call_grounded
from core_py.extraction_values import list_chunks
from core_py import memory_gate

class HandleExecMixin:
    def _prov_mark(self, key, value):
        stack = getattr(self, "_prov_stack", None)
        if stack:
            stack[-1][key] = value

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
            got = semantic_route.route(text, tools=self.tools)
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
            got = semantic_route.route(text, tools=self.tools)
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

    # A bare "<field> <value>" after a record turn ("owner Ana", "due
    # friday") is a follow-up edit of the record just written, not a new
    # request: it names no tool and no verb, so ordinary routing can only
    # refuse it. Only declared, editable fields of that record's own tool
    # match, and the value must parse as the field's type.
    _FOLLOW_FIELD_RE = re.compile(
        r"^\s*(?P<field>[A-Za-z_]+)\s+(?:to\s+|is\s+)?(?P<value>.+?)"
        r"\s*[.!?]?\s*$")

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
                or os.path.exists(self._docs_manifest_path())):
            return None
        try:
            got = self._docs_answer(text)
        except Exception:
            return None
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
                    return None
        if len(declared) == 1 and call_grounded(text, t):
            self._prov_mark("action", "declared")
            self._route_state = (tool, t, declared[0], text, low, _stmt)
            return None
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
                return None
            self._semantic_action = None

        # 4. classify action from CRUD verbs (inflection-tolerant).
        #    a request that STARTS with a query word is a query regardless
        #    of later verbs ("show the records" must not become a create).
        #    among the other groups the EARLIEST verb position in the
        #    sentence wins, ties keep the create>delete>edit priority.
        if any(low.startswith(v) for v in QUERY_VERBS):
            action = "query"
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
        if action is None:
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
        if action is None:
            return {"status": "abstain", "reason": "no_action",
                    "tool": tool}
        if action not in t["actions"]:
            return {"status": "abstain", "reason": "action_not_allowed",
                    "tool": tool, "action": action}
        self._route_state = (tool, t, action, text, low, _stmt)
        return None
    def _create_precheck(self, text, tool, t, fields):
        if t.get("secret_scan") and SECRET_RE.search(text):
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
        for rf in REQ_FIELDS.get(tool, ()):
            if not fields.get(rf):
                return {"status": "abstain", "reason": "no_value",
                        "tool": tool, "action": "create",
                        "note": "a %s needs %s - state it explicitly"
                                % (tool, " and ".join(
                                    REQ_FIELDS[tool]))}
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

    # The words a sentence uses to introduce a field after a label, per
    # declared field. Used to know where a colon label stops.
    _LABEL_CUES = {
        "who": ("with",), "assignee": ("assign to", "assigned to"),
        "owner": ("owner",), "due": ("due",), "date": ("on", "for"),
        "time": ("at",), "location": ("in",), "amount": ("amount", "for"),
        "renewal": ("renewing", "renews"), "applied": ("applied",),
        "recipient": ("to",), "contact": ("with",), "value": ("worth",),
        "city": ("to", "in"), "carrier": ("via",),
    }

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

    def _create_names(self, text, tool, t, fields, ident_text):
        name_f = "item" if "item" in t["fields"] else \
            ("title" if "title" in t["fields"] else None)
        nouns = fields.get("_nouns") or {}
        # a label after a colon is the name the sentence states, before any
        # noun scan: the declared phrasing of the tool says so
        if name_f and not fields.get(name_f) and not t.get("unique_topic"):
            label = self._colon_label(text, t, name_f)
            if label:
                fields[name_f] = label
        # what can name this record besides the novel gate: a
        # meaningful generic ("schedule a meeting"), or a who
        # ("meeting with Nina"). The novel scan runs only when
        # neither exists - it is the last resort, never a competitor.
        gen_ok = [g for g in (nouns.get("generic") or [])
                  if g not in NONAME_GEN]
        who_ok = fields.get("who")
        # a taught fact's topic comes from the teach grammar itself -
        # the phrase between the possessive and 'is' - so a brand-new
        # topic ("my favorite pizza is pepperoni") teaches as cleanly
        # as a registered noun, and a politeness prefix cannot bend
        # the topic into a value word. The noun scan below still
        # governs when a registered noun is present.
        if t.get("unique_topic") and name_f is not None \
                and not fields.get(name_f) and fields.get("value"):
            gm = re.search(r"\b(?:my|our|the)\s+"
                           r"([^\W\d_][^\W_]*(?:\s+[^\W_]+){0,3})"
                           r"\s+is\b", text.lower())
            if gm:
                cand = self._learn_clean(gm.group(1))
                if cand and not (set(cand.split()) & LEARN_STOP):
                    fields[name_f] = cand
        if name_f and not fields.get(name_f) \
                and (len(nouns.get("specific") or []) == 1
                     or t.get("surname_after_noun")):
            # The noun the sentence actually used, not the first one the
            # registry happens to list: with several people's names declared,
            # "Ana Silva" must read "ana", never "pablo".
            low_text = (text or "").lower()
            matched_noun = next(
                (n for n in nouns["specific"] if _noun_rx(n).search(low_text)),
                None)
            if matched_noun is None and len(nouns["specific"]) == 1:
                matched_noun = nouns["specific"][0]
            surname = (self._person_surname(tool, text, matched_noun, fields)
                       if matched_noun else "")
            if surname:
                fields[name_f] = "%s %s" % (matched_noun, surname)
        if name_f and not fields.get(name_f) and nouns.get("specific"):
            # A label confirmed in an earlier turn names this record even
            # when a wider noun also matched ("olive oil" is the thing,
            # "oil" its tail).
            known = self._learned_in(text)
            if known:
                fields[name_f] = known
            elif len(nouns["specific"]) == 1:
                # A matched noun with a modifier in front is a LABEL, not
                # the noun: writing "oil" for "olive oil" loses what was
                # asked for. It is written as asked - a modifier is never
                # by itself a reason to interrupt - and the one question
                # worth asking is a real ambiguity: the bare noun is
                # already on the list, so this could be it under a longer
                # name, or a second thing.
                label = self._label_phrase(text, nouns["specific"][0])
                if len(label.split()) > 1 \
                        and not HOSTILE_RE.search(text):
                    fields[name_f] = label
                    bare = nouns["specific"][0]
                    mods = label.split()[:-1]
                    # A modifier that only says how much or what state is
                    # describing the product already on the list, not
                    # naming a new one: "large eggs" is eggs, "whole milk"
                    # is milk. Written, never asked about.
                    seen_mods = self._label_seen_modifiers(tool)
                    kinds = [self._modifier_kind(tool, w) for w in mods]
                    describes = bool(mods) and all(
                        k == "describing" for k in kinds)
                    # a material the list ALREADY uses names a kind that
                    # gets its own line, so that is a question worth
                    # asking. Evidence from the data only: the shipped
                    # CONSTITUENTS set must not make an empty list ask
                    # about a material nobody has yet.
                    # ... and once the person has answered what that kind
                    # means here, the question is settled for every label
                    # built on it, so the material stops asking (see
                    # _label_settle)
                    material = next(
                        (w for w in mods
                         if w in seen_mods and not self._kind_verdict(w)),
                        None)
                    near = self._near_label(tool, name_f, label)
                    verdict = self._label_verdict(label)
                    # ask only while the answer is unknown: your own
                    # earlier answer settles this label for good, and a
                    # qualifier never asked in the first place. A material
                    # asks on its own only for a label the list does not
                    # already hold - repeating an entry is not a question.
                    if near or (verdict is None and not describes and (
                            self._on_list(tool, name_f, bare)
                            or (material and not self._on_list(
                                tool, name_f, label)))):
                        if near:
                            note = ("you already have '%s' - is '%s' that "
                                    "same thing, or a second one? say "
                                    "confirm to add it as its own entry"
                                    % (near, label))
                        elif material:
                            note = ("'%s' already names a kind on your "
                                    "list - is '%s' its own line? say "
                                    "confirm to add it as its own entry"
                                    % (material, label))
                        else:
                            note = ("you already have '%s' - is '%s' the "
                                    "same thing, or a second one? say "
                                    "confirm to add it as its own entry"
                                    % (bare, label))
                        self.pending = {"action": "create", "tool": tool,
                                        "changes": dict(fields),
                                        "novel": label,
                                        "label_ask": label}
                        return {"status": "pending_confirm", "tool": tool,
                                "action": "create", "changes": dict(fields),
                                "note": note}
                    if verdict == "same":
                        # settled as the thing already on the list, so a
                        # repeat of the longer words folds into it instead
                        # of becoming a second line
                        fields[name_f] = bare
                elif label and not fields.get(name_f):
                    # A plain single-word label is still the name: "2 kg of
                    # rice" names rice, and leaving it unset let the
                    # complement reader take the measure word "kg" as the
                    # item. do_create's noun fallback wrote the same word
                    # before, so this only stops a worse label from winning.
                    fields[name_f] = label
            elif len(nouns["specific"]) == 2:
                # Two registered specific nouns appearing consecutively in
                # text form a single compound label (e.g. "bus ride").
                low_text = text.lower()
                specs = nouns["specific"]
                for i, w1 in enumerate(specs):
                    for j, w2 in enumerate(specs):
                        if i != j and _noun_rx("%s %s" % (w1, w2)).search(low_text):
                            fields[name_f] = "%s %s" % (w1, w2)
                            break
                    if fields.get(name_f):
                        break
        if name_f and not fields.get(name_f) and not nouns.get("specific"):
            # "add an invoice for Beta 300": the customer after "for" names
            # the record even when it is not one of the registry's known
            # nouns. Falling through to the generic noun wrote "invoice" as
            # the title, and no later query could name the row by the name
            # the sentence gave it.
            m = re.search(
                r"\bfor\s+([A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*)?)"
                r"(?=\s+\d|\s+\$|\s+(?:due|by|amount)\b|,|\.|$)",
                text)
            _cur = {"usd", "eur", "gbp", "ars", "uyu", "brl", "jpy",
                    "cad", "aud", "chf", "mxn", "inr"}
            if m and m.group(1).lower() not in DATE_WORDS \
                    and m.group(1).lower() not in _cur \
                    and m.group(1).lower() not in LEARN_STOP:
                fields[name_f] = m.group(1).strip()
        if name_f and not fields.get(name_f) \
                and not nouns.get("specific") \
                and not gen_ok and not who_ok:
            # learn model: a taught phrase fills the name directly
            known = self._learned_in(text)
            if known:
                fields[name_f] = known
            else:
                novel = None
                if not t.get("unique_topic") or fields.get("value"):
                    if not HOSTILE_RE.search(text) \
                            and not self._named_subject(text, t):
                        novel = self._novel_noun(text, tool, t)
                        if not novel and not t.get("unique_topic"):
                            # multi-word items ("olive oil") are
                            # labels, not relationships - no question,
                            # the same novel confirm a single word gets
                            cm = LEARN_CREATE_RE.match(text.lower())
                            if cm:
                                cand = self._learn_clean(cm.group(1))
                                words = set(cand.split()) if cand else set()
                                kw = set()
                                for k in t.get("keywords", []):
                                    kw.update(k.replace("_", " ").split())
                                kw.update(t.get("nouns", {})
                                          .get("generic", []))
                                if cand and 2 <= len(cand.split()) <= 5 \
                                        and not (words & LEARN_STOP) \
                                        and not (words & kw):
                                    novel = cand
                if novel:
                    # a genuinely new noun: propose the create behind the
                    # confirm gate (novel-title check). Near-misses (edit
                    # distance <= 2 to a registry noun) stay refusals -
                    # they are typos, and the intent decoder gets to
                    # repair them instead of writing a misspelled record.
                    fields[name_f] = novel
                    self.pending = {"action": "create", "tool": tool,
                                    "changes": dict(fields),
                                    "novel": novel}
                    return {"status": "pending_confirm", "tool": tool,
                            "action": "create", "changes": dict(fields),
                            "note": "'%s' is not on your list yet - "
                                    "confirm to add it" % novel}
                if getattr(self, "_novel_snap", None):
                    # the novel scan found a slip of exactly one known
                    # noun: fill the canonical name directly (the guess
                    # gate in the fallback only ever asks about this same
                    # name, so asking adds a turn and no information)
                    fields[name_f] = self._novel_snap
                else:
                    named = self._named_subject(text, t)
                    person_named = bool(named)
                    if not named:
                        # a subject the sentence names after "for"/"on" is
                        # still a subject even when another tool owns the
                        # word: the route was decided by this sentence, not
                        # by the noun alone.
                        named = self._complement_label(text, tool, t, fields)
                        if named:
                            fields[name_f] = named
                    if named and not fields.get(name_f):
                        fields[name_f] = named
                    if not fields.get(name_f) and t.get("verbs"):
                        # A call that names any of its arguments is still
                        # addressable: "add this album to my Flow playlist"
                        # names the list even though the album is deictic.
                        # The longest named argument becomes the handle.
                        named_args = [
                            str(v).strip() for k, v in fields.items()
                            if not k.startswith("_") and isinstance(v, str)
                            and str(v).strip()
                            and str(v).strip().lower()
                            not in self.DETERMINERS]
                        if named_args:
                            fields[name_f] = max(named_args, key=len)
                    if not fields.get(name_f):
                        # nothing can name this record - refuse rather than
                        # write one no query could ever address. A near-miss
                        # name is normally the decoder's to repair; when it has
                        # nothing to offer, _intent_fallback asks instead (one
                        # question, never a guess written as a record)
                        return {"status": "abstain",
                                "reason": "no_subject",
                                "tool": tool,
                                "note": "create would produce an unnamed "
                                        "record"}
                    if person_named and not _owned_lesson(text):
                        # carried to the result, not stored: the record is
                        # about that person, so an answer must not call them
                        # the owner's "your ana". Only the sentence just
                        # taught is affected, so the flag does not belong in
                        # the record's fields.
                        fields["_named_subject"] = named
        if name_f and not fields.get(name_f):
            # a generic noun ("invoice", "meeting") named the kind but not
            # the record: the sentence's own "for X" / "on X" is the subject
            # when it has one, so two invoices do not both become "invoice".
            label = self._complement_label(text, tool, t, fields)
            if label:
                fields[name_f] = label
        self._create_name_state = (name_f, nouns)
        return None
    def _create_values(self, text, tool, t, fields, since):
        name_f, nouns = self._create_name_state
        if "source" in t["fields"]:
            # multi-user provenance: who taught this record
            fields["source"] = "user:" + self.user
        if since:
            # the date is the window and not the value, and the record must
            # carry it before the confirm gate answers: a confirmation is a
            # second turn, and the words that said 2019 are gone by then
            fields["_stated_since"] = since
            if isinstance(fields.get("value"), str):
                fields["value"] = _without_date(fields["value"])
        if t.get("unique_topic") and not fields.get("value"):
            return {"status": "abstain", "reason": "no_value", "tool": tool,
                    "note": "a fact needs a value - state it as "
                            "'remember <topic> is <value>'"}
        if t.get("unique_topic") and nouns.get("specific"):
            # the topic is the first specific noun mentioned in the
            # text - deterministic across teach and re-teach phrasings.
            # Two CONSECUTIVE specific nouns form a compound topic
            # ("my office wifi is net5" -> "office wifi"), so a bare
            # noun fact ("my office is on floor 3" -> "office") can
            # never collide with, or supersede, a compound one.
            low = text.lower()
            pos = []
            for w in nouns["specific"]:
                m = _noun_rx(w).search(low)
                if m:
                    pos.append((m.start(), w))
            pos.sort()
            topic = None
            for _p, w1 in pos:
                for _q, w2 in pos:
                    if w1 != w2 and _noun_rx("%s %s" % (w1, w2)).search(low):
                        topic = "%s %s" % (w1, w2)
                        break
                if topic:
                    break
            if topic is None and pos:
                topic = pos[0][1]
            if topic is None:
                # the sentence may name its topic in ordinary words the
                # noun list does not hold ("rate the book"): the same
                # complement reading a create uses names it, so a
                # well-formed turn is not refused as unnamed.
                topic = self._complement_label(text, tool, t, fields) or None
            if topic is None:
                # a create that cannot name its record is usually a name
                # that IS there, mistyped - "olive coil" is not a product,
                # it is "olive oil" one letter out. A word-level guess that
                # is the only one beats a dead end, and a guess never
                # teaches anything: it is a question, not a lesson.
                return {"status": "abstain", "reason": "no_subject",
                        "tool": tool,
                        "note": "create would produce an unnamed record"}
            fields["title"] = topic
            # re-teaching a topic is a supervised update, not a second
            # record: the confirm gate doubles as the lesson review
            # (policy filter: a hidden record never supersedes)
            recs = self._read(tool)
            old = next((r for r in recs
                        if r.get("title") == topic), None)
            if old is not None:
                changes = {"value": fields["value"]}
                if since:
                    # the correcting sentence dated the new value, so the
                    # replacement carries its own edge and the value it
                    # replaces stops where the new one starts instead of
                    # running on to this turn
                    changes["_stated_since"] = since
                self.pending = {"action": "edit", "tool": tool,
                                "record": old, "changes": changes}
                return {"status": "pending_confirm", "tool": tool,
                        "action": "edit",
                        "note": "already on record: %s = %s "
                                "(source: %s); confirm to update to %s%s"
                                % (topic, old.get("value", ""),
                                   old.get("source", ""), fields["value"],
                                   (" since " + _date_words(since))
                                   if since else "")}
        return None
    def _handle_create(self, text, low, tool, t, fields, ident_text, since):
        r = self._create_multi(text, tool, t, fields, since)
        if r is not None:
            return r
        self._join_persons(t, fields)
        r = self._create_precheck(text, tool, t, fields)
        if r is not None:
            return r
        r = self._create_names(text, tool, t, fields, ident_text)
        if r is not None:
            return r
        r = self._create_values(text, tool, t, fields, since)
        if r is not None:
            return r
        r = self._unclaimed_payload(text, tool, t, fields)
        if r is not None:
            return r
        cur_f = next((f for f, ft in t["fields"].items()
                      if ft.split("@", 1)[0] == "value"
                      and ft.split("@", 1)[-1] == "currency"), None)
        if cur_f and not fields.get(cur_f):
            # "15 USD", "10 EUR", "$15": the sentence said the currency, so
            # the record carries it. Spoken "dollars" is left to the amount
            # grammar (see _explicit_currency).
            code = self._explicit_currency(text)
            if code:
                fields[cur_f] = code
        # One request can name several things: "add oats and tea to my
        # shopping list" is two items, not one item called "tea oats". The
        # noun list is in registry order, so the spoken order is recovered
        # from the text and each item is written on its own. A phrase with
        # no list separator ("peanut butter") stays one name.
        name_f, nouns = self._create_name_state
        specific = (nouns or {}).get("specific") or []
        if name_f and not t.get("verbs") and not fields.get(name_f) \
                and len(specific) >= 2:
            low = text.lower()
            spans = []
            for noun in specific:
                m = _noun_rx(noun).search(low)
                if m:
                    spans.append((m.start(), m.end(), noun))
            spans.sort()
            ordered = [noun for _s, _e, noun in spans]
            separated = len(ordered) >= 2 and all(
                re.fullmatch(r"[\s,]*(?:and|&|plus|,)?[\s,]*",
                             low[spans[i][1]:spans[i + 1][0]])
                for i in range(len(spans) - 1))
            if separated:
                made, repeats = [], []
                for noun in ordered:
                    one = dict(fields)
                    one["_nouns"] = {"specific": [noun], "generic": []}
                    rec = self.do_create(tool, one)
                    if getattr(self, "_last_create_duplicate", None) is not None:
                        repeats.append(rec)
                    else:
                        made.append(rec)
                if not made:
                    return {"status": "done", "tool": tool,
                            "action": "create", "record": repeats[0],
                            "duplicate": True,
                            "note": "already saved, so nothing was added "
                                    "twice"}
                out = {"status": "done", "tool": tool, "action": "create",
                       "records": made, "record": made[0]}
                if repeats:
                    out["duplicates"] = repeats
                    out["note"] = ("%s was already there, so it was not "
                                   "added twice" % ", ".join(
                                       str(x.get("item") or x.get("title")
                                           or "it") for x in repeats))
                return out
        if t.get("confirm_create"):
            # a confirmation must never ask about an unnamed record: an
            # empty keyword field here is a missing subject, not a pending
            # write (the decoder fallback owns that repair)
            _kw = [f for f, ft in t["fields"].items() if ft == "keyword"]
            if _kw and not fields.get(_kw[0]):
                return {"status": "abstain", "reason": "no_subject",
                        "tool": tool,
                        "note": "create would produce an unnamed record"}
            self.pending = {"action": "create", "tool": tool, "changes": fields}
            return {"status": "pending_confirm", "tool": tool,
                    "action": "create", "changes": dict(fields)}
        rec = self.do_create(tool, dict(fields))
        if getattr(self, "_last_create_duplicate", None) is not None:
            # The store already holds this exact record: say so instead of
            # pretending a second one was written.
            return {"status": "done", "tool": tool, "action": "create",
                    "record": rec, "duplicate": True,
                    "note": "already saved, so nothing was added twice"}
        out = {"status": "done", "tool": tool, "action": "create",
               "record": rec}
        if fields.get("_named_subject"):
            # the sentence named its subject in front of the verb, so this
            # record is about that person and not about its owner: an
            # answer must not call them the owner's "your ana"
            out["named_subject"] = fields["_named_subject"]
        return out

    def _unclaimed_payload(self, text, tool, t, fields):
        """Refuse a colon payload the routed tool has no field for.

        "add these notes to Pablo: called about the invoice" routes on Pablo,
        but contacts declares no field that can hold the notes. Writing a
        contact and dropping them is a silent half-answer, and the old
        behaviour was worse: the payload's own word chose another tool and
        wrote an unrelated invoice. When none of the payload's content words
        reach any extracted value, say what the tool does hold instead.
        """
        m = re.match(r"^\s*[^:]+:\s*(.+)$", text or "", re.S)
        if not m:
            return None
        payload = m.group(1)
        words = {w for w in re.findall(r"[a-z]{3,}", payload.lower())
                 if w not in LEARN_STOP}
        if not words:
            return None
        name_f = ("item" if "item" in t["fields"]
                  else ("title" if "title" in t["fields"] else None))
        held = " ".join(str(v) for k, v in fields.items()
                        if k != name_f and not k.startswith("_")
                        and isinstance(v, str))
        if words & set(re.findall(r"[a-z]{3,}", held.lower())):
            return None
        # a clock time is not list punctuation: "coffee at 15:00" is one
        # name and one time, while "a: b: c" is a list of entries. Only a
        # colon that is not between digits counts as a separator.
        punctuation = re.search(r"[,;\n]|\s-\s|--|\u2022", payload) \
            or re.search(r"(?<!\d):|:(?!\d)", payload)
        if not punctuation and name_f and fields.get(name_f):
            # A short, unpunctuated payload can honestly be the record's own
            # name ("an issue: printer jam"), which is the name field's job.
            # List punctuation means a body of entries instead, and a title
            # that swallowed it is not a field that holds it.
            return None
        declared = ", ".join(f for f in t["fields"])
        return {"status": "abstain", "reason": "unsupported_field",
                "tool": tool,
                "note": ("%s has no field for that - it holds: %s"
                         % (tool, declared))}

    # -- one create that names several things ------------------------------
    #
    # "add 2 kg of rice and 3 bottles of milk" is two lines, not one line
    # called "milk rice" with the first quantity. The old multi-noun path
    # copied one extracted field set onto every noun it recognised, so a
    # list with its own amounts, units, dates or people collapsed onto the
    # first entry's values. Here each piece is extracted on its own and
    # written on its own; what the pieces share is inherited only when the
    # sentence stated it exactly once.
    _MULTI_CAP = 32
    _MULTI_CREATE_CAP = 8

    def _piece_fields(self, piece, tool, t, whole, text):
        """One list piece's fields, with the turn's context inherited.

        A piece is written on its own ("3 bottles of milk") but still
        shares the turn's context ("with Ana", "tomorrow"). A field is
        inherited only when the whole sentence stated exactly one value for
        it, so a second quantity or a second date never leaks into the
        wrong record.
        """
        got = self.extract(piece, tool)
        ctx = {}
        dates = self.ex_dates_all(text)
        times = self.ex_times_all(text)
        persons = self.ex_person_all(text)
        if len(dates) == 1:
            ctx["date"] = dates[0]
        if len(times) == 1:
            ctx["time"] = times[0]
        if len(persons) == 1:
            ctx["who"] = persons[0]
        for f in ("location", "city", "contact", "assignee", "owner"):
            v = whole.get(f)
            if v and str(v).lower() in (text or "").lower():
                ctx.setdefault(f, v)
        for f in t["fields"]:
            if got.get(f) is None and f in ctx:
                got[f] = ctx[f]
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        if person_f and not got.get(person_f):
            # A piece that is only "Pablo Wednesday 3pm" has no "with" anchor
            # of its own, but the name is the turn's: the person is shared
            # context like the date. Only a name the sentence really stated
            # is copied, and only into a piece that repeats it.
            for name in persons:
                if re.search(r"\b%s\b" % re.escape(name), piece, re.I):
                    got[person_f] = name
                    break
        nouns = got.get("_nouns") or {}
        whole_nouns = whole.get("_nouns") or {}
        if not nouns.get("specific") and not nouns.get("generic") \
                and whole_nouns.get("generic"):
            # A piece that names no kind ("Wednesday at 3pm") is still a
            # meeting when the sentence said so once: the kind is context,
            # like the person, not a second entry.
            got["_nouns"] = {"specific": [],
                             "generic": list(whole_nouns["generic"])}
        return got

    def _piece_is_entry(self, tool, t, f):
        """Whether a piece says something a record could hold on its own.

        A piece that names no noun and fills no field ("jelly" beside
        "peanut butter") is the tail of the previous entry, not a second one.
        """
        nouns = f.get("_nouns") or {}
        if nouns.get("specific") or nouns.get("generic"):
            return True
        # A name field or a person makes a piece its own record. A bare
        # number, place or date argument does not: "base of 10 and height of
        # 5" and "40 and 50" are one call's argument list, and splitting them
        # wrote several records where the caller asked for one.
        typed = {k for k, ty in t["fields"].items() if ty == "person"}
        typed |= {"title", "item"}
        return any(f.get(k) not in (None, "", [], {}) for k in typed)

    def _pieces_differ(self, reads, t):
        """Whether the pieces are more than one thing said in one breath.

        Two people for one meeting ("with Nina and Leo") differ only in the
        person field, and that is one joint record. Two contacts, two items or
        two dated meetings differ in the field that identifies them, and those
        are separate records.
        """
        person = {f for f, ty in t["fields"].items() if ty == "person"}
        for f in t["fields"]:
            if f in person:
                continue
            seen = []
            for r in reads:
                v = r.get(f)
                if v in (None, "", [], {}):
                    continue
                key = json.dumps(v, sort_keys=True, default=str)
                if key not in seen:
                    seen.append(key)
            if len(seen) > 1:
                return True
        specs = {tuple(sorted((r.get("_nouns") or {}).get("specific") or []))
                 for r in reads}
        return len(specs) > 1

    def _pieces_repeat(self, reads, pieces, t):
        """Whether one field is stated twice, by its own anchor, with
        different values.

        For a call-shaped tool that is the only evidence of more than one
        call: "convert 5 and 10 dollars" repeats the amount, while
        "a=1, b=2, c=3" fills three different fields and is one call. A
        value only counts when the piece carries that field's anchor word
        (or the tool's noun): the positional fill hands every bare number to
        the first missing field, so "of 12 and 18" would otherwise look like
        two different values of num1 instead of 12 and 18.
        """
        for f in t["fields"]:
            seen = []
            for r, piece in zip(reads, pieces):
                v = r.get(f)
                if v in (None, "", [], {}):
                    continue
                ty = t["fields"].get(f) or ""
                anchor = ty.split("@", 1)[1].replace("_", " ") if "@" in ty \
                    else ""
                if anchor and not re.search(r"\b%s\b" % re.escape(anchor),
                                            piece or "", re.I):
                    continue
                key = json.dumps(v, sort_keys=True, default=str)
                if key not in seen:
                    seen.append(key)
            if len(seen) > 1:
                return True
        return False

    def _range_shaped(self, text, t):
        dates = [f for f, ty in t["fields"].items() if ty == "date"]
        return len(dates) > 1 and bool(
            re.search(r"\b(?:from|between)\b", text, re.I))

    def _run_many(self, pieces, reads, tool, t, since):
        parts, made, dups = [], [], []
        seen = set()
        self._multi_depth = getattr(self, "_multi_depth", 0) + 1
        try:
            for piece, f in zip(pieces, reads):
                part = self._handle_create(piece, piece.lower(), tool, t,
                                           dict(f), piece, since) or {}
                parts.append(part)
                dups.extend(part.get("duplicates") or
                            ([part["record"]] if part.get("duplicate") else []))
                for rec in (part.get("records")
                            or ([part["record"]] if part.get("record") else [])):
                    # A set-like tool folds a repeated entry instead of
                    # writing it, and the fold is a duplicate however it was
                    # reached: counting it as added made the turn claim one
                    # more write than the archive holds.
                    if rec.get("id") in seen:
                        dups.append(rec)
                        continue
                    seen.add(rec.get("id"))
                    made.append(rec)
        finally:
            self._multi_depth -= 1
        return self._aggregate_many(tool, parts, made, dups)

    def _aggregate_many(self, tool, parts, made, dups):
        """One answer for several writes, honest about what did not land.

        Repeating the failed clause's status while listing the records that
        did land invites a retry that writes them twice, so a mixed outcome
        is "partial" and every clause keeps its own result in `parts`.
        """
        failed = [p for p in parts if (p or {}).get("status") != "done"]
        out = {"tool": tool, "action": "create"}
        if made:
            out["records"] = made
            out["record"] = made[0]
        if dups:
            out["duplicates"] = dups
        notes = []
        if made:
            notes.append("%d added" % len(made))
        if dups:
            notes.append("%d already there" % len(dups))
        if failed:
            notes.append("%d failed" % len(failed))
        out["note"] = ", ".join(notes) if notes else "nothing to add"
        if not failed:
            out["status"] = "done"
            return out
        out["parts"] = parts
        pend = [p for p in failed
                if (p or {}).get("status") == "pending_confirm"]
        if pend:
            out["status"] = "pending_confirm"
            out["note"] = pend[0].get("note") or out["note"]
        elif made:
            out["status"] = "partial"
        else:
            out["status"] = failed[0].get("status") or "abstain"
            for k in ("reason", "note"):
                if failed[0].get(k):
                    out[k] = failed[0][k]
        return out

    def _repeated_slots(self, text, tool, t, fields, since):
        """One create that repeats a date or a time is one per repetition.

        "a meeting Monday and Wednesday at 10" is two meetings; "with Ana on
        Monday at 10 and with Pablo on Wednesday at 3" is two, each pairing
        its own person, date and time. Values are zipped in the order stated
        and the shorter side is broadcast, so one shared time still lands on
        every date. A tool with two date fields is a range, not a list.
        """
        date_f = next((f for f, ty in t["fields"].items() if ty == "date"),
                      None)
        time_f = next((f for f, ty in t["fields"].items() if ty == "time"),
                      None)
        if not date_f and not time_f:
            return None
        if len([1 for ty in t["fields"].values() if ty == "date"]) > 1:
            return None
        if re.search(r"\b(?:from|between|until)\b", text, re.I):
            return None
        dates = self.ex_dates_all(text) if date_f else []
        times = self.ex_times_all(text) if time_f else []
        n = max(len(dates), len(times))
        if not 2 <= n <= self._MULTI_CREATE_CAP:
            return None
        persons = self.ex_person_all(text)
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        rows = []
        for i in range(n):
            f = dict(fields)
            if date_f and dates:
                f[date_f] = dates[min(i, len(dates) - 1)]
            if time_f and times:
                f[time_f] = times[min(i, len(times) - 1)]
            if person_f and len(persons) == n:
                f[person_f] = persons[i]
                f.pop("_persons", None)
            if any(not f.get(k) for k in REQ_FIELDS.get(tool, ())):
                return None
            rows.append(f)
        if len({json.dumps(r, sort_keys=True, default=str)
                for r in rows}) < 2:
            return None
        return self._run_many([text] * n, rows, tool, t, since)

    def _join_persons(self, t, fields):
        """Every person a record names is part of it, not just the first.

        "a meeting with Nina and Leo" is one meeting with both; keeping only
        the first silently dropped Leo from the record and from every later
        answer about it.
        """
        extra = fields.get("_persons") or []
        if not extra:
            return
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        if not person_f:
            return
        first = fields.get(person_f)
        names = ([str(first)] if first else []) + [str(p) for p in extra]
        fields[person_f] = " and ".join(names)
        fields.pop("_persons", None)

    def _create_multi(self, text, tool, t, fields, since):
        """Handle a create that names a list, or return None for the old path."""
        if t.get("verbs"):
            # a call-shaped tool is one function invocation: its commas
            # separate ARGUMENTS of that call ("a=1, b=2, c=3"), not
            # entries of a store. Splitting wrote one partial record per
            # argument and the call's own record lost all but the first.
            return None
        if getattr(self, "_multi_depth", 0) or t.get("confirm_create") \
                or t.get("unique_topic"):
            # A topic store holds one value per topic: its "and" is prose in
            # the value ("my motto is live and let live"), not a second entry.
            return None
        # A colon introduces the list itself ("add to my shopping list: milk,
        # eggs"): the head is the request and the tail is its entries, so the
        # head is not required to be an entry of its own.
        body = text
        m = re.match(r"^\s*[^:]+:\s*(.+)$", text, re.S)
        if m and len(list_chunks(m.group(1))) >= 2:
            body = m.group(1)
        pieces = list_chunks(body)
        if 2 <= len(pieces) <= self._MULTI_CAP \
                and not self._range_shaped(text, t):
            reads = [self._piece_fields(p, tool, t, fields, text)
                     for p in pieces]
            if all(self._piece_is_entry(tool, t, f) for f in reads):
                if t.get("verbs") and not self._pieces_repeat(reads, pieces, t):
                    # A call is one argument set, not one record per comma:
                    # "a=1, b=2, c=3" states three arguments of one call, and
                    # splitting it wrote three half-calls. Pieces that fill
                    # different fields are merged by falling through to the
                    # single-record path; only a field stated twice with
                    # different values ("convert 5 and 10 dollars") is more
                    # than one call.
                    return None
                if self._pieces_differ(reads, t):
                    return self._run_many(pieces, reads, tool, t, since)
        return self._repeated_slots(text, tool, t, fields, since)
    def _handle_query_tail(self, text, low, tool, t, action, fields, ident_text, target_text, since):
        fields["_day_part"] = self.day_part(ident_text)
        early, dim = None, None
        # A span ("between Monday and Wednesday") is a filter over days, not
        # a day: the single date the extractor reads from it is its first
        # endpoint, and keeping it would narrow the query to that one day and
        # silently drop the rest of the span. The span is applied to the rows
        # below, after the ordinary subject filter has run, so a record still
        # has to be about the thing asked for.
        _span = self.ex_date_range(ident_text) if action == "query" else None
        if _span:
            fields.pop("date", None)
        if action == "query":
            # a question this tool cannot answer is refused before the filter
            # runs. "how much honey by hive" names a field the tool does not
            # declare, and its words also look like a subject to match, so
            # filtering first reported "no such record", which hid the real
            # problem behind a wrong one. The plan's refusal names the fields
            # that would work, and it is the same verdict the query would have
            # reached had the filter happened to match something.
            # A comparison is different: it is two one-thing totals, and the
            # filter ORs the two nouns, so their rows are already here and
            # only the split is missing downstream.
            early = aggregate_plan(text, self.tools.get(tool) or {})
            if (early is not None and early.get("kind") == "unsupported"
                    and early.get("reason") != "comparison"):
                return {"status": "abstain", "reason": early["reason"],
                        "tool": tool, "detail": early["note"]}
            if early is not None and early.get("kind") in ("group", "min", "max"):
                # A word the plan already uses is the question's own dimension,
                # not a value to filter on. "how much honey by title" groups by
                # the title column and does not go looking for a record called
                # title; "which hive gave the most honey" names the row in the
                # column that identifies it. Read as subjects, each refused the
                # question the tool was declared to answer, which is exactly what
                # the family over an unseen tool exists to catch.
                dim = (early.get("field") if early.get("kind") == "group"
                       else row_noun(text))
                if dim:
                    fields = {k: v for k, v in fields.items()
                              if not (isinstance(v, str)
                                      and v.strip().lower() == dim)}
                    nouns = fields.get("_nouns")
                    if isinstance(nouns, dict):
                        fields["_nouns"] = {
                            kind: [n for n in (vals or [])
                                   if str(n).strip().lower() != dim]
                            for kind, vals in nouns.items()}
        mode, cands, near = self.resolve(tool, fields,
                                          query_mode=(action == "query"))
        if _span:
            lo, hi = _span

            def _row_day(row):
                raw = str(row.get("date") or row.get("valid_from") or "")
                return raw[:10]

            cands = [row for row in cands if lo <= _row_day(row) <= hi]
            mode = "act" if cands else "none"
            fields["_span"] = _span
        self._query_state = (mode, cands, near)
        if mode == "all" and action == "query":
            # A query that extracts nothing names the whole archive, and "how
            # much did i spend on a submarine" is such a query: no value, no
            # noun, no date, so the total of everything was spoken as the total
            # for submarines. Real rows and right arithmetic do not make that
            # the answer to the question asked. When the qualifier does match
            # records it becomes the filter; when it matches none there is no
            # number to give and saying so is the only answer that is not about
            # something else.
            # Past-tense framing is not the subject: "what was my wifi
            # before" is about the wifi, and reading "before" as the topic
            # refused a record the store held.
            _topic = topic_text(text)
            word = (qualifier_word(_topic)
                    or subject_word(_topic, _vocabulary(t)))
            # The possessive phrase's own subject decides what the question is
            # about when the word so far is only the store's own language. "what
            # is my office kitchen" holds a declared "office", and the checks
            # below exempt a declared word as naming the store rather than
            # narrowing it, so the turn was read as a request for the whole store
            # and answered with the office floor. The phrase names the kitchen.
            # A word the question chose for itself is kept: "on my submarine
            # list" narrows to the submarine, and the list is what it would be
            # a list of.
            tail = possessive_tail(_topic)
            if word and tail and tail != word.strip().lower() \
                    and word.strip().lower() in _vocabulary(t):
                word = tail
            elif not word:
                word = tail
            if word and dim and word.strip().lower() == dim:
                # the word is the column this question already uses, so it names
                # no subject the store is missing
                word = None
            if word and (names_the_store(word, tool, t)
                         or misspells_the_store(word, tool, t)):
                # the word names this store, so it is not a subject the store
                # cannot find: "what is on my shopping list" was answered with
                # "nothing here is about shopping". A name with a slip in it is
                # still the name, and the store refused "what is on my shoping
                # list" for a subject that never existed. Reading it here cannot
                # put a record in an answer, because naming the store is what
                # leaves every row of it in place.
                word = None
            if word and early is None and (word in _vocabulary(t)
                    or self._fuzzy_unique(word, _vocabulary(t))):
                # a listing asks this store for its own contents, and a word the
                # store itself declares ("what do i need from the shop") narrows
                # nothing, so the list is the answer. A figure keeps the
                # stricter rule below: a total spoken about a thing the store
                # holds no record of would be the total of something else.
                word = None
            if word:
                narrowed = [r for r in cands
                            if word in str(r.get("item",
                                                 r.get("title", ""))).lower()]
                near = set() if narrowed else slip_readings(word, cands)
                if not narrowed and len(near) == 1:
                    # exactly one word the records hold is within reach of the
                    # one that was typed, so this is a misspelling and the rows
                    # behind that word are the rows the question is about. The
                    # reading is said out loud in the answer, because a figure
                    # computed from rows the person did not spell is a figure
                    # they have to be able to audit.
                    read_as = next(iter(near))
                    narrowed = [r for r in cands
                                if read_as in str(r.get("item",
                                                        r.get("title",
                                                              ""))).lower()]
                    if narrowed:
                        fields["_narrowed_read"] = word
                        word = read_as
                if not narrowed:
                    # A word the store cannot place is either a subject it does
                    # not hold or a misspelling of something it does, and only
                    # the repairer can tell those apart. Refusing both as
                    # "no_record" put the misspellings where nothing would look
                    # at them, and that reason is not one the repairer is
                    # offered: "what is on my shoping list" was refused for a
                    # subject that never existed, while the store held the list
                    # under a name one slip away.
                    # When several words are within reach there is nothing to
                    # choose with, so they are named: a refusal that lists what
                    # it nearly read is a question the person can answer, and a
                    # refusal that says only "nothing here" leaves them to guess
                    # at their own typo.
                    if len(near) > 1:
                        say = ((" The records hold %s and I cannot tell which "
                                "you meant.") % " or ".join(sorted(near)[:3]))
                    else:
                        say = ""
                    reason = ("no_subject"
                              if could_be_a_slip(word, tool, t, cands)
                              else "no_record")
                    # The store holds nothing about the subject. For a
                    # personal-history question the archive may still hold
                    # it; the gate refuses writes and clear store commands
                    # on its own, and abstains when the archive is silent.
                    da = self._memory_gate(text, tool, t, action, reason)
                    if da is not None:
                        return da
                    return {"status": "abstain",
                            "reason": reason,
                            "tool": tool,
                            "advice": ("nothing here is about %s, so there is "
                                       "no such figure to give. Ask for the "
                                       "total on its own and I will give you "
                                       "the %d record(s) held.%s"
                                       % (word, len(cands), say))}
                cands = narrowed
                mode = "act"
                fields["_narrowed_to"] = word
                # tail2 re-reads _query_state, so the narrowing must land there
                # too or the figure is summed over the whole archive
                self._query_state = (mode, cands, near)
        return self._handle_query_tail2(text, low, tool, t, action, fields, ident_text, target_text, since)
    def _handle_query_tail2(self, text, low, tool, t, action, fields,
                            ident_text, target_text, since):
        mode, cands, near = self._query_state
        if mode == "none":
            if fields.get("_span"):
                lo, hi = fields["_span"]
                return {"status": "abstain", "reason": "nonexistent",
                        "tool": tool,
                        "note": "no record in %s is dated between %s and %s"
                                % (tool, lo, hi)}
            if not t.get("unique_topic"):
                fr = self._facts_rescue(fields)
                if fr is not None:
                    return fr
            fb = self._totem_fallback(tool, ident_text)
            if fb is not None:
                return fb
            # A store that holds nothing about the subject the sentence names is
            # not the same as a question with no answer: the documents may speak
            # to it, and the facts store is where an owner's own words are kept,
            # so a subject it never taught is a question about the world. Only a
            # question that names its own subject qualifies - the same possessive
            # reading the query path uses - so "what do i have on record" still
            # refuses instead of becoming a search of the archive, and only when
            # an archive is already loaded, so a refusal never loads one.
            subject = possessive_tail(text)
            if (action == "query" and t.get("unique_topic") and subject
                    and self.docs is not None):
                da = self._docs_answer(text)
                if da is not None and da.get("status") == "done":
                    da["handoff"] = {"from": tool,
                                     "why": "%s holds no record of %s"
                                            % (tool, subject)}
                    da["note"] = ("%s holds nothing about %s, so this comes "
                                  "from the documents" % (tool, subject))
                    return da
                # the archive did not answer either: the refusal below is the
                # honest end of the turn, and the note it would have added is
                # not carried into an answer about a different question
                self._docs_note = None
            # A question about the owner's own history that the store cannot
            # place may still be in the archive; the gate keeps writes and
            # clear store commands with their store, and abstains when the
            # archive has nothing grounded.
            da = self._memory_gate(text, tool, t, action, "nonexistent")
            if da is not None:
                return da
            out = {"status": "abstain", "reason": "nonexistent", "tool": tool}
            _none_plan = aggregate_plan(text, t)
            _money_none = next((f for f, ty in (t.get("fields") or {}).items()
                                if ty == "money"), None)
            if (_none_plan and _none_plan.get("kind") == "average"
                    and _money_none):
                # an average over zero rows has no value to invent: say the
                # count is zero and leave the average absent
                return {"status": "done", "tool": tool, "action": "query",
                        "records": [], "count": 0, "aggregate": "average",
                        "sum": 0.0, "sumField": _money_none, "average": None}
            # a filtered-out query is an honest "not found", and the
            # near-misses say what WOULD match each condition alone
            if action == "query" and near:
                flat, seen = [], set()
                for rs in near:
                    for r in rs:
                        key = str(r.get("id"))
                        if key not in seen:
                            seen.add(key)
                            flat.append(self._candidate_label(r))
                if flat:
                    out["note"] = ("no %s matches every condition; "
                                   "closest: %s" % (tool, "; ".join(flat[:5])))
            return out
        if action == "query":
            if self._is_past(text):
                past = self._past_rows(cands)
                if not past:
                    return {"status": "abstain", "reason": "no_history",
                            "tool": tool,
                            "note": ("%s holds one value for that and nothing "
                                     "has replaced it, so there is no earlier "
                                     "value to tell you about." % tool)}
                out = {"status": "done", "tool": tool, "action": "query",
                       "records": cands, "past": past}
                return out
            out = {"status": "done", "tool": tool, "action": "query",
                   "records": cands, "count": len(cands)}
            # A per-row count and record id are only an answer to a question
            # that asked for every mention or source. A plain listing stays a
            # listing: folding "(x14)" into a title answered a question nobody
            # asked and hid the record's own name.
            if re.search(
                    r"\b(?:all|every|each)\s+(?:the\s+)?(?:mentions?|sources?|"
                    r"citations?|occurrences?)\b", low) \
                    or re.search(r"\b(?:mentions?|sources?|citations?)\s+"
                                 r"(?:of|for|from)\b", low) \
                    or re.search(r"\bhow many times\b", low) \
                    or low.strip() in ("sources", "citations", "mentions"):
                out["show_counts"] = True
            if fields.get("_narrowed_to"):
                # the answer says which word narrowed it, so a figure covering
                # part of the archive is never taken for the whole of it
                out["note"] = ("only records that mention %s" %
                               fields["_narrowed_to"])
                if fields.get("_narrowed_read"):
                    # a word read as another is said out loud: the person has to
                    # see that the figure came from rows they did not spell, or
                    # a typo quietly becomes a different question
                    out["note"] += (" (%s is a misspelling; read as %s)" %
                                    (fields["_narrowed_read"],
                                     fields["_narrowed_to"]))
            money_f = next((f for f, ty in t["fields"].items()
                            if ty == "money"), None)
            if money_f:
                # Six places, not cents: the rows may carry sub-cent
                # precision (a unit price, a rate), and rounding the total
                # to two made "how much did i spend" answer 13 for a stored
                # 12.999 - a number the archive does not hold. Rounding this
                # far only removes binary floating-point noise; the rendered
                # figure is still formatted to the currency's places.
                out["sum"] = round(sum(float(r.get(money_f, 0))
                                      for r in cands), 6)
                # the figure names the field it summed: a total that does not
                # say which column it came from cannot be checked by anyone
                # else, and a check is the only thing that makes it evidence
                out["sumField"] = money_f
            # count and sum both stay on the result because both are true of
            # the rows; the plan names the one the question asked for, so the
            # answer speaks that one instead of the tool's favourite.
            plan = aggregate_plan(text, t)
            if plan is None:
                return out
            if plan["kind"] == "unsupported":
                if plan["reason"] == "comparison" and money_f:
                    # Two totals and the gap between them, each over the
                    # rows that mention its own noun. A side with no rows
                    # is not a reason to withhold the other side: it is
                    # named as missing and the figure that does exist is
                    # still the answer, never one combined total.
                    nouns = fields.get("_nouns") or {}
                    keys = list(dict.fromkeys(
                        str(k).lower()
                        for k in (nouns.get("specific") or [])))
                    if len(keys) < 2:
                        # A compared word the tool never declared
                        # ("parking") is still a side of the question:
                        # read it from its own half of the sentence
                        # instead of dropping the whole comparison.
                        m = COMPARE_Q.search(text or "")
                        if m:
                            for half in (text[:m.start()],
                                         "on " + text[m.end():]):
                                w = qualifier_word(half)
                                if w and w.lower() not in keys:
                                    keys.append(w.lower())
                    sides = []
                    if len(keys) >= 2:
                        for key in keys[:2]:
                            rows = [r for r in cands
                                    if key in json.dumps(
                                        list(r.values())).lower()]
                            currencies = {str(r.get("currency") or
                                              "").strip().upper()
                                          for r in rows if r.get("currency")}
                            side = {
                                "key": key,
                                "sum": round(sum(float(r.get(money_f, 0))
                                                  for r in rows), 6),
                                "count": len(rows),
                                # one currency is stated with the figure;
                                # a mixed side stays a bare number
                                "currency": (next(iter(currencies))
                                             if len(currencies) == 1
                                             else None)}
                            if len(currencies) > 1 or (
                                    currencies and any(
                                        not str(r.get("currency") or "")
                                        .strip() for r in rows)):
                                # a side that mixes currencies - stated ones,
                                # or a stated one beside rows that never said
                                # - has no single total: adding dollars to
                                # euros produced a figure no ledger holds, and
                                # a difference against it was arithmetic on
                                # that figure. Keep the per-currency sums.
                                buckets = {}
                                for r in rows:
                                    cur = (str(r.get("currency") or "")
                                           .strip().upper() or "unstated")
                                    buckets[cur] = round(
                                        buckets.get(cur, 0.0)
                                        + float(r.get(money_f, 0)), 2)
                                side["sum"] = None
                                side["sums"] = dict(sorted(
                                    buckets.items()))
                            sides.append(side)
                    if len(sides) == 2 and any(s["count"] for s in sides):
                        out["aggregate"] = "compare"
                        asked = []
                        mq = COMPARE_Q.search(text or "")
                        if mq:
                            left = qualifier_word(text[:mq.start()])
                            right = qualifier_word("on " + text[mq.end():])
                            if left and right:
                                asked = [left.lower(), right.lower()]
                        both = [s for s in sides
                                if s.get("sum") is not None]
                        out["compare"] = {
                            "a": sides[0], "b": sides[1],
                            "asked": asked,
                            "diff": (round(abs(both[0]["sum"]
                                               - both[1]["sum"]), 6)
                                     if len(both) == 2 else None)}
                        missing = next((s["key"] for s in sides
                                        if not s["count"]), None)
                        if missing:
                            present = next(s["key"] for s in sides
                                           if s["count"])
                            out["compare"]["missing"] = missing
                            out["note"] = (
                                "no records for %s, so the difference is "
                                "%s's total alone" % (missing, present))
                        return out
                return {"status": "abstain", "reason": plan["reason"],
                        "tool": tool, "count": len(cands),
                        "detail": plan["note"]}
            out["aggregate"] = plan["kind"]
            if plan["kind"] == "group":
                out["groupBy"] = plan["field"]
                out["show"] = plan["show"]
                out["groups"] = group_rows(cands, plan["field"], money_f)
                if plan["show"] == "average":
                    for g in out["groups"]:
                        g["average"] = (round((g.get("sum") or 0)
                                              / g["count"], 6)
                                        if g.get("count") else None)
            elif plan["kind"] == "average":
                n = out.get("count") or 0
                out["average"] = (round((out.get("sum") or 0.0) / n, 6)
                                  if n else None)
            elif plan["kind"] in ("min", "max") and money_f:
                rows = [r for r in cands if r.get(money_f) is not None]
                if rows:
                    pick = (min if plan["kind"] == "min" else max)(
                        rows, key=lambda r: float(r.get(money_f) or 0))
                    out["extreme"] = {"kind": plan["kind"],
                                      "field": money_f,
                                      "value": float(pick.get(money_f) or 0),
                                      "record": pick}
            return out
        if mode in ("ambiguous", "all"):
            if not cands:
                # "cancel the meeting" with an EMPTY archive is not
                # ambiguity - there is nothing on record to be ambiguous
                # about; "several entries match" would be a lie
                return {"status": "abstain", "reason": "nonexistent", "tool": tool}
            shown = cands if mode == "ambiguous" else cands[:3]
            names = [self._candidate_label(r) for r in shown]
            if action == "delete" and len(shown) > 1:
                # A request that names several different things asks for all
                # of them, not for a choice between them: "remove milk, eggs
                # and bread" used to answer "which one?" and then delete one,
                # leaving two silently behind. Every candidate must be named
                # by its own noun for this to be a bulk request; two rows of
                # the same thing still need the pick.
                said = ((fields.get("_nouns") or {}).get("specific") or [])
                labels = [str(self._candidate_label(r)).lower() for r in shown]
                named = [n for n in said
                         if any(str(n).lower() in lab for lab in labels)]
                if len(named) >= 2 and len(named) == len(shown):
                    self.pending = {"action": "delete_many", "tool": tool,
                                    "records": shown, "names": names}
                    return {"status": "pending_confirm", "tool": tool,
                            "action": "delete", "records": shown,
                            "echo": "Delete %d records (%s)? say confirm"
                                    % (len(shown), "; ".join(names))}
                # Keep the list the person is choosing from: "the second one"
                # is the natural answer to "Which one do you mean", and with
                # nothing kept it resolved to nothing on the next turn. The
                # pick writes nothing - it only narrows the original request,
                # which still passes its own confirm gate afterwards. Edits
                # are not kept: their changes are parsed after a candidate is
                # chosen, so there would be nothing to replay.
                self.pending = {"action": "pick", "tool": tool,
                                "op": action, "candidates": shown,
                                "names": names,
                                "question": "Which one do you mean: %s?"
                                            % "; ".join(names)}
            return {"status": "abstain", "reason": "ambiguous", "tool": tool,
                    "candidates": names,
                    "question": "Which one do you mean: %s?" % "; ".join(names)}
        return None
    def _handle_final(self, text, low, tool, t, action, fields, ident_text, mode, cands, changes=None):
        rec = cands[0]
        if action == "delete":
            quoted = self._quoted_absent(text, rec)
            if quoted:
                # a sentence that describes two fields cannot be satisfied by a
                # record holding one of them: "forget that my milk is two
                # litres" describes a fact, and the list row that shares the
                # noun has nothing to do with the amount
                return {"status": "abstain", "reason": "nonexistent", "tool": tool,
                        "note": ("that record holds no %s, so it is not what "
                                 "these words describe; nothing on record has "
                                 "both parts." % quoted)}
            self.pending = {"action": "delete", "tool": tool, "record": rec}
            return {"status": "pending_confirm", "tool": tool, "action": "delete",
                    "record": rec,
                    "echo": "Delete '%s'? say confirm" % rec.get("item",
                            rec.get("title", rec["id"]))}
        if action == "edit":
            if not changes:
                # an edit that parsed no change would arm a confirm whose
                # answer is "done" while nothing was written: refuse now and
                # say so instead of asking the person to confirm a no-op
                return {"status": "abstain", "reason": "no_value", "tool": tool,
                        "action": "edit",
                        "note": "nothing in that sentence says what to change"}
            self.pending = {"action": "edit", "tool": tool, "record": rec,
                            "changes": changes}
            return {"status": "pending_confirm", "tool": tool, "action": "edit",
                    "record": rec, "changes": changes,
                    "echo": "Edit '%s' -> %s? say confirm"
                            % (rec.get("item", rec.get("title", rec["id"])), changes)}
        return {"status": "abstain", "reason": "no_action", "tool": tool}

    def _definition_turn(self, text, web_only=False):
        """Answer a definition the archive holds, before routing or the web.

        "what is bash?" never reached the docs layer: the code-lane veto
        reads bash as a code request. It then abstained from routing and the
        web fallback answered it, even though the Bash manual was ingested.
        The heading that names the subject is the signal retrieval cannot
        use (the whole HTML manual is one Rust section, so every hit returns
        its head), so the consumer resolves the heading directly and cites
        it. Returning None keeps the ordinary pipeline - including the web
        fallback - for a subject the archive genuinely does not cover.
        """
        try:
            from organ.consumer.consumer_answer import (definition_answer,
                                                       definition_subject)
        except Exception:
            return None
        subject = definition_subject(text)
        if subject is None:
            return None
        if getattr(self, "docs", None) is None:
            try:
                self._docs_reload()
            except Exception:
                return None
            if getattr(self, "docs", None) is None:
                # No archive at all. With web_only the ordinary pipeline has
                # already run and abstained, so the web is the only source
                # left and may be offered; otherwise routing still gets its
                # chance before a definition question leaves for the web.
                return self._web_definition(text, subject) if web_only else None
        try:
            got = definition_answer(text, self.docs.get("ctx") or {})
        except Exception:
            return None
        if not got:
            # The archive has no heading naming the subject: this turn is not
            # a definition the archive can give, so the ordinary pipeline
            # keeps it (routing, then the web fallback, whose policy is its
            # own). Only a caller that has already run that pipeline
            # (web_only) may take the web from here.
            return self._web_definition(text, subject) if web_only else None
        _status, value, span = got
        src = None
        if isinstance(span, tuple) and span:
            src = ("%s > %s" % (span[1], span[0])
                   if len(span) > 1 else str(span[0]))
        try:
            import cited_material as _cited
            _cited.note_archive(
                text,
                [(value, span[1] if len(span) > 1 else "",
                  span[0] if span else "")],
                [src] if src else [])
        except Exception:
            pass
        self._docs_note = None
        self._docs_last = text
        return {"status": "done", "tool": "docs", "action": "query",
                "value": value, "source": src}

    def _web_definition(self, text, subject):
        """A definition the archive cannot give, answered from the web.

        Returns the web lookup when it is permitted and found something, and
        a refusal that offers the lookup otherwise, so the person is never
        left without a next step. With auto-web off and no agreement yet, the
        offer is the answer.
        """
        if self._personal_ask(text):
            # the same rule the auto-web fallback keeps: a question about the
            # person's own records is never answered from the open internet.
            # "what is my average expense" reads as a definition of
            # "my average expense" to this lane, and the subject alone is not
            # a licence to search for it.
            return {"status": "abstain", "reason": "no_record",
                    "detail": "nothing in your records mentions that",
                    "note": ("asks about your own records, so it is not "
                             "answered from the web")}
        autoweb = bool(getattr(self, "_auto_web", False))
        if self._surface("web").get("level") != "external":
            return None
        # the person's next "web" reply looks the subject up again, so it is
        # carried with the abstain rather than re-derived later
        self._last_ask = subject
        if not autoweb:
            # asking is not consent: with auto-web off the offer is the
            # answer until the person says "web" (or presses the button)
            self._web_offer = subject
            note = self._definition_note(subject)
            return {"status": "abstain", "reason": "no_tool",
                    "detail": ("documents say: the archive has no "
                               "definition of %s%s"
                               % (subject,
                                  " (%s)" % note if note else "")),
                    "advice": "I can search online for it - want me to?"}
        w = self._web_lookup("%s" % subject, resort=True)
        if isinstance(w, dict) and w.get("status") == "done":
            w["definition"] = subject
            return w
        self._web_offer = subject
        note = self._definition_note(subject)
        return {"status": "abstain", "reason": "no_tool",
                "detail": ("documents say: the archive has no definition "
                           "of %s%s and the web found none either"
                           % (subject,
                              " (%s)" % note if note else "")),
                "advice": "I can search online for it - want me to?"}

    def _definition_note(self, subject):
        """The docs note, when it is about this subject.

        A consumer abstain reason can be pipeline vocabulary ("no document
        retrieved") that says nothing about the term asked about; carrying it
        into the answer both loses the subject and shows the machinery. A note
        that names the subject - "Q9 is mentioned but never defined" - is the
        reason the definition is missing, so it stays.
        """
        note = getattr(self, "_docs_note", None)
        if not note:
            return None
        head = (subject or "").split()[0].lower() if subject else ""
        return note if head and head in note.lower() else None

    def _claimed_tool(self, text):
        """The one tool the words themselves point at, or None.

        A repair may fix a typo; it may not answer a request that named one
        tool with a different one, because that is a different request. The
        router's own weighted reading decides, so weak keywords count too -
        "the expenses log" names expenses - while still being outvoted by a
        tool's real vocabulary, because each word's evidence is scaled by how
        specific it is. An ambiguous reading claims nothing and blocks
        nothing.
        """
        try:
            got = self.route(text or "")
        except Exception:                       # pragma: no cover - defensive
            return None
        return got if isinstance(got, str) else None
