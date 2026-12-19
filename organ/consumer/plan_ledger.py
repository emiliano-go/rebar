"""Typed evidence ledger shared by the subgoals of one plan execution.

A plan answers a question by decomposing it into subgoals, and each subgoal
retrieves its own turns.  The same turn is routinely useful to several
subgoals ("the bike" is an operand of both the price lookup and the date
lookup), and the same sentence is routinely cited twice by one subgoal.  A
plain list of evidence dicts cannot say either of those things: it grows a
duplicate per citation, it has no notion of which subgoal an entry belongs
to, and nothing records whether the retrieval that produced it was complete.

This module is the typed ledger:

``EvidenceLedger.add``
    One row per ``(subgoal, session, turn, span)``.  A repeated citation of
    the same span by the same subgoal MERGES into the existing row (its
    ``support`` grows and the provenance records every query/kind that cited
    it) instead of appending a duplicate.
``EvidenceLedger.merged_rows``
    The cross-subgoal view: rows of different subgoals that name the same
    ``(session, turn, span)`` are grouped, so a caller can see one piece of
    evidence shared by a plan without losing which subgoal owns each copy.
``EvidenceLedger.coverage``
    Per step: does it have evidence, is its retrieval complete, and is every
    operand it depends on covered?  An answer is only as complete as its
    least complete operand.
``EvidenceLedger.provenance``
    For the final answer, the transitive subgoals and evidence ids it rests
    on, so a verified value can be traced back to rows instead of a bare
    score.

The ledger is also the owner boundary: a row carries the owner of its turn
(and the ledger an owner of its execution), a turn from another owner is not
admitted, and two ledgers of different owners cannot be merged.  A plan
execution for one person therefore cannot absorb another person's evidence
by accident.

Serialization is versioned (``SCHEMA``).  ``from_dict`` reads the current
object form and the legacy bare list of evidence dicts the executor used to
return, so a stored or in-flight execution does not have to be discarded
when the shape changes; an unknown future schema is a named error rather
than a silent misread.
"""
import json

SCHEMA = 2

# The fields every serialized row carries. Kept explicit so a consumer can
# read one field without asking whether this row happens to have it.
ROW_FIELDS = ("id", "subgoal", "session", "turn", "span", "date", "speaker",
              "text", "support", "owner", "provenance",
              "entity", "attribute", "value", "valid_from", "quote", "role")


def _span_of(turn_text, text):
    """Character span of ``text`` inside the turn, clipped to it.

    The sentence a record was read from is normally a substring of the turn;
    when it was normalized on the way (a joined list item, a stripped
    prefix) the first 40 characters are still a reliable anchor, and when
    nothing matches the span is the whole excerpt rather than a lie.
    """
    base = turn_text or ""
    text = text or ""
    if not text:
        return (0, 0)
    i = base.find(text)
    if i < 0 and len(text) >= 8:
        i = base.find(text[:40])
    if i < 0:
        return (0, len(text))
    return (i, i + len(text))


def _iso(date):
    """A turn date (tuple or string) as an ISO date, or None."""
    if not date:
        return None
    if isinstance(date, (tuple, list)) and len(date) == 3:
        try:
            return "%04d-%02d-%02d" % (int(date[0]), int(date[1]), int(date[2]))
        except (TypeError, ValueError):
            return None
    return str(date)


def _key(subgoal, session, turn, span):
    try:
        turn_no = int(turn)
    except (TypeError, ValueError):
        turn_no = -1
    sp = (int(span[0]), int(span[1])) if span else (0, 0)
    return (str(subgoal or ""), str(session or ""), turn_no, sp)


class EvidenceLedger:
    """The evidence of one plan execution, typed and shared by its subgoals."""

    def __init__(self, owner=None):
        self.owner = owner or None
        self._rows = {}        # identity key -> row
        self._order = []       # keys in insertion (= id) order
        self._complete = {}    # subgoal id -> bool
        self._stats = {"added": 0, "merged": 0, "refused": 0}

    # -- writing -------------------------------------------------------
    def add(self, subgoal, turn, text=None, query="", kind="", rank=None,
            span=None, owner=None, entity=None, attribute=None, value=None,
            valid_from=None, quote=None):
        """Cite one span of one turn for one subgoal; return the row id.

        ``turn`` is an executor turn record (``file``/``session``, ``rank``,
        ``date``, ``speaker``, ``text``).  The identity is
        ``(subgoal, session, turn, span)``: citing it again merges.  Returns
        None when the turn belongs to another owner (isolation) instead of
        silently recording it.
        """
        turn = turn or {}
        session = turn.get("file") or turn.get("session") or ""
        base_text = turn.get("text") or ""
        body = text if text is not None else base_text
        sp = tuple(span) if span is not None else _span_of(base_text, body)
        own = owner if owner is not None else turn.get("owner")
        if self.owner and own and own != self.owner:
            self._stats["refused"] += 1
            return None
        own = own or self.owner
        key = _key(subgoal, session, turn.get("rank"), sp)
        row = self._rows.get(key)
        if row is not None:
            row["support"] += 1
            prov = row["provenance"]
            for field, value in (("queries", query), ("kinds", kind)):
                if value and value not in prov[field]:
                    prov[field].append(value)
            if rank is not None:
                prov["ranks"].append(int(rank))
            if body and len(body) > len(row["text"]):
                row["text"] = body
            # Typed fields merge like the text: the first claim that names a
            # field keeps it, a later one only fills what was empty.
            for field, val in (("entity", entity), ("attribute", attribute),
                               ("value", value), ("valid_from", valid_from),
                               ("quote", quote)):
                if val in (None, ""):
                    continue
                have = row.get(field)
                if have in (None, "") or (field == "value" and have == 0):
                    row[field] = val
                elif field == "quote" and len(str(val)) > len(str(have)):
                    row[field] = val
                elif field != "quote" and str(have) != str(val):
                    # Two subgoals citing the same span with different typed
                    # values is a conflict, not a merge: keep the first and
                    # record the other so a later resolver can see both.
                    row["provenance"].setdefault("conflicts", []).append(
                        {"field": field, "kept": have, "seen": val})
            self._stats["merged"] += 1
            return row["id"]
        rid = "ev%d" % (len(self._order) + 1)
        row = {"id": rid, "subgoal": str(subgoal or ""), "session": session,
               "turn": turn.get("rank"), "span": [int(sp[0]), int(sp[1])],
               "date": _iso(turn.get("date")),
               "speaker": turn.get("speaker") or "",
               "text": body or "", "support": 1, "owner": own,
               "provenance": {"queries": [query] if query else [],
                              "kinds": [kind] if kind else [],
                              "ranks": [int(rank)] if rank is not None else []},
               "entity": entity or "", "attribute": attribute or kind or "",
               "value": (value if value is not None else body),
               "valid_from": valid_from or _iso(turn.get("date")),
               "quote": quote or (body or "")[:200],
               "role": turn.get("speaker") or ""}
        self._rows[key] = row
        self._order.append(key)
        self._stats["added"] += 1
        return rid

    def merge(self, other):
        """Absorb another ledger of the same owner; return self.

        Rows are re-added by identity (so a shared span keeps one row and
        gains support), completeness is ANDed per subgoal, and a foreign
        owner is refused rather than merged.
        """
        if other is None:
            return self
        if self.owner and other.owner and self.owner != other.owner:
            raise ValueError("cannot merge evidence ledgers of different owners")
        for row in other.rows():
            turn = {"file": row.get("session"), "rank": row.get("turn"),
                    "date": row.get("date"), "speaker": row.get("speaker"),
                    "text": row.get("text"), "owner": row.get("owner")}
            prov = row.get("provenance") or {}
            first = True
            for i in range(max(1, int(row.get("support") or 1))):
                self.add(row.get("subgoal"), turn, text=row.get("text"),
                         query=(prov.get("queries") or [""])[0] if first else "",
                         kind=(prov.get("kinds") or [""])[0] if first else "",
                         span=row.get("span"),
                         entity=row.get("entity") if first else None,
                         attribute=row.get("attribute") if first else None,
                         value=row.get("value") if first else None,
                         valid_from=row.get("valid_from") if first else None,
                         quote=row.get("quote") if first else None)
                first = False
        for sid, flag in (other._complete or {}).items():
            self._complete[sid] = bool(flag) and self._complete.get(sid, True)
        return self

    def complete(self, subgoal, flag=True):
        """Record whether a subgoal's retrieval was complete."""
        self._complete[str(subgoal)] = bool(flag)

    def is_complete(self, subgoal):
        return bool(self._complete.get(str(subgoal), True))

    # -- reading -------------------------------------------------------
    def rows(self, subgoal=None):
        out = []
        for key in self._order:
            row = self._rows[key]
            if subgoal is not None and row["subgoal"] != str(subgoal):
                continue
            out.append(dict(row))
        return out

    def get(self, row_id):
        for key in self._order:
            if self._rows[key]["id"] == row_id:
                return dict(self._rows[key])
        return None

    def merged_rows(self):
        """Evidence grouped across subgoals by (session, turn, span)."""
        groups = {}
        for row in self.rows():
            key = (row["session"], row["turn"], tuple(row["span"]))
            g = groups.setdefault(key, {"session": row["session"],
                                        "turn": row["turn"], "span": row["span"],
                                        "subgoals": [], "ids": [], "text": "",
                                        "support": 0})
            if row["subgoal"] not in g["subgoals"]:
                g["subgoals"].append(row["subgoal"])
            g["ids"].append(row["id"])
            g["support"] += int(row.get("support") or 1)
            if len(row.get("text") or "") > len(g["text"]):
                g["text"] = row.get("text") or ""
        return sorted(groups.values(),
                      key=lambda g: (-g["support"], g["subgoals"], g["ids"]))

    def operands(self, plan):
        """The steps each step consumes, from depends_on and ``$`` args."""
        out = {}
        for step in plan or []:
            deps = [str(d) for d in (step.get("depends_on") or [])]
            for value in (step.get("args") or {}).values():
                if isinstance(value, str) and value.startswith("$"):
                    ref = value[1:]
                    if ref not in deps:
                        deps.append(ref)
            out[str(step.get("id"))] = deps
        return out

    def coverage(self, plan):
        """Per step: covered = has evidence, complete, and every operand covered."""
        operands = self.operands(plan)
        out = {}
        for step in plan or []:
            sid = str(step.get("id"))
            deps = operands.get(sid) or []
            op_cov = {d: bool((out.get(d) or {}).get("covered")) for d in deps}
            rows = self.rows(subgoal=sid)
            complete = self.is_complete(sid)
            # A leaf subgoal must have produced evidence itself.  A derived
            # subgoal may legitimately add none (a count of a stated number
            # reuses the lookup's row), so its coverage is its operands'.
            covered = (complete and all(op_cov.values())
                       and (bool(rows) or bool(deps)))
            args = step.get("args") or {}
            out[sid] = {"op": step.get("op"), "covered": covered,
                        "records": len(rows), "complete": complete,
                        "role": args.get("role"),
                        "operand": args.get("operand"),
                        "operands": op_cov,
                        "missing": [d for d, ok in op_cov.items() if not ok]}
        return out

    def provenance(self, plan, answer=None):
        """The final answer's transitive subgoals and evidence ids."""
        operands = self.operands(plan)
        answer = str(answer if answer is not None else
                     (plan[-1]["id"] if plan else ""))
        seen, stack = [], [answer]
        while stack:
            sid = stack.pop()
            if sid in seen:
                continue
            seen.append(sid)
            stack.extend(operands.get(sid) or [])
        ids, operands = [], []
        for sid in seen:
            for row in self.rows(subgoal=sid):
                if row["id"] not in ids:
                    ids.append(row["id"])
            args = next((st.get("args") or {} for st in (plan or [])
                         if str(st.get("id")) == sid), {})
            if args.get("role"):
                operands.append({"step": sid, "role": args["role"],
                                 "text": args.get("operand") or "",
                                 "evidence": [r["id"] for r in self.rows(subgoal=sid)]})
        return {"answer": answer, "subgoals": seen, "evidence": ids,
                "operands": operands}

    def stats(self):
        d = dict(self._stats)
        d.update({"rows": len(self._order), "subgoals": len(self._complete),
                  "owner": self.owner})
        return d

    # -- serialization -------------------------------------------------
    def to_dict(self):
        return {"schema": SCHEMA, "owner": self.owner,
                "rows": self.rows(),
                "complete": dict(self._complete)}

    @classmethod
    def from_dict(cls, data, owner=None):
        """Load a serialized ledger, migrating the legacy list form.

        Raises ValueError for a schema this build does not know: reading a
        future ledger as if it were v2 would drop fields silently.
        """
        led = cls(owner=owner)
        if data is None:
            return led
        if isinstance(data, list):          # legacy: bare evidence list
            rows, complete = data, {}
        elif isinstance(data, dict):
            schema = int(data.get("schema") or 1)
            if schema > SCHEMA:
                raise ValueError("evidence ledger schema %d is newer than %d"
                                 % (schema, SCHEMA))
            rows = data.get("rows") or []
            complete = data.get("complete") or {}
            led.owner = led.owner or data.get("owner")
        else:
            raise ValueError("evidence ledger is not a list or object")
        for row in rows:
            if not isinstance(row, dict):
                continue
            turn = {"file": row.get("session"), "rank": row.get("turn"),
                    "date": row.get("date"), "speaker": row.get("speaker"),
                    "text": row.get("text"), "owner": row.get("owner")}
            prov = row.get("provenance") or {}
            query = (prov.get("queries") or [""])[0] if prov else ""
            kind = (prov.get("kinds") or [""])[0] if prov else ""
            for _ in range(max(1, int(row.get("support") or 1))):
                led.add(row.get("subgoal") or row.get("by") or "",
                        turn, text=row.get("text"), query=query, kind=kind,
                        span=row.get("span"), entity=row.get("entity"),
                        attribute=row.get("attribute"), value=row.get("value"),
                        valid_from=row.get("valid_from"),
                        quote=row.get("quote"))
                query = kind = ""
        for sid, flag in complete.items():
            led.complete(sid, flag)
        return led

    def dumps(self):
        return json.dumps(self.to_dict(), sort_keys=True)
