"""Read-side memory and recall views for the API.

Split out of api_views so each module stays under the size ceiling; api_views
re-exports these names, so `api_views._recall` and the rebar_api paths are
unchanged.
"""
from core_py.loud import fell_back as _fell_back
import datetime
import os
import re
import time

import memory_ownership
from api_context import _ctl, _workspace_root

MEMORY_CLASSES = ("factual", "episodic", "procedural", "documentary")
# The name a portable copy carries, the same one memory_import reads. Kept here
# so an export states it without importing the reader; memory_import_test.py
# holds the two equal.
MEMORY_FORMAT = "rebar.memory/v1"


def _memory_class(item):
    """Which of the four systems one remembered thing belongs to.

    The writers used two spellings for the same idea, memory:<class> on the
    episodic and documentary layers and a bare name on the other two, so both
    are read here. The writers were brought into line with each other, and this
    still understands items written before that, which is the only reason the
    tag names are checked twice.
    """
    tags = [str(t) for t in (item.get("tags") or [])]
    for tag in tags:
        if tag.startswith("memory:"):
            name = tag.split(":", 1)[1]
            if name in MEMORY_CLASSES:
                return name
    meta = item.get("metadata") or {}
    if str(meta.get("memory") or "") in MEMORY_CLASSES:
        return str(meta.get("memory"))
    for bare, name in (("fact", "factual"), ("procedure", "procedural"),
                       ("episode", "episodic"), ("document", "documentary")):
        if bare in tags:
            return name
    return "other"


def _memory_item(item):
    """One remembered thing, in the shape a panel or an export needs.

    Every field is read from what the store returned; nothing is inferred and
    nothing is summarised, so a person reading this sees the claim, its class,
    its tags and the files it came from.
    """
    return {
        "id": item.get("id"),
        "class": _memory_class(item),
        "type": item.get("type"),
        "title": item.get("title"),
        "statement": item.get("statement"),
        "tags": item.get("tags") or [],
        "confidence": item.get("confidence"),
        "verifiedAt": item.get("verifiedAt") or item.get("verified_at"),
        "createdAt": item.get("createdAt") or item.get("created_at"),
        "validFrom": item.get("validFrom") or item.get("valid_from"),
        "validTo": item.get("validTo") or item.get("valid_to"),
        "evidence": [e.get("path") for e in (item.get("evidence") or [])
                     if isinstance(e, dict) and e.get("path")],
    }


def _receipt(res):
    """What a figure rests on, so a stranger can repeat the arithmetic.

    Only the evidence: the rows, the shape the question asked for, the field the
    figure is about and the figure itself. No prose and no model output, because
    none of that can be checked and all of it can be admired.

    verify_answer.py already checks that the records an answer cites are the
    ones in the archive. This covers the other half: that the number an answer
    states is the one those records produce. Both halves are needed, since a
    real record and a wrong total is the failure that matters most.
    """
    if not isinstance(res, dict) or res.get("status") != "done":
        return None
    rows = res.get("records")
    if not isinstance(rows, list) or not rows:
        return None
    shape = res.get("aggregate")
    out = {"tool": res.get("tool"), "shape": shape, "rows": rows}
    if shape == "count":
        out["claimed"] = res.get("count", len(rows))
        return out
    if shape == "sum":
        if res.get("sum") is None or not res.get("sumField"):
            return None
        out["field"] = res["sumField"]
        out["claimed"] = res["sum"]
        return out
    if shape == "average":
        if res.get("average") is None or not res.get("sumField"):
            return None
        out["field"] = res["sumField"]
        out["claimed"] = res["average"]
        out["total"] = res.get("sum")
        out["count"] = res.get("count")
        return out
    if shape in ("min", "max"):
        extreme = res.get("extreme") or {}
        if extreme.get("value") is None or not extreme.get("field"):
            return None
        out["field"] = extreme["field"]
        out["claimed"] = extreme["value"]
        out["record"] = extreme.get("record")
        return out
    if shape == "group":
        groups = res.get("groups")
        if not isinstance(groups, list) or not groups:
            return None
        out["groupBy"] = res.get("groupBy")
        out["moneyField"] = res.get("sumField")
        out["claimed"] = groups
        return out
    return None


def _memory_export_item(item):
    """One remembered thing, with everything needed to put it back.

    The panel shape is deliberately small; a portable copy cannot be. Metadata is
    what a type's rules are checked against and evidence is what a claim rests
    on, so both travel with their content instead of as a bare path that only
    works inside the store they came from.
    """
    out = _memory_item(item)
    out["metadata"] = item.get("metadata") or {}
    out["provenance"] = item.get("provenance") or []
    out["scope"] = item.get("scope")
    out["importance"] = item.get("importance")
    out["assertedBy"] = item.get("assertedBy") or item.get("asserted_by")
    out["evidenceDetail"] = [e for e in (item.get("evidence") or [])
                             if isinstance(e, dict)]
    return out


def _memory_owner(hit):
    """Who a mirrored memory belongs to, as the mirror records it.

    Every writer tags its rows with `user:<uid>` and repeats it in metadata;
    a row written before that agreement has neither and is legacy, not
    someone else's.
    """
    if not isinstance(hit, dict):
        return None
    meta = hit.get("metadata")
    if isinstance(meta, dict) and meta.get("rebar_user"):
        return str(meta["rebar_user"])
    for tag in hit.get("tags") or []:
        tag = str(tag)
        if tag.startswith("user:") and len(tag) > 5:
            return tag[5:]
    return None


def _memory_owned(hit, user, root=None):
    """Whether this workspace may read a memory.

    An owned row belongs to its owner. A legacy row (no owner tag) follows
    memory_ownership's policy: hidden in a multi-tenant deployment, the one
    workspace's in a single-user one, and never silently everybody's.
    """
    return memory_ownership.owned_by(hit, user, root=root)


def _memory_client(ctl):
    """The Totem client this process reads the shared store with.

    An in-process controller owns the mirror switch and hands out a live
    client. The MCP proxy cannot: a client object does not survive the wire
    (it arrives as its repr string) and its private accessor is not on the
    strict surface, so asking it would look exactly like a mirror that is
    off. What is local is decided locally - a class that defines _totem
    answers for itself, and the proxy defers to this process's own switch
    and client, because the store is a file both processes name. Returns
    (client, why_not): exactly one is None.
    """
    local_switch = getattr(type(ctl), "_totem", None) is not None
    got = ctl._totem() if local_switch else None
    if got is not None and hasattr(got, "memory_search"):
        return got, None
    if local_switch and got is None:
        return None, "the memory mirror is off, so nothing is written or read"
    if os.environ.get("REBAR_TOTEM") != "1":
        return None, "the memory mirror is off, so nothing is written or read"
    try:
        import totem_client
        return totem_client.shared_client(), None
    except Exception as e:  # noqa: BLE001 - the panel reports it as its error
        _fell_back()
        return None, "%s: %s" % (type(e).__name__, e)


def _memory_is_past(item):
    """Whether a memory is something that was true rather than something that is.

    The store keeps a superseded statement so an as-of read can still find it,
    and its own search returns those rows even when stale ones were not asked
    for, so a panel listing both values as current would be the exact lie this
    system exists to avoid. The judgement is made here, and what was set aside is
    counted rather than hidden, because a memory that quietly vanished is the
    other way to be wrong about the past.
    """
    if str(item.get("status") or "") in ("superseded", "expired", "retired"):
        return True
    return not _valid_at(item, datetime.datetime.now(datetime.timezone.utc))


def _memory_payload(limit=60, full=False, history=False, user=None,
                    controller=None):
    """What REBAR remembers, read-only, for the panels and for export.

    The store is the one totem_client.default_project() names: the owner's own,
    beside the rest of their data, never the coding agent's engineering memory.
    When the mirror is off this says so rather than reporting an empty memory,
    because "nothing remembered" and "not remembering at all" are different
    answers and only one of them is about the person's data.
    """
    c = controller if controller is not None else _ctl(user)
    out = {"store": None, "user": getattr(c, "user", "default"),
           "total": 0, "past": 0,
           "classes": {name: 0 for name in MEMORY_CLASSES},
           "items": [], "error": None}
    try:
        from totem_client import default_project
        out["store"] = default_project()
    except Exception as e:
        _fell_back()
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    client, why_not = _memory_client(c)
    if client is None:
        out["error"] = why_not
        return out
    # Ask for the rows that stopped being true as well, whatever the caller asked
    # to see. The store quietly stops offering a closed window to a plain search,
    # so a panel that did not ask would report nothing set aside, and a person
    # reading it could not tell "I never knew that" from "I used to think so".
    want = limit if history else max(limit * 2, 40)
    try:
        hits = client.memory_search(query="", tags=["rebar"], limit=want,
                                    include_expired=True,
                                    include_stale=True) or []
    except Exception as e:
        _fell_back()
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    # The store is one project for the whole machine, so a search by the
    # rebar tag alone returns every workspace's rows. Ownership is the
    # user tag the writers put on each row; a row with no tag is legacy and
    # memory_ownership decides it (hidden in multi-tenant, the one
    # workspace's in single-user), never "everybody's".
    root = _workspace_root(c)
    policy = memory_ownership.legacy_policy(root=root)
    legacy = [h for h in hits if memory_ownership.owner_of(h) is None]
    hits = [h for h in hits if _memory_owned(h, c.user, root=root)]
    out["legacy"] = {"mode": policy["mode"], "owner": policy["owner"],
                     "reason": policy["reason"],
                     "hidden": (len(legacy) if policy["owner"] != c.user
                                else 0),
                     "claim": memory_ownership.claim_hint(policy)}
    items = []
    past = 0
    for hit in hits:
        if not history and _memory_is_past(hit):
            past += 1
            continue
        items.append(_memory_export_item(hit) if full else _memory_item(hit))
    for item in items:
        if item["class"] in out["classes"]:
            out["classes"][item["class"]] += 1
    out["items"] = items[:limit] if not history else items
    out["total"] = len(out["items"])
    out["past"] = past
    return out


def _memory_export(user=None, controller=None):
    """A portable copy of the memory, so it can leave with its owner.

    Plain JSON with a format and a timestamp, no database handle and no path
    into the store, so it can be imported elsewhere or read by eye. The limit is
    high on purpose: an export that silently stops at sixty items would be a lie
    about what was exported.
    """
    doc = _memory_payload(limit=1000, full=True, history=True, user=user,
                          controller=controller)
    return {"format": MEMORY_FORMAT,
            "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "store": doc["store"], "user": doc["user"],
            "classes": doc["classes"], "count": doc["total"],
            # what was withheld and how to claim it: an export that silently
            # stops at the readable rows would be a lie about the store
            "legacy": doc.get("legacy"),
            "error": doc["error"], "items": doc["items"]}




# What shape of question wants what kind of memory. A "when" wants the events
# that happened, a "how do I" wants the rule somebody settled, and a plain "who
# is" wants the fact. Order matters: the contract question below carries both
# "what is" and "contract", and the document is what it is really asking about.
_RECALL_WANTS = (
    (("when ", "when did", "when was", "last time", "how long ago"), "episodic"),
    (("how do i", "how should i", "how to", "what do i do"), "procedural"),
    (("where in the", "which section", "what does the", "contract", "manual",
      "document", "paperwork"), "documentary"),
    (("who ", "who is", "what is", "what's", "how much", "do i have"), "factual"),
)


def _recall_wants(question):
    """The kind of memory a question is shaped like, or None when it is vague.

    A preference, never a filter: the store is the only thing that knows what it
    has, and a question can be answered by a class it did not ask for.
    """
    low = " %s " % (question or "").strip().lower()
    for cues, name in _RECALL_WANTS:
        for cue in cues:
            if cue in low:
                return name
    return None


def _recall_when(item):
    """The moment a memory is about, as the store recorded it."""
    for key in ("validFrom", "createdAt"):
        stamp = item.get(key)
        if stamp:
            return str(stamp)
    return None


_RECALL_STOP = set("""a an and are as at be but by did do does for from had has
have i if in into is it its last me my of on or so that the their them then
there these they this to was we were what when where which who why will with
you your about after before much many""".split())


def _recall_words(text):
    """The words a question carries that could name something."""
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) >= 4 and w not in _RECALL_STOP]


# Everyday equivalents, for asking the store a second way.
#
# The store matches words. A question that shares none with a memory returns
# nothing, however plainly it means the same thing: "what is my slogan" against
# a memory titled motto. This is a curated lexicon rather than a model, small
# enough to read, free to run on the owner's own machine, and wrong in ways a
# person can see and take out. Embeddings are the general answer and the store
# has a table for them; this is what can be trusted today.
_SYNONYMS = {
    "slogan": ("motto",), "motto": ("slogan",),
    "network": ("wifi",), "wifi": ("network",),
    "medicine": ("meds", "pills", "tablets"), "meds": ("medicine", "pills"),
    "tablets": ("medicine", "pills"), "pills": ("medicine", "meds"),
    "doctor": ("dentist", "clinic"), "dentist": ("doctor", "teeth"),
    "clinic": ("doctor", "surgery"),
    "car": ("van", "vehicle"), "vehicle": ("car", "van"), "van": ("car",),
    "spend": ("spent", "paid", "cost"), "spent": ("spend", "paid", "cost"),
    "paid": ("spend", "spent", "cost"), "cost": ("spent", "price"),
    "price": ("cost", "paid"), "bought": ("spend", "paid", "order"),
    "bill": ("invoice", "receipt"), "invoice": ("bill", "receipt"),
    "receipt": ("bill", "invoice"),
    "home": ("house", "flat"), "house": ("home", "flat"),
    "phone": ("mobile",), "mobile": ("phone",),
    "job": ("work",), "work": ("job",),
    "birthday": ("born",), "born": ("birthday",),
    "wife": ("spouse", "partner"), "husband": ("spouse", "partner"),
    "partner": ("spouse",), "spouse": ("wife", "husband", "partner"),
    "sister": ("sibling",), "brother": ("sibling",),
    "email": ("mail", "inbox"), "mail": ("email", "inbox"),
    "bank": ("account",), "account": ("bank",),
    "insurance": ("policy",), "policy": ("insurance",),
}


def _recall_expand(words):
    """The question's words plus everyday equivalents, as one string.

    One step only, and only out of words the question already carries: a chain
    would drift away from what was asked. The result is used both to probe the
    store and to test overlap, because a memory reached through an equivalent
    word would otherwise be fetched and then dropped for sharing no word with
    the sentence as it was spoken.
    """
    tokens = _recall_words(words)
    extra = []
    for word in tokens:
        for other in _SYNONYMS.get(word, ()):
            if other not in tokens and other not in extra:
                extra.append(other)
    return " ".join(tokens + extra)


def _recall_overlap(question, item):
    """Which of the question's words this memory actually contains.

    The store's own search is generous and will return a memory that shares no
    word with the question. Retrieval that always answers something cannot say
    "nothing is remembered", so a memory with no shared word is dropped rather
    than ranked last.
    """
    hay = " ".join([str(item.get("title") or ""),
                    str(item.get("statement") or ""),
                    " ".join(str(t) for t in (item.get("tags") or []))]).lower()
    return [w for w in _recall_words(question) if w in hay]


def _recall_score(question, item, rank, wants, shared=()):
    """Score one memory against one question, and say why it scored.

    The reasons travel with the score so a person can argue with the order
    instead of with a number. Nothing here asks a model: the same question
    returns the same order every time.
    """
    score = 1.0 / (rank + 1)
    why = ["found by search at rank %d" % (rank + 1)]
    if shared:
        score += 0.05 * len(shared)
        why.append("shares %s" % ", ".join("'%s'" % w for w in shared[:3]))
    if wants and item.get("class") == wants:
        # Large on purpose. A one-rank lexical gap is worth more than a small
        # bonus, and then a "when did I last buy olive oil" is answered by the
        # rule about olive oil because its title matches the shop's better. The
        # shape of the question is the strongest evidence about which kind of
        # memory answers it; the rest of the score orders within that.
        score += 0.9
        why.append("the question is shaped like %s" % wants)
    conf = item.get("confidence")
    if isinstance(conf, (int, float)):
        score += 0.15 * max(0.0, min(1.0, float(conf)))
        why.append("confidence %.2f" % float(conf))
    when = _recall_when(item)
    if when:
        try:
            stamp = time.strptime(when[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")
            age = (time.time() - time.mktime(stamp)) / 86400.0
            if 0 <= age < 14:
                score += 0.10
                why.append("within the last two weeks")
        except Exception:
            _fell_back()
            pass
    return score, why


def _recall_named(item):
    """The subject a memory names after its own, if it names one.

    This is the link rebar writes in its own fields rather than as an edge in the
    store: a fact phrased "sister is Ana" points at the fact about Ana, and the
    pointer is the shape of the sentence, because that is how a person states a
    fact about a person. The store's relation kinds are epistemic (supersedes,
    derived_from, touches) and none of them means "concerns the same subject", so
    an entity edge written there would be a claim the store cannot back.
    """
    statement = str(item.get("statement") or "").strip()
    if " is " not in statement:
        return None
    named = statement.rsplit(" is ", 1)[1]
    for cut in (",", ";", "."):
        named = named.split(cut)[0]
    words = [w for w in _recall_tokens(named)
             if len(w) >= 3 and w not in _RECALL_STOP]
    return words[0] if words else None


def _recall_tokens(text):
    """The plain words of a phrase, in order, without punctuation."""
    return [w for w in "".join(c if c.isalnum() else " "
                               for c in str(text or "").lower()).split() if w]


def _recall_hop(client, question, items, user=None, root=None):
    """Follow one link out of the best memory, when the question needs it.

    A question can ask about two things at once ("where does my sister work") and
    one memory holds only the first, so the subject named inside that memory is
    looked up as a memory of its own. The hop only runs when the question has a
    part the first memory left open, which keeps an ordinary question from
    dragging in an unrelated memory that happens to be named in the sentence.
    """
    if not items:
        return items, []
    source = items[0]
    asked = set(_recall_words(question))
    if not asked - set(_recall_overlap(question, source)):
        return items, []
    named = _recall_named(source)
    if not named:
        return items, []
    seen = set(i.get("id") for i in items)
    try:
        hits = [h for h in (client.memory_search(query=named,
                                                tags=["rebar"], limit=6) or [])
                if _memory_owned(h, user, root=root)]
    except Exception:
        _fell_back()
        return items, []
    trailed = []
    for hit in hits:
        if hit.get("id") in seen:
            continue
        if not _memory_owned(hit, user, root=root):
            continue
        item = _memory_item(hit)
        # The link is the subject, so a memory that does not contain it is not
        # what the link points at. The store's search is generous enough to
        # return something on any query, and an unrelated memory arriving with a
        # trail attached would read as evidence it is not.
        if named not in ("%s %s" % (item.get("title") or "",
                                    item.get("statement") or "")).lower():
            continue
        item["when"] = _recall_when(hit)
        item["score"] = 0.0
        item["via"] = "reached through '%s', named in '%s'" % (
            named, source.get("title") or "the memory above")
        item["why"] = [item["via"]]
        trailed.append(item)
        if len(trailed) >= 2:
            break
    return items + trailed, [i["via"] for i in trailed]


def _as_of_moment(text):
    """The moment an as-of read means, or None when it cannot be read.

    A date alone means the end of that day, because "what did I believe on
    1 March" asks about the day and a memory recorded during it was believed by
    its end. A full timestamp is taken as given. Anything else returns None, and
    the caller refuses: a temporal question answered at the wrong moment is
    worse than a temporal question declined.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    if len(raw) == 10:
        raw += "T23:59:59+00:00"
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        moment = datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment


def _valid_at(item, moment):
    """Whether a memory's own window contains a moment.

    The lower bound is validFrom, falling back to created when the item makes no
    validity claim: that is the closest the store comes to saying "true since",
    and a memory recorded today was not believed last year. The upper bound is
    validTo, which a supersession or a correction sets; an open end means the
    memory still stands. When both are missing the item says nothing about time
    and it is kept, because answering a temporal question by silently dropping a
    memory would hide the one thing this read exists to show.
    """
    start = _as_of_moment(item.get("validFrom") or item.get("createdAt") or "")
    end = _as_of_moment(item.get("validTo") or "")
    if start is not None and start > moment:
        return False
    if end is not None and end <= moment:
        return False
    return True


def _recall(question, limit=6, as_of=None, user=None, controller=None):
    """What is remembered about a question, ranked, with what it rests on.

    Retrieval is the store's own search plus a reranker in this file, so the same
    question returns the same memories in the same order.

    One hop is taken out of the best memory when the question has a part that
    memory left open, because rebar keeps its links between facts in its own
    fields rather than as edges in the store. What the hop reaches arrives with
    the trail that led there rather than folded into the ranking, so a person can
    see which part of an answer came from which memory.

    An as-of read asks the same question of the store as it stood at a moment:
    a memory whose own window does not contain that moment is dropped before
    ranking and counted, because "I believe this now" and "I believed this in
    March" are different claims and only one of them may be true.
    """
    out = {"question": question, "store": None, "asked": 0, "items": [],
           "via": [], "answerable": False, "error": None, "note": None,
           "asOf": None, "dropped": 0, "stale": 0}
    c = controller if controller is not None else _ctl(user)
    moment = None
    if as_of:
        moment = _as_of_moment(as_of)
        if moment is None:
            out["error"] = ("%r is not a moment this can read: give a date like "
                            "2026-03-01, or a full timestamp" % str(as_of))
            return out
        out["asOf"] = moment.isoformat()
    try:
        from totem_client import default_project
        out["store"] = default_project()
    except Exception as e:
        _fell_back()
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    _c = c
    who = getattr(_c, "user", None) or user or "default"
    root = _workspace_root(_c)
    client, why_not = _memory_client(_c)
    if client is None:
        out["error"] = why_not
        return out
    words = (question or "").strip()
    if not words:
        out["note"] = "ask a question and this reports what is remembered about it"
        return out
    # Ask the store twice: once with the question as spoken, and once with only
    # the words that could name something. The spoken question is what a person
    # meant; the short one is what a keyword index can match, and asking only the
    # first loses a memory whose subject is one word of a longer sentence.
    probes = [words]
    content = " ".join(_recall_words(words))
    if content and content != words.strip():
        probes.append(content)
    # Third probe: the same words with their everyday equivalents, so a question
    # that shares none with a memory can still reach it. The store is asked, not
    # guessed at, and whatever comes back is scored below like anything else.
    expanded = _recall_expand(words)
    if expanded and expanded not in probes:
        probes.append(expanded)
    hits = []
    seen = set()
    legacy_hidden = set()
    try:
        for probe in probes:
            for hit in (client.memory_search(query=probe, tags=["rebar"],
                                             limit=max(limit * 3, 12),
                                             include_expired=bool(moment))
                        or []):
                if not _memory_owned(hit, who, root=root):
                    if memory_ownership.owner_of(hit) is None:
                        legacy_hidden.add(hit.get("id"))
                    continue
                key = hit.get("id") or ("%s|%s" % (hit.get("title"), hit.get("statement")))
                if key in seen:
                    continue
                seen.add(key)
                hits.append(hit)
    except Exception as e:
        _fell_back()
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    out["asked"] = len(hits)
    if legacy_hidden:
        policy = memory_ownership.legacy_policy(root=root)
        out["legacy"] = {"mode": policy["mode"], "owner": policy["owner"],
                         "hidden": len(legacy_hidden),
                         "claim": memory_ownership.claim_hint(policy)}
    wants = _recall_wants(words)
    ranked = []
    now = datetime.datetime.now(datetime.timezone.utc)
    for rank, hit in enumerate(hits):
        # The present tense is a moment too. A memory whose own window has ended
        # was not true now, and one a later statement superseded is history
        # rather than fact, so the same arithmetic runs when no as-of was asked
        # for. It is counted under its own name: an as-of read excluding
        # something says what was believed then, and a current read excluding
        # something says what holds now, and letting the two share a counter
        # would make a correction look like a temporal question.
        if not _valid_at(hit, moment if moment is not None else now):
            out["dropped" if moment is not None else "stale"] += 1
            continue
        if moment is None and str(hit.get("status") or "") in (
                "superseded", "expired", "retired"):
            out["stale"] += 1
            continue
        item = _memory_item(hit)
        shared = _recall_overlap(expanded or words, item)
        if not shared:
            continue
        reached = sorted(set(shared) - set(_recall_words(words)))
        if reached:
            # it answers the question through a different word than the one
            # asked with, and the trail says so rather than letting a synonym
            # pass for a plain match
            item["reachedBy"] = reached
        item["confidence"] = hit.get("confidence")
        item["when"] = _recall_when(hit)
        item["score"], item["why"] = _recall_score(words, item, rank, wants, shared)
        item["score"] = round(item["score"], 3)
        if reached:
            # the word that carried it is not the word it was asked with, and the
            # reason line should not read as though the asker had said "motto"
            asked = sorted(set(_recall_words(words)) - set(shared))[:2]
            item["why"].append("reached by '%s', asked with '%s'"
                               % (", ".join(reached), ", ".join(asked) or "?"))
        ranked.append(item)
    ranked.sort(key=lambda i: i["score"], reverse=True)
    out["items"], out["via"] = _recall_hop(client, words, ranked[:limit],
                                          user=who, root=root)
    out["answerable"] = bool(out["items"])
    if not out["items"]:
        if moment is not None and out["dropped"]:
            out["note"] = ("nothing was believed about that on %s; %d memory(s) "
                           "answer the question but only from later"
                           % (out["asOf"], out["dropped"]))
        elif moment is not None:
            out["note"] = "nothing was believed about that on %s" % out["asOf"]
        else:
            out["note"] = "nothing is remembered about that"
    return out

