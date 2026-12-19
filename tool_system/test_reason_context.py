"""Reasoning-context injection suite.

Pins the contract of core_py/reason_context.py:

- privacy: an item owned by another user is never a candidate, and the
  dropped count says one was refused (no source id is echoed);
- freshness: a newer assertion for the same key supersedes an older one,
  the older value is retained in `superseded` so a correction can be
  reported, and an undated disagreement is a conflict (never a guess);
- relevance: an item sharing nothing with the question is dropped, so a
  small budget holds the answer rather than the nearest recent rows;
- budget: the rendered envelope never exceeds the requested characters,
  and per-kind caps keep one talkative source from filling it;
- honesty: no relevant item means `no_relevant_memory`, not a weak answer;
- determinism: the same items, query, clock and budget render identically;
- fallback: with the lane off, `answer_turn` returns the engine result
  unchanged (the no-context path is byte-identical);
- provenance: every selected item keeps its source id, and the prompt line
  is empty when nothing was selected.

Exit 0 = every gate holds.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_SESSION_STORE",
                      "/var/tmp/rebar_suites/reason_context/session.json")
os.environ["REBAR_TOTEM"] = "0"

from core_py import reason_context as rc  # noqa: E402

fails = 0
checks = 0


def chk(name, cond, detail=""):
    global fails, checks
    checks += 1
    print("%-4s %-58s %-4s %s"
          % ("R%d" % checks, name, "ok" if cond else "FAIL", detail))
    if not cond:
        fails += 1


def item(source, kind, text, **kw):
    return rc.ContextItem(source, kind, text, **kw)


# R1. tokens are stemmed and stopwords are dropped
chk("tokens stem plurals", rc.tokens("meetings invoices") == ["meeting",
                                                             "invoice"],
    repr(rc.tokens("meetings invoices")))
chk("content drops stopwords", "the" not in rc.content_tokens("the wifi"),
    repr(rc.content_tokens("the wifi")))

# R2. privacy: another user's row is never selected
items = [
    item("record:facts:1", "record", "facts title=wifi, value=net5",
         key="wifi", value="net5", owner="alice", ts=100.0),
    item("record:facts:9", "record", "facts title=wifi, value=secret",
         key="wifi", value="secret", owner="bob", ts=300.0),
]
env = rc.select("what is my wifi?", items, user="alice", limit=500, now=400.0)
chk("another user's record is refused",
    "record:facts:9" not in env.sources()
    and env.dropped.get("private") == 1, repr(env.summary()))

# R3. a newer assertion supersedes an older one and is the answer
items = [
    item("record:facts:1", "record", "facts title=wifi, value=net5",
         key="wifi", value="net5", owner="alice", ts=100.0),
    item("record:facts:2", "record", "facts title=wifi, value=net7",
         key="wifi", value="net7", owner="alice", ts=200.0),
]
env = rc.select("what is my wifi?", items, user="alice", limit=500, now=400.0)
found = rc.answer("what is my wifi?", env)
chk("newest value wins", found.get("answer") == "net7", repr(found))
chk("old value is retained as a correction",
    (found.get("correction") or {}).get("from") == "record:facts:1",
    repr(found.get("correction")))
chk("superseded item is not rendered",
    "record:facts:1" not in env.sources()
    and env.superseded.get("record:facts:1") == "record:facts:2",
    repr(env.superseded))

# R4. undated disagreement is refused, naming both sources
items = [
    item("record:facts:1", "record", "facts title=wifi, value=net5",
         key="wifi", value="net5", owner="alice"),
    item("record:facts:2", "record", "facts title=wifi, value=net7",
         key="wifi", value="net7", owner="alice"),
]
env = rc.select("what is my wifi?", items, user="alice", limit=500)
found = rc.answer("what is my wifi?", env)
chk("conflicting sources are refused",
    found.get("answer") is None
    and found.get("reason") == "conflicting_sources"
    and len(found.get("sources") or []) == 2, repr(found))

# R5. no relevant memory is an honest empty answer, not the nearest row
items = [item("record:shopping:1", "record", "shopping item=milk",
              key="milk", owner="alice", ts=390.0)]
env = rc.select("what is my passport number?", items, user="alice",
                limit=500, now=400.0)
found = rc.answer("what is my passport number?", env)
chk("unrelated rows do not become an answer",
    found.get("answer") is None
    and found.get("reason") == "no_relevant_memory", repr(found))

# R6. budget and per-kind cap hold
many = [item("record:facts:%d" % n, "record",
             "facts title=wifi%d, value=net%d" % (n, n),
             key="wifi%d" % n, value="net%d" % n, owner="alice", ts=n)
        for n in range(20)]
env = rc.select("wifi", many, user="alice", limit=200)
chk("budget is never exceeded", env.chars <= 200, str(env.chars))
chk("one kind cannot fill the envelope",
    sum(1 for i in env.items if i.kind == "record")
    <= rc.DEFAULT_PER_KIND, str(len(env.items)))

# R7. relevance beats recency
items = [
    item("record:facts:1", "record", "facts title=wifi, value=net7",
         key="wifi", value="net7", owner="alice", ts=100.0),
    item("record:shopping:1", "record", "shopping item=milk",
         key="milk", owner="alice", ts=399.0),
]
env = rc.select("what is my wifi?", items, user="alice", limit=500, now=400.0)
chk("relevant older row outranks recent unrelated row",
    env.sources() and env.sources()[0] == "record:facts:1",
    repr(env.sources()))

# R8. deterministic render
a = rc.select("wifi", items, user="alice", limit=500, now=400.0)
b = rc.select("wifi", items, user="alice", limit=500, now=400.0)
chk("same inputs render identically", a.render() == b.render(), a.render())

# R9. preference prose is read as a key/value
chk("preference sentence yields key/value",
    rc._infer_key_value("i prefer metric units") == ("preference",
                                                     "metric units"),
    repr(rc._infer_key_value("i prefer metric units")))
items = [item("memory:s1:0", "memory", "user: i prefer metric units",
              key="preference", value="metric units", owner="alice", ts=10.0)]
env = rc.select("what do i prefer?", items, user="alice", limit=500, now=20.0)
chk("preference question is answered from memory",
    rc.answer("what do i prefer?", env).get("answer") == "metric units",
    repr(rc.answer("what do i prefer?", env)))

# R10. the lane being off leaves an engine result untouched
before = {"status": "abstain", "reason": "no_tool", "tool": None}
os.environ[rc.ENV] = "0"
chk("lane off returns the result unchanged",
    rc.answer_turn(object(), "anything", before) is before, repr(before))
os.environ[rc.ENV] = "1"
env = rc.select("wifi", items, user="alice", limit=500)
ctl = type("C", (), {"_reason_ctx": env})()
after = rc.answer_turn(ctl, "anything", before)
chk("lane on with no match still returns the result",
    after is before, repr(after))

# R11. the prompt line is empty without context and bounded with it
chk("empty envelope has no prompt line",
    rc.facts_line(rc.ContextEnvelope(query="x")) == "", "")
line = rc.facts_line(rc.select("prefer", items, user="alice", limit=500),
                     max_chars=40)
chk("prompt line is bounded", len(line) <= 40, repr(line))

# R12. document passages are selectable and cited by document id
docs = [
    item("doc:warranty.md:0", "document",
         "The mixer warranty started on 03/09/26 and lasts two years.",
         key="warranty.md", owner="alice", meta={"doc": "warranty.md"}),
    item("doc:delivery.md:0", "document",
         "The desk delivery is expected on 18/12/26.",
         key="delivery.md", owner="alice", meta={"doc": "delivery.md"}),
]
env = rc.select("when did the mixer warranty start?", docs, user="alice",
                limit=500)
found = rc.answer("when did the mixer warranty start?", env)
chk("document evidence is found and cited",
    found.get("source_id") == "doc:warranty.md:0", repr(found))

# R13. always-on organ state is small and rides even without a lexical hit
items = [item("organ:date", "organ", "today is 2026-12-17", key="date",
              meta={"always": True})]
env = rc.select("what is my wifi?", items, user="alice", limit=500)
chk("organ state is kept without a match",
    env.sources() == ["organ:date"], repr(env.sources()))

# R14. earlier sessions are memory only for the owner who wrote them
import session_context as sc  # noqa: E402
sc.STORE = "/var/tmp/rebar_suites/reason_context/prior.json"
try:
    os.remove(sc.STORE)
except OSError:
    pass
sc._STORE_CACHE.update({"key": None, "data": None})
sc.record_turn("earlier-conversation", "my locker code is 4417",
               "noted", user="owner-prior-test")
sc.record_turn("earlier-conversation", "my locker code is 9999",
               "noted", user="owner-other-test")
mine = rc._session_items("current-conversation", "owner-prior-test")
theirs = rc._session_items("current-conversation", "owner-other-test")
chk("a prior session is recalled for its owner",
    any(i.source_id == "memory:earlier-conversation:0" for i in mine),
    repr([i.source_id for i in mine]))
chk("another owner's prior session is refused",
    not any("4417" in i.text for i in theirs),
    repr([i.text for i in theirs]))

# R15. semantic routing state is organ context when the turn asks for it
semantic = rc._organ_items("is the semantic router available?")
chk("semantic state is collected on a routing question",
    any(i.source_id == "organ:semantic" for i in semantic),
    repr([i.source_id for i in semantic]))

# R16. a paraphrase reaches the same fact through a general concept group
items = [item("record:facts:1", "record", "facts title=wifi, value=net7",
              key="wifi", value="net7", owner="alice", ts=100.0)]
env = rc.select("how do i get on the internet?", items, user="alice",
                limit=500, now=200.0)
found = rc.answer("how do i get on the internet?", env)
chk("a paraphrase still reaches the stored fact",
    found.get("answer") == "net7", repr(found))

# R17. the paraphrase widening never crosses an owner boundary
items = [
    item("record:facts:1", "record", "facts title=wifi, value=net7",
         key="wifi", value="net7", owner="alice", ts=100.0),
    item("record:facts:9", "record", "facts title=internet, value=secret",
         key="internet", value="secret", owner="bob", ts=300.0),
]
env = rc.select("how do i get on the internet?", items, user="alice",
                limit=500, now=400.0)
chk("a paraphrase match still refuses another owner",
    "record:facts:9" not in env.sources()
    and env.dropped.get("private") == 1, repr(env.summary()))

# R18. two-hop evidence: the first value names the second item's key
items = [
    item("record:contacts:1", "record",
         "contacts title=dentist, who=Dr. Ana Ruiz", key="dentist",
         value="Dr. Ana Ruiz", owner="alice", ts=100.0),
    item("record:contacts:2", "record",
         "contacts title=Ana Ruiz, phone=555-0101", key="ana ruiz",
         value="555-0101", owner="alice", ts=90.0),
]
env = rc.select("what is my dentist's phone number?", items, user="alice",
                limit=500, now=200.0)
found = rc.answer("what is my dentist's phone number?", env)
chk("a two-hop question follows the named key",
    found.get("answer") == "555-0101"
    and found.get("hops") == 1
    and found.get("sources") == ["record:contacts:1",
                                 "record:contacts:2"], repr(found))

# R19. the hop is not taken when the question stops at the first value
found = rc.answer("who is my dentist?", env)
chk("a one-hop question stops at the first value",
    found.get("answer") == "Dr. Ana Ruiz" and not found.get("hops"),
    repr(found))

# R20. passages of one document support each other instead of conflicting
docs = [
    item("doc:manual.md:0", "document",
         "The mixer warranty started on 03/09/26.", key="manual.md",
         owner="alice", meta={"doc": "manual.md"}),
    item("doc:manual.md:1", "document",
         "The mixer warranty lasts two years.", key="manual.md",
         owner="alice", meta={"doc": "manual.md"}),
]
env = rc.select("how long is the mixer warranty?", docs, user="alice",
                limit=500)
found = rc.answer("how long is the mixer warranty?", env)
chk("complementary passages are evidence, not a conflict",
    "two years" in str(found.get("answer") or "")
    and found.get("supporting") == ["doc:manual.md:0"], repr(found))

# R21. an ownerless legacy row is never handed to a named user
sc.record_turn("legacy-conversation", "my locker code is 0000", "noted")
mine = rc._session_items("current-conversation", "owner-prior-test")
chk("an ownerless legacy row is never handed to a named user",
    not any("0000" in i.text for i in mine),
    repr([i.text for i in mine]))

# R23. context assembly asks about the person, not the shared workspace
# An organisation's workspace is one controller for every member. Reading
# memory under its id hands one member's document claims to the next; the
# turn's actor is the identity the context belongs to.
import tempfile
from core_py import memory_imprint

_root = tempfile.mkdtemp(prefix="rc_org_")
_was_root = os.environ.get("REBAR_DATA_ROOT")
os.environ["REBAR_DATA_ROOT"] = _root
os.makedirs(os.path.join(_root, "orgs", "acme", "data"), exist_ok=True)


class _OrgTurn:
    user = "org-acme"
    actor = "bob"
    tools = {}
    docs = None


try:
    memory_imprint.imprint_document(
        "/docs/alice-vault.md", owner="org-acme",
        body="Alice's private document. The vault code is SWORDFISH-42.",
        sections=[{"section": "", "text": "The vault code is SWORDFISH-42."}])
    memory_imprint.imprint_document(
        "/docs/alice-own.md", owner="alice",
        body="Alice's own note. The locker code is CAVIAR-7.",
        sections=[{"section": "", "text": "The locker code is CAVIAR-7."}])
    turn = _OrgTurn()
    chk("context asks about the actor, not the shared workspace",
        rc.owner_for(turn) == "bob",
        rc.owner_for(turn))
    env = rc.build_for(turn, "what is the vault code",
                       user=rc.owner_for(turn))
    chk("a workspace-owned document claim never enters bob's context",
        not any("SWORDFISH" in i.text for i in env.items),
        [i.text for i in env.items][:3])
    env = rc.build_for(turn, "what is the vault code", user=turn.user)
    chk("reading as the workspace is what used to hand it over",
        any("SWORDFISH" in i.text for i in env.items),
        [i.text for i in env.items][:3])
    turn.actor = "alice"
    env = rc.build_for(turn, "what is the locker code",
                       user=rc.owner_for(turn))
    chk("alice reads her own memory in an org turn",
        any("CAVIAR-7" in i.text for i in env.items),
        [i.text for i in env.items][:3])
    turn.actor = "bob"
    env = rc.build_for(turn, "what is the locker code",
                       user=rc.owner_for(turn))
    chk("bob never reads alice's memory in an org turn",
        not any("CAVIAR-7" in i.text for i in env.items),
        [i.text for i in env.items][:3])
finally:
    if _was_root is None:
        os.environ.pop("REBAR_DATA_ROOT", None)
    else:
        os.environ["REBAR_DATA_ROOT"] = _was_root
    import shutil
    shutil.rmtree(_root, ignore_errors=True)

# R22. the lane is opt-in: only an explicit truthy value enables it
was = os.environ.get(rc.ENV)
try:
    for value, want in (("", False), ("0", False), ("banana", False),
                        ("1", True), ("true", True)):
        if value:
            os.environ[rc.ENV] = value
        else:
            os.environ.pop(rc.ENV, None)
        chk("lane enabled(%r) is %s" % (value or "unset", want),
            rc.enabled() is want, repr(rc.enabled()))
finally:
    if was is None:
        os.environ.pop(rc.ENV, None)
    else:
        os.environ[rc.ENV] = was

print("reason_context_test: %s (%d checks, %d fail)"
      % ("FAIL" if fails else "OK", checks, fails))
sys.exit(1 if fails else 0)
