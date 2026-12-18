"""Session-context carry-over suite.

Goal: a user can say "the second one" and be understood, and can ask
"what did we just talk about" and get an answer.

Design facts this suite pins down:
- `session_context.compact_preamble` keeps only real user/assistant turns
  (harness noise / rebartools markers / angle-bracket echoes dropped),
  capped at the last 5.
- `resolve_referent` rewrites ordinals ("the second one") to the candidate
  entity in preamble order, and pronouns ("remove it") to the most recent
  candidate; with no candidates, or no referent syntax, text is unchanged.
- `session_id_for` prefers an explicit session header, else hashes the
  first user turn so stateless clients still share one store bucket.
- `record_turn` / `stored_turns` persist per-session turns to
  .rebar/session_context.json (MAX_TURNS=20); `get_session_context` in
  tools/learn_cmd is the organ query that exposes them as prose, and the
  "what did we just talk about" intent routes to it.

Exit 0 = every session-context behaviour holds.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session_context as sc

ROOT = os.path.join(tempfile.gettempdir(), "rebar_suites",
                    "session_context_test")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)
os.environ["REBAR_TOTEM"] = "0"

# point the durable store at a scratch dir before ToolCtl does anything.
# The tool server is another process, so the path must travel in the
# environment it inherits; setting sc.STORE alone only moves this process.
sc.STORE = os.path.join(ROOT, "session_context.json")
# the engine runs in the MCP server child: it only sees the store if the
# path travels in the environment it inherits
os.environ["REBAR_SESSION_STORE"] = sc.STORE

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ctl = tool_ctl.ToolCtl(data=ROOT)
fails = 0


def chk(name, cond, detail=""):
    global fails
    print("%-4s %-52s %-4s %s" %
          ("S%d" % (chk.n + 1), name, "ok" if cond else "FAIL", detail))
    chk.n += 1
    if not cond:
        fails += 1


chk.n = 0

# C1. compact_preamble keeps real turns, drops harness noise
msgs = [
    {"role": "system", "content": "you are rebar"},
    {"role": "user", "content": "add milk"},
    {"role": "assistant", "content": "added milk"},
    {"role": "user", "content": "rebartools.remember: x"},
    {"role": "assistant", "content": "<compaction checkpoint>"},
    {"role": "user", "content": "buy bread"},
]
turns = sc.compact_preamble(msgs)
chk("C1 preamble keeps real turns only",
    turns == [("user", "add milk"), ("assistant", "added milk"),
              ("user", "buy bread")], repr(turns))

# C2. preamble capped at last 5
turns = sc.compact_preamble(
    [{"role": "user", "content": "turn %d" % i} for i in range(9)])
chk("C2 preamble capped at last 5",
    turns[-1] == ("user", "turn 8") and len(turns) == 5, repr(turns))

# C3. ordinal resolution: "the second one" -> second candidate
turns = [("user", "add milk"), ("user", "buy bread"),
         ("user", "get eggs")]
out = sc.resolve_referent("what is the second one", turns)
chk("C3 'the second one' resolves to bread", out == "what is bread", out)

# C4. ordinal resolution via list items: numbered mentions
turns = [("assistant", "Here are your options:\n- milk\n- bread\n- eggs")]
out = sc.resolve_referent("remove the second one", turns)
chk("C4 list ordinals resolve in order", out == "remove bread", out)

# C5. pronoun resolves to the most recent candidate
turns = [("user", "add milk"), ("user", "buy bread")]
out = sc.resolve_referent("remove it", turns)
chk("C5 pronoun resolves to latest candidate", out == "remove bread", out)

# C6. no referent syntax -> text untouched
out = sc.resolve_referent("list everything", turns)
chk("C6 plain text untouched", out == "list everything", out)

# C7. no candidates -> text untouched
out = sc.resolve_referent("remove it", [("user", "hello there friend")])
chk("C7 no candidates -> untouched", out == "remove it", out)

# C8. session id: explicit header wins
chk("C8 header session id wins",
    sc.session_id_for({"X-Session-Id": "abc123"}, []) == "abc123", "")

# C9. session id: falls back to first-user-turn hash
sid = sc.session_id_for(None, [{"role": "user", "content": "add milk"}])
chk("C9 fallback session id stable + hashed",
    sid.startswith("h") and
    sid == sc.session_id_for(None, [{"role": "user", "content": "add milk"}]),
    sid)

# C10. durable record/store round-trip + MAX_TURNS cap
for i in range(25):
    sc.record_turn("sess1", "user turn %d" % i, "assistant %d" % i,
                   user="default")
stored = sc.stored_turns("sess1", limit=20, user="default")
chk("C10 store caps at 20 rows, keeps newest",
    len(stored) == 40 and stored[-2] == ("user", "user turn 24")
    and stored[-1] == ("assistant", "assistant 24"), repr(stored[-2:]))
raw = json.load(open(sc.store_path("default")))
chk("C10 store file is per-session dict", "default\x1fsess1" in raw, repr(list(raw)))

# C11. organ query tool: get_session_context returns (role, text) pairs.
# The call crosses MCP's JSON wire, so a pair arrives as a two-item list;
# accept both shapes rather than pinning the transport's tuple-to-list loss.
pairs = [tuple(pair) if isinstance(pair, (list, tuple)) else pair
         for pair in ctl.get_session_context("sess1")]
chk("C11 get_session_context serves stored turns",
    ("user", "user turn 24") in pairs
    and ("assistant", "assistant 24") in pairs, repr(pairs[-2:]))

# C12. organ query tool: unknown session = no prior turns
pairs = ctl.get_session_context("nobody")
chk("C12 unknown session says empty", pairs == [], repr(pairs))

# C13. "what did we just talk about" intent routes to the organ
sc.record_turn("sess2", "add milk to the list", "added milk",
               user="default")
r = ctl.handle("what did we just talk about")
out = r["reply"] if isinstance(r, dict) else str(r)
chk("C13 session intent answers from store",
    "milk" in out.lower() and "recent turns" in out.lower(),
    out[:160].replace("\n", " "))

# C14. ordinary question does NOT hit the session organ
out = ctl.handle("what is the capital of France")
out = out if isinstance(out, str) else str(out.get("reply") or out)
chk("C14 ordinary question not swallowed by organ",
    "context" not in out.lower() or "france" in out.lower(),
    out[:120].replace("\n", " "))

# C15. a referent three turns back still resolves: the store keeps
# MAX_TURNS rows, not the last five role entries, so two unrelated
# questions between the item and "add that" do not evict it.
sc.record_turn("sess3", "add hair spray to my shopping list",
               "confirm to add it", tool="shopping", subject="hair spray")
sc.record_turn("sess3", "what day is it today", "no tool for that")
sc.record_turn("sess3", "how many meetings do I have", "nothing on record")
turns = sc.merge_turns(sc.recent_rows("sess3"), [])
out = sc.resolve_referent("add that to my shopping list too", turns)
chk("C15 referent three turns back resolves",
    out == "add hair spray to my shopping list too", out)

# C16. an ambiguous referent is not guessed: two items in the newest turn
# leave the sentence exactly as it was.
out = sc.resolve_referent("remove it",
                          [("assistant", "options:\n- milk\n- bread")])
chk("C16 ambiguous referent not guessed", out == "remove it", out)

# C16b. a pronoun in a sentence that acts on nothing is not a referent.
out = sc.resolve_referent("what day is it today", turns)
chk("C16b non-action pronoun untouched", out == "what day is it today", out)

# C18. the turn being answered is not its own referent: the harness sends the
# current user message inside `messages`, so drop_current must exclude it.
msgs = [{"role": "user", "content": "add hair spray to my shopping list"},
        {"role": "user", "content": "add that to my shopping list too"}]
kept = sc.compact_preamble(msgs, drop_current=True)
chk("C18 drop_current excludes the current turn",
    kept and kept[-1] == ("user", "add hair spray to my shopping list"),
    repr(kept))

# C19. a reference word stored in a row is never an entity: the row for
# "add that ..." records subject "that" when the engine could not name it,
# and counting it would make the newest turn ambiguous.
rows = [{"user": "add hair spray to my shopping list", "assistant": "ok",
         "subject": "hair spray"},
        {"user": "add that to my shopping list too", "assistant": "?",
         "subject": "that"}]
out = sc.resolve_referent("add that to my shopping list too", rows)
chk("C19 reference word never becomes an entity",
    out == "add hair spray to my shopping list too", out)

# C20. a reference phrase is not a subject either: "remove the meeting" names
# nothing, and storing "the meeting" made it candidate one of the ambiguity
# answer, so "the second one" resolved to the first real candidate.
chk("C20 a reference phrase is never a stored subject",
    sc.subject_from_result({"status": "abstain"}, "remove the meeting") is None,
    sc.subject_from_result({"status": "abstain"}, "remove the meeting"))

# C21. the ambiguity answer is a candidate list in display order, and an
# ordinal counts the list the person is looking at - not every candidate ever
# seen (milk came first, but the shown list starts at bread).
turns = [("user", "add milk"),
         ("user", "remove the thing"),
         ("assistant", "Which one do you mean: bread (2026-12-18); "
                       "eggs (2026-12-18)?")]
out = sc.resolve_referent("remove the second one", turns)
chk("C21 the second one counts the shown list",
    out == "remove eggs (2026-12-18)", out)

# C17. the store survives a process restart: a fresh interpreter reads the
# same JSON file from disk and resolves the same referent.
import subprocess  # noqa: E402
code = (
    "import sys; sys.path.insert(0, %r); import session_context as sc; "
    "sc.STORE = %r; "
    "t = sc.merge_turns(sc.recent_rows('sess3'), []); "
    "print(sc.resolve_referent('add that to my list too', t))"
    % (HERE, sc.STORE))
proc = subprocess.run([sys.executable, "-c", code],
                      capture_output=True, text=True, timeout=60)
chk("C17 store survives a fresh process",
    proc.stdout.strip() == "add hair spray to my list too",
    proc.stdout.strip() + proc.stderr[-120:])

# C22. the store is per workspace: the same session id in two workspaces is
# two different conversations, never one shared by both.
sc.record_turn("shared", "alice said milk", "ok", user="alice")
sc.record_turn("shared", "bob said eggs", "ok", user="bob")
rows_a = sc.recent_rows("shared", user="alice")
rows_b = sc.recent_rows("shared", user="bob")
chk("C22 one session id, two workspaces, no shared turns",
    sc.store_path("alice") != sc.store_path("bob")
    and len(rows_a) == 1 and len(rows_b) == 1
    and rows_a[0]["user"] == "alice said milk"
    and rows_b[0]["user"] == "bob said eggs",
    (rows_a, rows_b))

print()
print("session_context_test: %s (%d fail)" %
      ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(1 if fails else 0)
