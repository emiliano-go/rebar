"""Rolling claim summary suite: what the twenty-turn window evicts is not lost.

Goal: a fact said once survives eviction with a citation, and the ordinary
reason-context path can still read it later.

Design facts this suite pins down:
- `record_turn` distills cue-bearing sentences of evicted rows into the
  session's rolling summary: verbatim substrings only, capped by count and
  characters, one entry per claim with bounded citations.
- A citation names the turn index, its timestamp, the field and the exact
  quote; a repeated claim adds a citation instead of a duplicate line.
- Secrets are never summarized, and a summary is owner-scoped like the rows.
- `reason_context._session_items` turns summaries into ordinary items, so a
  fact from turn 1 is still selectable after 100 turns; other users' values
  never appear.
- The log is idempotent (repeated reads and duplicate turns), bounded, and
  reset with `clear_session`. A legacy store without the reserved key loads
  and keeps working; summaries are pruned with their session, never as one.

Exit 0 = every summary behaviour holds.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_IMPRINT"] = "0"

import session_context as sc  # noqa: E402

SCRATCH = os.path.join(tempfile.gettempdir(), "rebar_suites",
                       "session_claim_summary")
shutil.rmtree(SCRATCH, ignore_errors=True)
os.makedirs(SCRATCH)
sc.STORE = os.path.join(SCRATCH, "session.json")
os.environ["REBAR_SESSION_STORE"] = sc.STORE

fails = 0
checks = 0


def chk(name, cond, detail=""):
    global fails, checks
    checks += 1
    print("%-4s %-58s %-4s %s" % ("M%d" % checks, name,
                                "ok" if cond else "FAIL", detail))
    if not cond:
        fails += 1


def fresh(name):
    path = os.path.join(SCRATCH, name, "session.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc.STORE = path
    return path


def write(sid, said, user=None, ts=None, assistant="ok"):
    sc.record_turn(sid, said, assistant, user=user,
                   ts=1.7e9 + ts if ts is not None else None)


# M1. eviction creates claims with a citation (turn, timestamp, quote)
path = fresh("m1")
originals = {}
for turn in range(1, 31):
    said = {1: "remember my wifi network is net9",
            2: "we decided to use postgres for the ledger",
            3: "I prefer dark mode for the editor"}.get(
                turn, "add item%d to my list" % turn)
    originals[turn] = said
    write("s1", said, ts=turn)
entries = sc.summary_entries("s1")
chk("M1 eviction keeps 3 claims from 10 evicted turns",
    len(entries) == 3, repr([e["claim"] for e in entries]))
chk("M1 every claim cites its turn, ts, field and quote",
    all(e["cites"] and e["cites"][0]["turn"] == e["turn"]
        and e["cites"][0]["ts"] == 1.7e9 + e["turn"]
        and e["cites"][0]["field"] == "user"
        and e["cites"][0]["quote"] == e["claim"] for e in entries),
    repr(entries[0] if entries else None))
chk("M1 kinds are decision/preference/fact",
    {e["kind"] for e in entries} == {"fact", "decision", "preference"},
    repr([e["kind"] for e in entries]))
chk("M1 the store keeps a reserved summaries key, not a session row",
    isinstance(json.load(open(path)).get(sc.SUMMARY_KEY), dict), "")

# M2. nothing fabricated: every claim is a verbatim substring of its source
chk("M2 every claim is a substring of the turn it cites",
    all(e["claim"] in originals[e["turn"]]
        for e in entries for _c in e["cites"]), "")

# M3. rolling caps hold under pressure
path = fresh("m3")
for turn in range(1, 260):
    write("s3", "we decided option %d for the plan" % turn, ts=turn)
entries = sc.summary_entries("s3")
cost = sum(len(e["claim"]) + 24 * len(e["cites"]) for e in entries)
chk("M3 count cap holds", len(entries) <= sc.MAX_SUMMARY_ENTRIES,
    "%d entries" % len(entries))
chk("M3 character cap holds", cost <= sc.MAX_SUMMARY_CHARS,
    "%d chars" % cost)

# M4. a repeated claim cites again instead of duplicating
path = fresh("m4")
for turn in range(1, 31):
    said = "remember the deploy window is Thursday" if turn in (1, 2) \
        else "filler %d" % turn
    write("s4", said, ts=turn)
entries = sc.summary_entries("s4")
chk("M4 repeated claim is one entry with two citations",
    len(entries) == 1 and len(entries[0]["cites"]) == 2,
    repr(entries))

# M5. secrets are never distilled
path = fresh("m5")
for turn in range(1, 31):
    said = "remember my password is hunter2" if turn == 1 else "filler %d" % turn
    write("s5", said, ts=turn)
chk("M5 a secret is not summarized",
    not any("hunter2" in e["claim"] for e in sc.summary_entries("s5")), "")

# M6. idempotent: a second read, a reload and a duplicate turn are stable
path = fresh("m6")
for turn in range(1, 31):
    write("s6", "I prefer metric units" if turn == 1 else "filler %d" % turn,
          ts=turn)
first = sc.summary_entries("s6")
second = sc.summary_entries("s6")
reloaded = sc.summary_entries("s6")
chk("M6 repeated reads are identical",
    first == second == reloaded and len(first) == 1, repr(first))
write("s6", "I prefer metric units", ts=31)
for turn in range(32, 52):
    write("s6", "filler %d" % turn, ts=turn)
after = sc.summary_entries("s6")
chk("M6 a duplicate turn adds a citation, not a line",
    len(after) == 1 and len(after[0]["cites"]) == 2, repr(after))

# M7. owner isolation: same session id, two workspaces, separate claims
path = fresh("m7")
for turn in range(1, 31):
    write("shared", "remember my wifi network is net9" if turn == 1
          else "alice filler %d" % turn, user="alice", ts=turn)
    write("shared", "remember my wifi network is net5" if turn == 1
          else "bob filler %d" % turn, user="bob", ts=turn)
a = sc.summary_entries("shared", user="alice")
b = sc.summary_entries("shared", user="bob")
chk("M7 each owner reads only their claims",
    any("net9" in e["claim"] for e in a)
    and not any("net5" in e["claim"] for e in a)
    and any("net5" in e["claim"] for e in b)
    and not any("net9" in e["claim"] for e in b), (a, b))
chk("M7 summaries_by_session is owner-scoped",
    "shared" in sc.summaries_by_session("alice")
    and all("net5" not in e["claim"]
            for e in sc.summaries_by_session("alice")["shared"]), "")

# M8. reset: clear_session forgets rows and claims
sc.clear_session("shared", user="alice")
chk("M8 clear_session drops rows and summary",
    sc.summary_entries("shared", user="alice") == []
    and sc.recent_rows("shared", user="alice") == [], "")

# M9. old store compatibility: no reserved key, rows without seq
path = fresh("m9")
legacy = {"default\x1fsold": [
    {"user": "remember my wifi network is net7", "assistant": "ok",
     "ts": 100.0, "owner": "default"}]}
with open(path, "w") as f:
    json.dump(legacy, f)
chk("M9 a legacy store reads as no summaries",
    sc.summary_entries("sold") == [], "")
for turn in range(1, 31):
    write("snew", "remember my wifi network is net8" if turn == 1
          else "filler %d" % turn, ts=turn)
chk("M9 a legacy store still records and summarizes",
    any("net8" in e["claim"]
        for e in sc.summary_entries("snew")), "")
data = {"_summaries": {"k": {"entries": [{"claim": "x"}]}},
        "s1": [{"ts": 1}], "s2": [{"ts": 2}], "s3": [{"ts": 3}]}
real_cap = sc.max_sessions
sc.max_sessions = lambda: 1
try:
    sc._prune_sessions(data)
finally:
    sc.max_sessions = real_cap
chk("M9 session pruning never counts or drops the summary bucket",
    sc.SUMMARY_KEY in data and len([k for k in data
                                   if isinstance(data[k], list)]) == 1,
    repr(list(data)))

# M10. a lowered MAX_TURNS evicts (and summarizes) immediately
path = fresh("m10")
base = sc.MAX_TURNS
sc.MAX_TURNS = 5
try:
    for turn in range(1, 9):
        write("s10", "we decided turn %d" % turn, ts=turn)
finally:
    sc.MAX_TURNS = base
chk("M10 a lowered turn cap summarizes the extra rows",
    len(sc.recent_rows("s10")) == 5
    and len(sc.summary_entries("s10")) == 3,
    (len(sc.recent_rows("s10")), len(sc.summary_entries("s10"))))

# M11. 100 turns: recall through the real reason-context path
try:
    from core_py import reason_context as rc
except Exception as exc:  # pragma: no cover - the suite needs core_py
    print("reason_context unavailable:", exc)
    sys.exit(2)
path = fresh("m11")
for turn in range(1, 101):
    said = {1: "remember my wifi network is net9",
            2: "we decided to use postgres for the ledger"}.get(
                turn, "open note %d and read it" % turn)
    write("long", said, user="alice", ts=turn)
items = rc._session_items("long", "alice")
env = rc.select("what is my wifi network", items, user="alice")
found = rc.answer("what is my wifi network", env)
chk("M11 a turn-1 fact is still selected after 100 turns",
    any("net9" in it.text or "net9" in str(it.value)
        for it in env.items), repr([it.source_id for it in env.items]))
chk("M11 and it answers", "net9" in (found.get("answer") or ""),
    repr(found))
env = rc.select("which wifi network am I on", items, user="alice")
chk("M11 a paraphrase of the same fact still selects it",
    any("net9" in it.text or "net9" in str(it.value)
        for it in env.items), repr([it.source_id for it in env.items]))
env = rc.select("what is my passport number", items, user="alice")
chk("M11 a never-stated fact abstains",
    rc.answer("what is my passport number", env).get("answer") is None,
    repr(rc.answer("what is my passport number", env)))
summary_items = [it for it in items if it.meta.get("summary")]
chk("M11 summary items carry their citations",
    summary_items and all(it.meta.get("cites") for it in summary_items),
    repr(summary_items[0].meta if summary_items else None))
bob_items = rc._session_items("long", "bob")
chk("M11 another user gets no alice summaries",
    not any("net9" in it.text for it in bob_items), "")

# M12. determinism: two stores built from the same turns are identical
def build(name):
    fresh(name)
    for turn in range(1, 31):
        said = {1: "remember my wifi network is net9",
                2: "we decided to use postgres"}.get(turn, "filler %d" % turn)
        write("d", said, ts=turn)
    return sc.summary_entries("d")


chk("M12 the same turns produce the same summary", build("d1") == build("d2"),
    "")

print()
print("session_claim_summary_test: %s (%d fail)"
      % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(1 if fails else 0)
