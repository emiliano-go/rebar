"""The moment check: did a candidate win where you reacted.

Doctrine under test:
- a moment is a request with a hard outcome recorded beside it, and a row
  without both is not measurable rather than guessed at
- the selection is ordered and capped, so the same journal scores the same
  moments in the same order for anybody who runs it
- landing on the recorded decision is a win where the record says that landing
  was right, and a loss where the record says it was wrong and it repeats it
- under five measured moments the check refuses, because a gate that decides on
  three moments is not a gate
- the comparison is coarse on purpose: id and timestamps are not decisions
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    sys.path.insert(0, _p)

# The moment engine lives in rebar-mcp now (the tool layer moved there); this
# checkout only holds the client. The suite runs against the in-process engine
# when the sibling is importable and says SKIP otherwise - "the model is not
# installed here" is not a code failure.
try:
    from rebar_mcp_server import testing
except Exception as _exc:                # noqa: BLE001 - any import failure
    print("SKIP check_test needs the rebar-mcp engine: %s" % _exc)
    sys.exit(0)

# Routing needs the Rust fastpath; use the checkout's build when it has one.
_FASTPATH = os.environ.get("REBAR_FASTPATH_LIB") or os.path.join(
    REPO, "core-rs", "target", "release", "librebar_core.so")
if os.path.exists(_FASTPATH):
    os.environ.setdefault("REBAR_FASTPATH_LIB", _FASTPATH)

ROOT = tempfile.mkdtemp(prefix="rebar_check_")
os.environ["REBAR_TOTEM"] = "0"
os.environ.pop("REBAR_CAPTURE", None)
os.environ.pop("REBAR_DECODER", None)

fails = 0


def check(name, ok, detail=""):
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       ("  got: " + detail) if (detail and not ok) else ""))
    return 0 if ok else 1


def ctl():
    return testing.engine_ctl(user="default", data=ROOT)


def fake(mapping):
    return lambda t: mapping.get(t)


K = ("shopping", "create", (("item", "milk"),))

# O1 of the set: the selection is ordered, capped per request, and skips rows
# that cannot be measured
c = ctl()
rows = [
    {"ts": 3.0, "text": "add milk", "proposal": "add milk",
     "verdict": "accepted"},
    {"ts": 1.0, "text": "add eggs", "proposal": "add eggs",
     "verdict": "accepted"},
    {"ts": 2.0, "text": "add milk", "proposal": "add milk",
     "verdict": "accepted"},
    {"ts": 4.0, "text": "add milk", "proposal": "add milk",
     "verdict": "accepted"},
    {"ts": 5.0, "text": "add milk", "proposal": "add milk",
     "verdict": "accepted"},
    {"ts": 6.0, "text": "add bread", "verdict": "accepted"},
    {"ts": 7.0, "text": "add tea", "proposal": "add tea",
     "verdict": "no_proposal"},
]
m2 = c.moment_set(rows=rows, per_text=2)
texts = [m["text"] for m in m2]
fails += check(
    "C1 the moment set is ordered, capped and only measurable rows",
    texts == ["add eggs", "add milk", "add milk"]
    and len(c.moment_set(rows=rows, limit=2)) == 2
    and [m["text"] for m in c.moment_set(rows=rows, limit=2)]
    == ["add eggs", "add milk"],
    str(texts))

# C2: an accepted row is a win when the candidate lands on the recorded
# decision, and a loss when it does something else
win = c.moment_score(
    [{"text": "add milk", "proposal": "add milk please",
      "verdict": "accepted"}],
    fake({"add milk": K, "add milk please": K}))
loss = c.moment_score(
    [{"text": "add milk", "proposal": "add milk please",
      "verdict": "accepted"}],
    fake({"add milk": ("abstain", "no_subject"), "add milk please": K}))
fails += check("C2 an accepted row scores agreement as a win",
               win["wins"] == 1 and win["losses"] == 0
               and loss["wins"] == 0 and loss["losses"] == 1,
               str([win["wins"], win["losses"], loss["wins"],
                    loss["losses"]]))

# C3: a refused row inverts. Repeating the refused decision is a loss, and
# doing something else, including abstaining, is a win
repeat = c.moment_score(
    [{"text": "add olive coil", "proposal": "add oil",
      "verdict": "copy_rejected"}],
    fake({"add olive coil": K, "add oil": K}))
better = c.moment_score(
    [{"text": "add olive coil", "proposal": "add oil",
      "verdict": "copy_rejected"}],
    fake({"add olive coil": ("abstain", "no_subject"), "add oil": K}))
fails += check("C3 a refused row scores repeating it as a loss",
               repeat["losses"] == 1 and repeat["wins"] == 0
               and better["wins"] == 1 and better["losses"] == 0,
               str([repeat["wins"], repeat["losses"], better["wins"],
                    better["losses"]]))

# C4: the floor and the verdict. Under five measured moments it refuses; five
# with a majority of wins serves; five split the other way holds
def accepted(n_agree, n_disagree):
    out = []
    for i in range(n_agree):
        out.append({"text": "q%d" % i, "proposal": "p%d" % i,
                    "verdict": "accepted"})
    for i in range(n_disagree):
        j = n_agree + i
        out.append({"text": "q%d" % j, "proposal": "p%d" % j,
                    "verdict": "accepted"})
    return out


agree_map = {}
for i in range(4):
    agree_map["q%d" % i] = K
    agree_map["p%d" % i] = K
four = c.moment_score(accepted(4, 0), fake(agree_map))
five_map = dict(agree_map)
five_map["q4"] = ("abstain", "no_tool")
five_map["p4"] = K
five = c.moment_score(accepted(4, 1), fake(five_map))
bad_map = {}
for i in range(2):
    bad_map["q%d" % i] = K
    bad_map["p%d" % i] = K
for i in range(2, 5):
    bad_map["q%d" % i] = ("abstain", "no_tool")
    bad_map["p%d" % i] = K
worst = c.moment_score(accepted(2, 3), fake(bad_map))
fails += check(
    "C4 the check refuses under five moments and decides above it",
    four["decision"] == "refuse" and four["measured"] == 4
    and five["decision"] == "serve" and five["wins"] == 4
    and worst["decision"] == "hold",
    str([four["decision"], four["measured"], five["decision"],
         five["wins"], worst["decision"]]))

# C5: the fingerprint is coarse. A written id does not make two identical
# decisions different, and an abstain keeps its reason
a = testing.engine.ToolCtl.decision_key(
    {"status": "done", "tool": "shopping", "action": "create",
     "record": {"item": "milk", "id": 3, "ts": 1.5,
                "valid_from": "2026-01-01T00:00:00"}})
b = testing.engine.ToolCtl.decision_key(
    {"status": "done", "tool": "shopping", "action": "create",
     "record": {"item": "milk", "id": 44, "ts": 9.9,
                "valid_from": "2026-12-19T00:00:00"}})
c1 = testing.engine.ToolCtl.decision_key({"status": "abstain", "reason": "no_tool"})
c2 = testing.engine.ToolCtl.decision_key({"status": "abstain",
                                    "reason": "ambiguous"})
fails += check(
    "C5 the decision key ignores ids and keeps abstain reasons",
    a == b and a == ("shopping", "create", (("item", "milk"),))
    and c1 != c2 and c1 == ("abstain", "no_tool"),
    str([a, b, c1, c2]))

print("%d FAIL" % fails)
sys.exit(1 if fails else 0)
