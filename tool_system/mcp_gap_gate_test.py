"""Routing gates: a weak shortlist winner is not offered, a required argument
with no value is never sent, and an English verb is not a SQL statement."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_FASTPATH_LIB", os.path.join(
    HERE, "..", "core-rs", "target", "release", "librebar_core.so"))

from rebartools.tool_ctl import ToolCtl  # noqa: E402
import importlib  # noqa: E402
host = importlib.import_module("_mcp_client.host")
turn_mod = importlib.import_module("_mcp_client.turn")  # the package also
# exports a function named turn, so the module is fetched explicitly
from _mcp_client.binding import _sql_span  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def fn(name, desc, props=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props or {}}}}


MATH_ONLY = [fn("math_ladder", "Prove a math statement with the Lean proof search ladder.",
                {"statement": {"type": "string",
                               "description": "the math statement to prove"}},
                ["statement"])]
NOTES = [fn("notes_read", "Read one saved note by id.", {"id": {"type": "string"}}, ["id"]),
         fn("contacts_update", "Update a saved contact record.",
            {"name": {"type": "string"}, "contact_id": {"type": "string"}},
            ["contact_id"])]


def fresh():
    ctl = ToolCtl(user="gap-gate-test", data=tempfile.mkdtemp(prefix="gap_gate_"))
    ctl.route = lambda text: None
    return ctl


def names(out):
    return [c["function"]["name"] for c in (out or {}).get("tool_calls") or []]


def main():
    print("weak winner and English verbs")
    out = turn_mod.turn(fresh(), "delete the record 4417", MATH_ONLY, [])
    gate("'delete the record 4417' is not offered to math_ladder",
         out is None or not names(out), out)
    out = turn_mod.turn(fresh(), "delete contact 'Ana Lopes' from my records", MATH_ONLY, [])
    gate("'delete contact ...' is not offered to math_ladder",
         out is None or not names(out), out)
    gate("SQL span needs SQL structure, not a leading verb",
         _sql_span("delete the record 4417") is None)
    gate("SQL span keeps a real statement whole",
         _sql_span("run delete from notes where id = 4417") == "delete from notes where id = 4417")

    print("required argument with no value is never sent")
    real_bind = host._bind_call

    def no_value(ctl, text, f, messages):
        # binder reports the required value as absent but a later step leaves
        # it None in the args
        return {"statement": None}, [], {}, []

    turn_mod._bind_call = no_value
    try:
        out = turn_mod.turn(fresh(), "prove the statement about primes", MATH_ONLY, [])
    finally:
        turn_mod._bind_call = real_bind
    gate("None required value refuses the call",
         out is not None and not names(out), out)
    gate("refusal names the argument, not a silent drop",
         out is not None and "statement" in (out.get("trace") or ""), out)

    print("stale diagnostic does not claim narrowing")

    def stale(ctl, text, f, messages):
        return ({"id": "4417"}, [], {"id": "user_text"},
                [{"argument": "id", "value": None, "why": "no value found"}])

    turn_mod._bind_call = stale
    try:
        out = turn_mod.turn(fresh(), "read note 4417", NOTES, [])
    finally:
        turn_mod._bind_call = real_bind
    gate("bound argument with a stale diagnostic is sent",
         names(out) == ["notes_read"], out)
    gate("trace does not say the call goes out narrower",
         "could not be passed on" not in (out or {}).get("trace", ""), out)

    print()
    if FAILS:
        print("FAILED: %d" % len(FAILS))
        sys.exit(1)
    print("all gap gate checks passed")


if __name__ == "__main__":
    main()
