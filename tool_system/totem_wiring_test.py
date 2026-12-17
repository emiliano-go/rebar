"""End-to-end test: the facts layer wired to dsh-totem (isolated project).

REBAR_TOTEM=1 + REBAR_TOTEM_PROJECT=<tmp> so nothing touches the real
memory store. Covers: teach mirrors, supersede mirrors, forget mirrors,
query fallback after local loss, cross-user isolation, and wiring-off.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = tempfile.mkdtemp(prefix="rebar_wire_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = ROOT

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from totem_client import TotemClient  # noqa: E402
from core_py import sqlite_store  # noqa: E402

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:120]))
    ok = ok and bool(cond)


try:
    tc = TotemClient(project=ROOT)
    tc._call("totem_init_tool", {"project": ROOT})

    alice = tool_ctl.ToolCtl(user="alice", data=ROOT)

    # W1 teach -> local record + totem mirror
    r = alice.handle("Remember that my sister is Maria")
    rec = r.get("record", {})
    check("W1 teach done", r.get("status") == "done", r.get("status"))
    check("W1 totem_id on record", bool(rec.get("totem_id")), rec.get("totem_id"))

    # W2 the memory exists in totem, tagged for alice
    hits = tc.memory_search("sister", tags=["rebar", "fact", "user:alice"],
                            require_all_tags=True)
    check("W2 totem has Maria", any("Maria" in json.dumps(h) for h in hits),
          len(hits))

    # W3 supersede mirrors through the confirm gate
    r = alice.handle("Remember that my sister is Ana")
    check("W3 re-teach pending", r.get("status") == "pending_confirm",
          r.get("status"))
    r = alice.handle("confirm")
    check("W3 confirmed", r.get("status") == "done", r.get("status"))
    hits = tc.memory_search("sister", tags=["rebar", "fact", "user:alice"],
                            require_all_tags=True)
    blob = json.dumps(hits)
    check("W3 totem updated to Ana", "Ana" in blob and "Maria" not in blob,
          blob[:100])

    # W4 local query still works (deterministic path first)
    r = alice.handle("What is my sister's name")
    vals = [x.get("value") for x in r.get("records", [])]
    check("W4 local query Ana", "Ana" in vals, str(vals)[:80])

    # W5 forget mirrors the delete
    r = alice.handle("Remove the fact about my sister")
    check("W5 remove pending", r.get("status") == "pending_confirm",
          r.get("status"))
    r = alice.handle("confirm")
    hits = tc.memory_search("sister", tags=["rebar", "fact", "user:alice"],
                            require_all_tags=True)
    check("W5 totem memory gone", not hits, len(hits))

    # W6 fallback: local record lost, totem remembers
    alice.handle("Remember that my motto is carpe diem")
    sqlite_store.save_records(alice.data, "facts", [])  # simulate local data loss
    alice2 = tool_ctl.ToolCtl(user="alice", data=ROOT)
    r = alice2.handle("What is my motto")
    recs = r.get("records", [])
    check("W6 totem fallback returns carpe diem",
          r.get("source") == "totem" and
          any(x.get("value") == "carpe diem" for x in recs),
          str(recs)[:100])

    # W7 cross-user isolation on the fallback
    bob = tool_ctl.ToolCtl(user="bob", data=ROOT)
    r = bob.handle("What is my motto")
    check("W7 bob sees nothing", r.get("status") == "abstain", r.get("status"))

    # W8 wiring off: deterministic behavior unchanged, no totem_id
    del os.environ["REBAR_TOTEM"]
    carol = tool_ctl.ToolCtl(user="carol", data=ROOT)
    r = carol.handle("Remember that my wifi is net5")
    check("W8 off: teach still works", r.get("status") == "done",
          r.get("status"))
    check("W8 off: no totem_id",
          not r.get("record", {}).get("totem_id"), "")
    os.environ["REBAR_TOTEM"] = "1"

    tc.close()
    print("TOTEMWIRE-%s" % ("DONE" if ok else "FAIL"))
    sys.exit(0 if ok else 1)
finally:
    shutil.rmtree(ROOT, ignore_errors=True)
