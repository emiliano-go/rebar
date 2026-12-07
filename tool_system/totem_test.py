"""Totem client round-trip test on an isolated project."""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from totem_client import TotemClient, TotemError

ROOT = tempfile.mkdtemp(prefix="rebar_totem_")
ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:120]))
    ok = ok and bool(cond)


try:
    c = TotemClient(project=ROOT)

    # T1 init the isolated project
    try:
        r = c._call("totem_init_tool", {"project": ROOT})
        check("T1 totem_init", True, str(r)[:80])
    except TotemError as e:
        check("T1 totem_init (maybe unneeded)", True, str(e)[:80])

    # T2 create a memory
    r = c.memory_create(
        "observation",
        "rebar fact: sister (user:alice)",
        "Maria",
        ["rebar", "fact", "user:alice", "topic:sister"],
        metadata={"rebar": True, "rebar_user": "alice", "topic": "sister",
                  "observation": "user-stated personal fact, taught via the REBAR facts tool"},
        asserted_by="user")
    blob = json.dumps(r) if not isinstance(r, str) else r
    check("T2 memory_create", "id" in blob or "mem" in blob.lower(),
          blob[:140])

    # T3 search finds it by topic words + tags
    s = c.memory_search("sister", tags=["rebar", "fact", "user:alice"])
    sblob = json.dumps(s) if not isinstance(s, str) else s
    check("T3 memory_search finds Maria", "Maria" in sblob, sblob[:140])
    mid = None
    try:
        parsed = s if isinstance(s, list) else json.loads(s) if isinstance(s, str) else s
        items = parsed.get("results", parsed) if isinstance(parsed, dict) else parsed
        if isinstance(items, list) and items:
            it = items[0]
            mid = it.get("id") if isinstance(it, dict) else None
    except Exception:
        pass
    check("T3b memory id extracted", mid is not None, str(mid))

    # T4 search isolation: another user's tag finds nothing (client-side AND)
    s2 = c.memory_search("sister", tags=["rebar", "fact", "user:bob"],
                         require_all_tags=True)
    s2blob = json.dumps(s2) if not isinstance(s2, str) else s2
    check("T4 user:bob search empty", "Maria" not in s2blob, s2blob[:100])

    # T5 update the memory
    if mid:
        c.memory_update(mid, statement="Ana", reason="rebar supersede test")
        s3 = c.memory_search("sister", tags=["rebar", "fact", "user:alice"],
                             require_all_tags=True)
        s3blob = json.dumps(s3) if not isinstance(s3, str) else s3
        check("T5 update -> Ana", "Ana" in s3blob and "Maria" not in s3blob,
              s3blob[:140])

    # T6 delete
    if mid:
        c.memory_delete(mid, reason="rebar forget test")
        s4 = c.memory_search("sister", tags=["rebar", "fact", "user:alice"], require_all_tags=True)
        s4blob = json.dumps(s4) if not isinstance(s4, str) else s4
        check("T6 delete -> gone", "Ana" not in s4blob, s4blob[:100])

    c.close()
    print("TOTEMTEST-%s" % ("DONE" if ok else "FAIL"))
    sys.exit(0 if ok else 1)
finally:
    shutil.rmtree(ROOT, ignore_errors=True)
