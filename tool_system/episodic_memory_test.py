"""Episodic memory: every mutation leaves one recallable event.

Finding 2A claims the journal is memory and not only a file. Each create, edit
and delete must reach the store as one event that names the tool, the record
and the moment, tagged so it can be recalled without scanning every archive.

The whole test runs against a throwaway store and data root, so it can run
anywhere and leaves nothing behind. Without a reachable totem-mcp server the
checks report SKIP rather than pass, because a skip is not evidence.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar-mcp")

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:160]) if note else ""))
    ok = ok and bool(cond)


def main():
    root = tempfile.mkdtemp(prefix="rebar_episodic_")
    data = os.path.join(root, "data")
    store = os.path.join(root, "memory")
    os.makedirs(data)
    os.environ["REBAR_TOTEM"] = "1"
    os.environ["REBAR_TOTEM_PROJECT"] = store
    os.environ.pop("REBAR_TOTEM_EPISODIC", None)

    import totem_client
    from rebartools import tool_ctl
    if not totem_client.shared_client():
        print("SKIP no totem-mcp here, so no event could be written")
        return

    ctl = tool_ctl.ToolCtl(user="probe", data=data)

    rec = ctl.do_create("shopping", {"item": "cable", "qty": 2})
    check("a create answers with the record", bool(rec and rec.get("id")),
          rec.get("id") if isinstance(rec, dict) else rec)
    rid = rec["id"]
    ctl.do_delete("shopping", rec)

    c = totem_client.TotemClient(project=store)
    tagged = c.memory_search("shopping", tags=["rebar", "memory:episodic"],
                             limit=20, require_all_tags=True)
    actions = sorted(str(it.get("metadata", {}).get("action"))
                     for it in tagged
                     if str(it.get("metadata", {}).get("tool")) == "shopping")
    check("the create and the delete are both events",
          actions == ["create", "delete"], actions)
    check("every event carries the owner tag",
          all("user:probe" in (it.get("tags") or []) for it in tagged),
          [it.get("tags") for it in tagged][:2])
    said = [it.get("statement", "") for it in tagged]
    check("the statement names the record a person would recognise",
          any("cable" in s for s in said), said[:1])
    check("the statement is attributed to the run, not the person",
          all(it.get("assertedBy") == "runtime" for it in tagged),
          [it.get("assertedBy") for it in tagged][:2])
    # Temporal memory needs the moment the event happened, not the moment the
    # memory was written, or an old event answers as if it were new.
    dated = [it for it in tagged if it.get("validFrom")]
    check("every event carries the moment it happened",
          len(dated) == len(tagged), [it.get("validFrom") for it in tagged])

    # A tool that mirrors its records directly must not also emit an event:
    # the record is in the store and the event would be a second copy.
    ctl.do_create("facts", {"title": "probe fact", "value": "one"})
    dupes = c.memory_search("facts", tags=["rebar", "memory:episodic"],
                            limit=20, require_all_tags=True)
    check("a directly mirrored tool does not double write",
          [it for it in dupes if "tool:facts" in (it.get("tags") or [])] == [],
          [it.get("title") for it in dupes])

    check("the events landed in the throwaway store",
          os.path.exists(os.path.join(store, ".totem", "totem.db")))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        print("EPISODIC-DONE" if ok else "EPISODIC-FAILED")
    sys.exit(0 if ok else 1)
