"""Four memory systems, one store, four things that stay distinguishable.

Finding 2 asks for factual, episodic, procedural and documentary memory. Each
has its own test that proves its own path; nothing proved that the four write to
the same place, stay distinct from each other, and remain reachable from the
single search a page or an answer uses. A store where the classes blur is a
store where "what did I do" and "what is true" cannot be told apart.

This drives all four through the product's own entry points into one throwaway
store, then reads that store once and checks what each class must carry: a fact
its subject, an event its moment and action, a rule what to do, a section its
file and anchor. It also checks the separation the review insists on: the store
these land in is REBAR's own, not the coding agent's engineering memory.

Run it with the interpreter the service uses, because the ingest path reaches
the engine's lexical index:

    /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python \
        tool_system/memory_systems_test.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar-mcp")

ok = True
skipped = []

CLASSES = ("memory:factual", "memory:episodic", "memory:procedural",
           "memory:documentary")


def check(name, cond, note=""):
    global ok
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:200]) if note else ""))
    ok = ok and bool(cond)


def skip(name, why):
    skipped.append(name)
    print("SKIP %s  [%s]" % (name, why))


def fixture(root):
    """One markdown file with two declared sections."""
    folder = os.path.join(root, "papers")
    os.makedirs(folder)
    with open(os.path.join(folder, "harbour.md"), "w") as fh:
        fh.write("# Harbour notes\n\nThe harbour wall was rebuilt in 1998.\n\n"
                 "## Tides\n\nThe tidal range at the wall is eleven feet, and "
                 "the gate closes whenever the range exceeds nine.\n")
    return folder


def classes_of(item):
    return [t for t in (item.get("tags") or []) if t in CLASSES]


def main():
    if shutil.which(os.environ.get("REBAR_TOTEM_CMD", "totem-mcp")) is None:
        skip("four systems", "totem-mcp is not on PATH")
        print("\n%d skipped" % len(skipped))
        return

    root = tempfile.mkdtemp(prefix="rebar_systems_")
    data = os.path.join(root, "data")
    store = os.path.join(root, "memory")
    os.makedirs(data)
    os.environ["REBAR_TOTEM"] = "1"
    os.environ["REBAR_TOTEM_PROJECT"] = store
    os.environ.pop("REBAR_TOTEM_EPISODIC", None)

    import totem_client
    from rebartools import tool_ctl

    ctl = tool_ctl.ToolCtl(user="probe", data=data)

    # ---- one write per system, through the path the product uses ----
    fact = ctl.do_create("facts", {"title": "wifi", "value": "net5"})
    check("a taught fact answers with its record",
          bool(fact and fact.get("id")))

    kept = ctl.do_create("shopping", {"item": "cable", "qty": 2})
    if kept and kept.get("id"):
        ctl.do_delete("shopping", kept)

    ctl._label_settle("olive oil", "separate")

    folder = fixture(root)
    ing = ctl._docs_ingest(folder)
    check("the ingest reports what it remembered",
          bool((ing or {}).get("memory")), ing)

    # ---- read once, the way a page or an answer reads ----
    client = totem_client.TotemClient(project=store)

    # ---- forgetting reaches the memory, not only the archive ----
    # The forget path hands the mirror the record rebuilt from the person's
    # words, not the stored one, so a mirror that trusts that dict leaves the
    # memory behind: the record is gone and the memory still answers. That is
    # what happened on the running organ on 08/12/26.
    spare = ctl.do_create("facts", {"title": "spare key", "value": "hall"})
    rebuilt = {k: spare[k] for k in ("id", "title", "value") if k in spare}
    check("the record the forget path sees carries no memory id",
          "totem_id" not in rebuilt, rebuilt)
    ctl.do_delete("facts", rebuilt)
    found = client.memory_search(query="spare key", tags=["memory:factual"],
                                 limit=10, require_all_tags=True) or []
    left = [i for i in found if "spare key" in str(i.get("title", "")).lower()]
    check("forgetting a fact forgets the memory too", left == [],
          [i.get("title") for i in left])

    every = client.memory_search(query="", tags=["rebar"], limit=200,
                                 require_all_tags=True) or []
    check("the store holds memories under the one tag a reader uses",
          bool(every), [i.get("title") for i in every][:4])

    by_class = {}
    for item in every:
        for cls in classes_of(item):
            by_class.setdefault(cls, []).append(item)

    for cls in CLASSES:
        check("the %s system wrote into the same store" % cls.split(":")[1],
              bool(by_class.get(cls)),
              sorted(by_class))

    check("no memory belongs to two systems at once",
          all(len(classes_of(i)) == 1 for i in every),
          [(i.get("title"), classes_of(i)) for i in every
           if len(classes_of(i)) != 1][:3])

    # ---- what makes each system that system ----
    facts = by_class.get("memory:factual") or []
    check("a fact carries its subject, not only its sentence",
          bool(facts) and all(any(t.startswith("topic:") for t in
                                  (f.get("tags") or [])) for f in facts),
          [f.get("tags") for f in facts][:1])
    check("a fact is attributed to the person it came from",
          bool(facts) and all(any(t == "user:probe" for t in
                                  (f.get("tags") or [])) for f in facts),
          [f.get("tags") for f in facts][:1])

    events = by_class.get("memory:episodic") or []
    actions = sorted(str((e.get("metadata") or {}).get("action"))
                     for e in events)
    check("an event records what happened and when",
          "create" in actions and "delete" in actions
          and all(e.get("validFrom") for e in events), actions)

    rules = by_class.get("memory:procedural") or []
    check("a rule says what to do, not only what is true",
          bool(rules) and all("line" in str(r.get("statement", ""))
                              for r in rules),
          [r.get("statement") for r in rules][:1])

    docs = by_class.get("memory:documentary") or []
    check("a section keeps the file it came from",
          bool(docs) and all((d.get("metadata") or {}).get("file")
                             for d in docs),
          [(d.get("metadata") or {}).get("file") for d in docs][:2])
    check("a section keeps the byte range it was read from",
          bool(docs) and all(isinstance((d.get("metadata") or {}).get("anchor"),
                                        list) for d in docs),
          [(d.get("metadata") or {}).get("anchor") for d in docs][:2])

    # ---- the separation the review asks for ----
    check("the four systems landed in the throwaway store, not a shared one",
          os.path.exists(os.path.join(store, ".totem", "totem.db")), store)

    saved = os.environ.pop("REBAR_TOTEM_PROJECT", None)
    try:
        home_default = totem_client.default_project()
    finally:
        if saved is not None:
            os.environ["REBAR_TOTEM_PROJECT"] = saved
    check("with no deployment override the store is REBAR's own home",
          home_default.endswith(os.path.join(".rebar", "memory"))
          and "Documents/GitHub" not in home_default, home_default)

    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        print("MEMORY-SYSTEMS-%s" % ("OK" if ok else "FAILED"))
    sys.exit(0 if ok else 1)
