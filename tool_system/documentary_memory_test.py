"""Documentary memory: an ingested document keeps its sections and anchors.

Finding 2D asks documentary memory to preserve the structure a document
declared, so a section is the unit a person quotes and the unit an answer can
point at. This drives a real ingest through ToolCtl against a throwaway data
root and store, then reads the sections back the way the model would: by
searching for a phrase that only appears in one of them.

The ingest path needs numpy and scikit-learn through the engine's lexical
index, so run it with the same interpreter the service uses:

    /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python \
        tool_system/documentary_memory_test.py

Without a reachable totem-mcp server the checks report SKIP rather than pass.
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


def check(name, cond, note=""):
    global ok
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:200]) if note else ""))
    ok = ok and bool(cond)


def skip(name, why):
    skipped.append(name)
    print("SKIP %s  [%s]" % (name, why))


def fixture(root):
    """One markdown file with two sections, one text file with none."""
    folder = os.path.join(root, "papers")
    os.makedirs(folder)
    with open(os.path.join(folder, "notes.md"), "w") as fh:
        fh.write("# Harbour notes\n\nThe harbour wall was rebuilt in 1998 and "
                 "the crane was retired the same spring.\n\n"
                 "## Tides\n\nThe tidal range at the wall is eleven feet, and "
                 "the gate closes whenever the range exceeds nine.\n")
    with open(os.path.join(folder, "plain.txt"), "w") as fh:
        fh.write("The ledger is kept in the second drawer and reconciled on "
                 "the first Monday of every month.\n")
    return folder


def main():
    if shutil.which(os.environ.get("REBAR_TOTEM_CMD", "totem-mcp")) is None:
        skip("documentary", "totem-mcp is not on PATH")
        print("\n%d skipped" % len(skipped))
        return

    root = tempfile.mkdtemp(prefix="rebar_doc_")
    data = os.path.join(root, "data")
    store = os.path.join(root, "memory")
    os.makedirs(data)
    os.environ["REBAR_TOTEM"] = "1"
    os.environ["REBAR_TOTEM_PROJECT"] = store
    os.environ.pop("REBAR_TOTEM_EPISODIC", None)

    from rebartools import tool_ctl

    ctl = tool_ctl.ToolCtl(user="probe", data=data)
    folder = fixture(root)

    r = ctl._docs_ingest(folder)
    mem = r.get("memory") or {}
    check("the ingest reports what it remembered", bool(mem), r)
    check("one memory per declared section",
          mem.get("written", 0) >= 3, mem)

    db = os.path.join(store, ".totem", "totem.db")
    check("the store exists where the memory lives", os.path.exists(db), db)

    import totem_client
    client = totem_client.TotemClient(project=store)
    items = client.memory_search("documentary", tags=["memory:documentary"],
                                 limit=50, require_all_tags=True)
    check("the sections are in the memory store", len(items) >= 3,
          [i.get("title") for i in items])

    # the read a person's question would produce: one phrase, ranked first
    hit = client.memory_search("tidal range eleven feet",
                               tags=["memory:documentary"], limit=5,
                               require_all_tags=True)
    check("a phrase from one section ranks that section first",
          bool(hit) and "Tides" in (hit[0].get("title") or ""),
          [i.get("title") for i in hit])
    if hit:
        item = hit[0]
        meta = item.get("metadata") or {}
        check("the memory names the file it came from",
              meta.get("file") == "notes.md", meta)
        check("the memory names the section path it came from",
              str(meta.get("section") or "").lower().endswith("tides"), meta)
        anchor = meta.get("anchor")
        check("the memory keeps the byte range it was read from",
              isinstance(anchor, list) and len(anchor) == 2
              and anchor[1] > anchor[0], anchor)
        check("the memory is attributed to the run",
              item.get("assertedBy") == "runtime", item.get("assertedBy"))
        check("the memory is dated", bool(item.get("validFrom")),
              item.get("validFrom"))
        statement = str(item.get("statement") or "")
        check("the statement is one line of prose, not the source's markup",
              "\n" not in statement and "#" not in statement,
              statement[:120])
        check("the statement carries the section's own words",
              "eleven feet" in statement, statement[:120])

    # a file with no heading stays one memory with an empty section, because an
    # invented heading is a citation nobody wrote
    plain = [i for i in items
             if (i.get("metadata") or {}).get("file") == "plain.txt"]
    check("a file without headings is still remembered", len(plain) == 1,
          [i.get("title") for i in plain])
    if plain:
        check("a file without headings gets no invented section",
              not (plain[0].get("metadata") or {}).get("section"),
              plain[0].get("metadata"))

    again = ctl._docs_ingest(folder)
    check("re-ingesting an unchanged folder writes nothing new",
          (again.get("memory") or {}).get("written", -1) == 0,
          again.get("memory"))

    shutil.rmtree(root, ignore_errors=True)


main()
print("\n%s" % ("PASS" if ok and not skipped else ("SKIP" if skipped else
                                                 "FAIL")))
sys.exit(0 if ok else 1)
