"""How well the memory answers a question, as a number rather than a claim.

The plan says no retrieval-quality figure exists for REBAR's own questions. That
was true because there was no read path to measure: memory could be written,
inspected and exported, and nothing turned a question into the memories that
answer it. `_recall` is that path, and this is its figure.

Nine memories are planted through the product's own writers (facts, a purchase,
a settled label, an ingested document), then ten questions are asked whose right
answer is known in advance. Three things are measured:

  recall@1   the memory that answers it came back first
  recall@3   it came back at all
  abstention a question whose subject is not remembered returns nothing

The tenth question reaches for two memories at once ("where does my sister
work", when the employer is remembered under a different subject). It is counted
separately and is expected to fail: linking one memory to another is the typed
relations work, and a measurement that hid that would be a measurement of the
test rather than of the memory.

Run it with the interpreter the service uses, because the ingest path reaches
the engine's lexical index:

    /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python \
        tool_system/memory_recall_test.py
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
                       ("  [%s]" % str(note)[:220]) if note else ""))
    ok = ok and bool(cond)


def fixture(root):
    """One document with two sections, each holding a proposition."""
    folder = os.path.join(root, "papers")
    os.makedirs(folder)
    with open(os.path.join(folder, "car-and-tenancy.md"), "w") as fh:
        fh.write("# Car and tenancy\n\n"
                 "## Tyre pressure\n\n"
                 "The tyres take 2.1 bar cold, and 2.3 when the car is loaded.\n\n"
                 "## Notice period\n\n"
                 "Either side gives thirty days notice to end the tenancy.\n")
    return folder


# (question, expected class, a word the answering memory must contain)
SINGLE = (
    ("when did i last buy olive oil", "episodic", "olive oil"),
    ("how do i store olive oil", "procedural", "olive oil"),
    ("who is my dentist", "factual", "dentist"),
    ("what is my locker code", "factual", "locker code"),
    ("what does the manual say about tyre pressure", "documentary", "tyre"),
    ("what is the notice period in the contract", "documentary", "notice"),
    ("who is my sister", "factual", "sister"),
)

# A question that means the thing without sharing a word with it. Lexical
# retrieval cannot reach it and does not pretend to, so it is counted on its own
# until hybrid retrieval lands: a figure that quietly folded it in would report a
# recall this memory does not have.
PARAPHRASE = ("what was the last thing i bought", "olive oil")

TWO_HOP = ("where does my sister work", "crane")
ABSTAIN = "what is the capital of peru"


def answers(item, want_class, want_word):
    if item.get("class") != want_class:
        return False
    if not want_word:
        return True
    hay = ("%s %s" % (item.get("title") or "", item.get("statement") or "")).lower()
    return want_word in hay


def main():
    if shutil.which(os.environ.get("REBAR_TOTEM_CMD", "totem-mcp")) is None:
        skipped.append("recall")
        print("SKIP recall  [totem-mcp is not on PATH]")
        print("\n%d skipped" % len(skipped))
        return

    root = tempfile.mkdtemp(prefix="rebar_recall_")
    data = os.path.join(root, "data")
    store = os.path.join(root, "memory")
    os.makedirs(data)
    os.environ["REBAR_TOTEM"] = "1"
    os.environ["REBAR_TOTEM_PROJECT"] = store
    os.environ["REBAR_DATA_ROOT"] = data
    os.environ.pop("REBAR_TOTEM_EPISODIC", None)

    import rebar_api

    c = rebar_api.ctl()

    # ---- memories, written the way the product writes them ----
    for title, value in (("dentist", "Dr Alvarez, and the next visit is on the 14th"),
                         ("locker code", "4417"),
                         ("sister", "Ana"),
                         # The second hop. Nothing in this statement shares a
                         # word with the question that should reach it.
                         ("ana", "a crane operator at the docks")):
        c.do_create("facts", {"title": title, "value": value})
    c.do_create("expenses", {"item": "olive oil", "amount": 12})
    c._label_settle("olive oil", "separate")
    ing = c._docs_ingest(fixture(root))
    check("the fixtures landed as written",
          bool((ing or {}).get("memory")), ing)

    # ---- one question at a time, ranked ----
    hits_at_1 = 0
    hits_at_3 = 0
    for question, want_class, want_word in SINGLE:
        got = rebar_api._recall(question, limit=6)
        items = got.get("items") or []
        top = items[0] if items else {}
        first = answers(top, want_class, want_word)
        within = any(answers(i, want_class, want_word) for i in items[:3])
        hits_at_1 += 1 if first else 0
        hits_at_3 += 1 if within else 0
        check("recall@1 %s" % question, first,
              "%s / %s" % (top.get("class"), top.get("title")))

    total = len(SINGLE)
    print("\nrecall@1 %d/%d = %.2f" % (hits_at_1, total, hits_at_1 / float(total)))
    print("recall@3 %d/%d = %.2f" % (hits_at_3, total, hits_at_3 / float(total)))

    # Pinned to what the reranker measures today, so a change that quietly costs
    # a question fails here instead of being discovered by the person asking it.
    check("recall@1 holds at every single-hop question", hits_at_1 == total,
          "%d/%d" % (hits_at_1, total))
    check("recall@3 holds at every single-hop question", hits_at_3 == total,
          "%d/%d" % (hits_at_3, total))

    # ---- a question about something not remembered says so ----
    none = rebar_api._recall(ABSTAIN, limit=6)
    check("an unremembered subject returns nothing",
          (none.get("items") or []) == [] and none.get("answerable") is False,
          "%s / %s" % (none.get("note"), [i.get("title") for i in none.get("items") or []]))

    # ---- the measured gaps, so a future change flips a gate, not a story ----
    para = rebar_api._recall(PARAPHRASE[0], limit=6)
    reached = [i for i in (para.get("items") or [])
               if PARAPHRASE[1] in ("%s %s" % (i.get("title") or "",
                                               i.get("statement") or "")).lower()]
    print("\nparaphrase %s: reached %d of 1" % (PARAPHRASE[0], len(reached)))
    check("a paraphrased question stays out of lexical reach", reached == [],
          [i.get("title") for i in reached])

    # ---- four memory systems are all reachable from one question path ----
    seen = set()
    for question in ("when did i last buy olive oil", "who is my dentist",
                     "how do i store olive oil",
                     "what does the manual say about tyre pressure"):
        for item in (rebar_api._recall(question, limit=6).get("items") or []):
            seen.add(item.get("class"))
    check("one question path reaches all four systems",
          seen == {"factual", "episodic", "procedural", "documentary"}, sorted(seen))

    # ---- one hop: two memories, and the link rebar writes in its own fields ----
    hop = rebar_api._recall(TWO_HOP[0], limit=6)
    reached = [i for i in (hop.get("items") or [])
               if TWO_HOP[1] in ("%s %s" % (i.get("title") or "",
                                            i.get("statement") or "")).lower()]
    print("\ntwo-hop %s: reached %d of 1" % (TWO_HOP[0], len(reached)))
    for item in hop.get("items") or []:
        print("    %s %s · %s%s"
              % (item.get("score"), item.get("class"), item.get("title"),
                 ("  (%s)" % item["via"]) if item.get("via") else ""))
    check("a two-hop question reaches the second memory", len(reached) == 1,
          [i.get("title") for i in reached])
    check("the hop says which sentence led to it",
          bool(hop.get("via")) and "named in" in hop["via"][0], hop.get("via"))

    print()
    if skipped:
        print("%d skipped" % len(skipped))
    print("MEMORY-RECALL-%s" % ("OK" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
