"""Memory imprint: what a conversation or document leaves behind, and what it must not.

The four memory systems each prove their own write path. This suite proves the
distillation path between them and a person's words: a claim said once becomes a
durable entry with provenance, a correction supersedes without erasing, two
undated answers stay a conflict instead of a guess, one owner never reads
another's rows, decay forgets what stopped mattering while a pinned fact
survives, and a credential is never written - the canary is absent from the
store file, not merely absent from an answer.

It also drives the two integrations: a recorded session turn imprints, and the
reasoning-context collector reads imprints back and answers from them.

Run it with any interpreter that can see the checkout (no model, no totem):

    python tool_system/memory_imprint_test.py
"""
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

SCRATCH = tempfile.mkdtemp(prefix="rebar_imprint_test_")

from core_py import memory_imprint as mi  # noqa: E402
os.environ[mi.ENV] = "1"
os.environ[mi.STORE_ENV] = os.path.join(SCRATCH, "imprint.json")
os.environ["REBAR_TOTEM"] = "0"

from core_py import reason_context as rc  # noqa: E402
import session_context as sc  # noqa: E402

sc.STORE = os.path.join(SCRATCH, "session.json")

ok = True
checks = 0


def check(name, cond, note=""):
    global ok, checks
    checks += 1
    ok = ok and bool(cond)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:180]) if note else ""))


def store_text():
    try:
        with open(os.environ[mi.STORE_ENV], encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def values(owner, query=""):
    return [(e["key"], e["value"], e["status"])
            for e in mi.inspect(owner, query=query, limit=100)]


class Ctl:
    """The smallest controller the reason-context collectors accept."""

    def __init__(self, user="default", docs=None):
        self.user = user
        self.tools = {}
        self.docs = docs


def main():
    now = time.time()

    # --- 1. four kinds are extracted from ordinary wording -------------------
    facts = mi.imprint("My wifi is net7.", owner="alice", ts=now - 300)
    check("a possessive statement becomes a fact",
          facts["written"] == 1 and values("alice", "wifi")[0][:2] == ("wifi", "net7"),
          values("alice", "wifi"))
    taught = mi.imprint("Remember that the garage door is up then left.",
                        owner="alice", ts=now - 299)
    check("an explicit lesson is a fact even without a possessive",
          taught["written"] == 1
          and any(k == "garage door" for k, _v, _s in values("alice")),
          values("alice"))
    mi.imprint("I prefer the morning ferry.", owner="alice", ts=now - 298)
    check("a preference is kept as one",
          any(k.startswith("preference:") for k, _v, _s in values("alice")),
          values("alice"))
    mi.imprint("Yesterday I bought a new bike.", owner="alice", ts=now - 297)
    check("an event with a time and an action is an episode",
          any(k.startswith("episode:") for k, _v, _s in values("alice")),
          values("alice"))
    mi.imprint("To reset the router: first unplug it, then wait ten seconds.",
               owner="alice", ts=now - 296)
    check("a step list is a procedure",
          any(k.startswith("procedure:") for k, _v, _s in values("alice")),
          values("alice"))

    # --- 2. a correction supersedes, it does not overwrite --------------------
    mi.imprint("Change my wifi to net9.", owner="alice", ts=now - 100)
    rows = {e["value"]: e for e in mi.inspect("alice", query="wifi")}
    check("the newer value is the active one",
          rows.get("net9", {}).get("status") == "active",
          [(v, e["status"]) for v, e in rows.items()])
    old = rows.get("net7") or {}
    check("the replaced value is kept with its window and its successor",
          old.get("status") == "superseded" and old.get("valid_to")
          and old.get("superseded_by") == rows["net9"]["id"], old)
    check("the correction names what it replaced",
          rows["net9"].get("supersedes") == old.get("id"),
          rows["net9"].get("supersedes"))

    # --- 3. saying the same thing twice grows nothing -------------------------
    before = len(mi.inspect("alice", limit=100))
    mi.imprint("My wifi is net9.", owner="alice", ts=now - 99)
    again = [e for e in mi.inspect("alice", query="wifi")
             if e["value"] == "net9"]
    check("a repeated claim merges instead of duplicating",
          len(mi.inspect("alice", limit=100)) == before and len(again) == 1
          and again[0]["hits"] == 2, [(e["value"], e["hits"]) for e in again])

    # --- 4. undated disagreement is a conflict, not a choice ------------------
    mi.imprint("my car is blue", owner="carol")
    mi.imprint("my car is red", owner="carol", ts=None)
    conflict = [e for e in mi.inspect("carol", query="car")
                if e["status"] == "active"]
    check("two undated answers are both kept and flagged",
          len(conflict) == 2 and all(e["conflict_with"] for e in conflict),
          [(e["value"], e["conflict_with"]) for e in conflict])
    envelope = rc.select("what is my car?", [
        rc.ContextItem(source_id="imprint:%s" % e["id"], kind="memory",
                       text=e["text"], key=e["key"], value=e["value"],
                       owner="carol")
        for e in mi.search("carol", "car")])
    check("retrieval refuses to answer an unresolved conflict",
          rc.answer("what is my car?", envelope).get("reason")
          == "conflicting_sources", rc.answer("what is my car?", envelope))

    # --- 5. secrets are never imprinted ---------------------------------------
    canaries = ["hunter2", "sk-abcdefghijklmnop", "4111111111111111",
                "123-45-6789"]
    secret_text = (
        "My password is hunter2. My api key is sk-abcdefghijklmnop. "
        "Pay with 4111111111111111. My ssn is 123-45-6789.")
    got = mi.imprint(secret_text, owner="dana")
    blob = store_text()
    check("a turn of credentials writes no memory",
          got["written"] == 0 and not mi.inspect("dana"), got)
    check("the secret values never reach the store file",
          all(canary not in blob for canary in canaries),
          [c for c in canaries if c in blob])
    check("the refused sentences are counted, not echoed",
          got["secrets"] >= 4, got)

    # --- 6. owner isolation ---------------------------------------------------
    mi.imprint("my hotel is the Ritz", owner="erin")
    mi.imprint("my hotel is the Savoy", owner="frank")
    check("one owner never reads another's memory",
          [v for _k, v, _s in values("erin") if _k == "hotel"] == ["the Ritz"]
          and [v for _k, v, _s in values("frank") if _k == "hotel"]
          == ["the Savoy"], (values("erin"), values("frank")))
    forgotten = mi.forget("erin", "hotel")
    check("forgetting is scoped to the asking owner",
          forgotten["forgotten"] == 1
          and [v for _k, v, _s in values("frank") if _k == "hotel"]
          == ["the Savoy"], forgotten)
    check("a forgotten memory stops being retrieved",
          not [e for e in mi.search("erin", "hotel") if e["key"] == "hotel"])
    check("an empty forget cannot wipe a store",
          mi.forget("frank")["forgotten"] == 0)

    # --- 7. decay forgets, a pinned fact survives ------------------------------
    old = now - 400 * 86400
    mi.imprint("my gym is downtown", owner="gina", ts=old)
    mi.imprint("Remember that my blood type is O+", owner="gina", ts=old)
    future = now + 400 * 86400
    mi.imprint("my favourite colour is green", owner="gina", now=future)
    gym = [e for e in mi.inspect("gina", query="gym")]
    blood = [e for e in mi.inspect("gina", query="blood")]
    check("an old unpinned memory decays to a tombstone",
          gym and gym[0]["status"] == "forgotten"
          and gym[0].get("forgotten_reason") == "decay", gym)
    check("a pinned fact survives the same age",
          blood and blood[0]["status"] == "active", blood)

    # --- 8. bounded work and bounded storage ----------------------------------
    many = " ".join("My thing%d is value%d." % (i, i) for i in range(10))
    capped = mi.imprint(many, owner="hank")
    check("one turn writes a bounded number of memories",
          capped["written"] + capped["merged"] == mi.MAX_PER_TURN
          and capped["skipped"] == 10 - mi.MAX_PER_TURN, capped)
    saved_cap = mi.MAX_ENTRIES
    mi.MAX_ENTRIES = 5
    try:
        for i in range(8):
            mi.imprint("my spare%d is here" % i, owner="ivan")
        active = [e for e in mi.inspect("ivan", status="active", limit=100)]
        check("storage is capped by forgetting the least salient",
              len(active) <= 5, len(active))
    finally:
        mi.MAX_ENTRIES = saved_cap

    # --- 9. documents: section provenance and idempotence ----------------------
    doc_dir = os.path.join(SCRATCH, "docs")
    os.makedirs(doc_dir)
    doc_path = os.path.join(doc_dir, "handbook.md")
    with open(doc_path, "w", encoding="utf-8") as fh:
        fh.write("# Handbook\n\nwifi: harbour-guest\n\n## Safety\n\n"
                 "In 2024 we replaced the life rings.\n\n"
                 "my emergency contact is Marta\n")
    first = mi.imprint_document(doc_path, owner="judy")
    second = mi.imprint_document(doc_path, owner="judy")
    rows = mi.inspect("judy", limit=100)
    check("a document leaves distilled memories",
          first["written"] >= 3, first)
    check("re-reading an unchanged document writes nothing",
          second["skipped_documents"] == 1 and second["written"] == 0, second)
    check("a document memory cites file, section and digest",
          all(e["provenance"] and e["provenance"][0].get("path") == doc_path
              and e["provenance"][0].get("digest") for e in rows),
          [e["provenance"] for e in rows][:2])
    check("a document's sections are named",
          any(e["provenance"][0].get("section") == "Safety" for e in rows),
          [e["provenance"][0].get("section") for e in rows])

    # --- 10. retrieval is relevant, bounded and deterministic -----------------
    hits = mi.search("alice", "what is my wifi?")
    check("retrieval returns the believed value, not the replaced one",
          hits and hits[0]["value"] == "net9"
          and all(e["value"] != "net7" for e in hits), hits)
    check("an unrelated question retrieves nothing",
          mi.search("alice", "quantum chromodynamics") == [])
    check("the same store and question rank identically",
          [e["id"] for e in mi.search("alice", "wifi")]
          == [e["id"] for e in mi.search("alice", "wifi")])

    # --- 11. integration: a session turn imprints -----------------------------
    sc.record_turn("sess-1", "My printer is in the study.", "noted",
                   user="alice")
    check("a recorded turn leaves an imprint",
          [v for _k, v, _s in values("alice", "printer")] == ["in the study"],
          values("alice", "printer"))
    sc.record_turn("sess-1", "My printer is in the study.", "noted",
                   user="alice")
    printer = mi.inspect("alice", query="printer")
    check("the same turn twice merges",
          len(printer) == 1 and printer[0]["hits"] == 2, printer)
    check("a merge keeps every source",
          len(printer[0]["provenance"]) == 2
          and printer[0]["provenance"][0].get("session") == "sess-1",
          printer[0]["provenance"])

    # --- 12. integration: reason context reads and answers from imprints ------
    ctl = Ctl(user="alice")
    envelope = rc.build_for(ctl, "where is my printer?", user="alice")
    check("the reasoning envelope carries an imprint",
          any(i.source_id.startswith("imprint:") for i in envelope.items),
          envelope.render())
    found = rc.answer("where is my printer?", envelope)
    check("the answer is the stored value with its citation",
          found.get("answer") == "in the study"
          and str(found.get("source_id", "")).startswith("imprint:"), found)

    # --- 13. the manual path ---------------------------------------------------
    exported = mi.export("alice")
    check("export is one owner's memory, named as a format",
          exported["format"] == "rebar.imprint/v1"
          and all(e["owner"] == "alice" for e in exported["entries"])
          and exported["entries"], exported["format"])
    stats = mi.stats("alice")
    check("stats says where it lives and how big it is",
          stats["store"] == os.environ[mi.STORE_ENV]
          and stats["entries"] == len(mi.inspect("alice", limit=1000))
          and stats["bytes"] > 0, stats)

    # --- 14. a correction that extracts nothing is recorded, not lost --------
    silent = mi.imprint("actually the wifi is net10", owner="kate", ts=now)
    check("a correction with no candidate says so",
          silent["no_candidate"] == 1, silent)
    kate_events = mi.events("kate")
    check("the dropped correction is an event, not silence",
          len(kate_events) == 1 and kate_events[0]["type"] == "no_candidate"
          and kate_events[0]["owner"] == "kate", kate_events)
    check("the correction event counts in stats",
          mi.stats("kate")["pending_corrections"] == 1, mi.stats("kate"))
    review = mi.sleep("kate", now=now + 10)
    check("a dry-run sleep proposes the correction for review",
          any(p["action"] == "review_correction"
              for p in review["proposals"]), review["proposals"])
    mi.imprint("I live in Montevideo", owner="quiet")
    check("ordinary chatter with no claim leaves no event",
          mi.events("quiet") == [], mi.events("quiet"))

    # --- 15. one attribute has one key --------------------------------------
    mi.imprint("my wifi network is net9", owner="liam", ts=now - 10)
    mi.imprint("my wifi is net10", owner="liam", ts=now)
    wifi = mi.inspect("liam", query="wifi", limit=100)
    active_wifi = [e for e in wifi if e["status"] == "active"]
    check("wifi network and wifi are one active key",
          len(active_wifi) == 1 and active_wifi[0]["key"] == "wifi"
          and active_wifi[0]["value"] == "net10",
          [(e["key"], e["value"], e["status"]) for e in wifi])
    check("the replaced value is superseded, not fragmented",
          any(e["value"] == "net9" and e["status"] == "superseded"
              for e in wifi), [(e["value"], e["status"]) for e in wifi])
    mi.imprint("my home is Montevideo", owner="noa", ts=now - 10)
    mi.imprint("my home network is net9", owner="noa", ts=now)
    noa = [e for e in mi.inspect("noa", status="active", limit=100)]
    check("a qualifier does not merge two different entities",
          sorted(e["key"] for e in noa) == ["home", "home network"],
          [(e["key"], e["value"]) for e in noa])
    liam_sleep = mi.sleep("liam", now=now + 10)
    check("canonical keys leave no duplicate-key proposal",
          not any(p["action"] == "supersede"
                  for p in liam_sleep["proposals"]),
          liam_sleep["proposals"])

    # --- 16. sleep: maintenance without a new write -------------------------
    idle = now + 900 * 86400
    saved_store = os.environ[mi.STORE_ENV]
    os.environ[mi.STORE_ENV] = os.path.join(SCRATCH, "sleep.json")
    try:
        mi.imprint("my gym is downtown", owner="nora", ts=now - 400 * 86400)
        blob = store_text()
        dry = mi.sleep("nora", now=idle)
        check("a dry-run sleep writes nothing", store_text() == blob,
              len(store_text()))
        check("a dry-run sleep reports the decay it would apply",
              dry["mode"] == "dry-run" and dry["forgotten"] >= 1
              and dry["before"]["active"] >= 1, dry)
        check("a dry-run sleep records no maintenance event",
              not any(e["type"] == "maintenance" for e in mi.events("nora")),
              mi.events("nora"))
        applied = mi.sleep("nora", apply=True, now=idle)
        check("an applied sleep decays without a new claim",
              applied["forgotten"] >= 1
              and all(e["status"] == "forgotten"
                      for e in mi.inspect("nora", query="gym")), applied)
        check("an applied sleep is recorded as an event",
              any(e["type"] == "maintenance" for e in mi.events("nora")),
              mi.events("nora"))
    finally:
        os.environ[mi.STORE_ENV] = saved_store

    # --- 16b. sentence splitting survives whitespace-only fragments ----------
    # Regression: a fragment made only of whitespace the strip set does not
    # cover (\x0b, \xa0) was appended, and the next fragment indexed
    # out[-1].split()[-1] -> IndexError ("rebar memory imprint failed").
    for sep in ("\x0b", "\xa0", "\x0c"):
        try:
            got = mi._sentences("alpha.\n%s\nbeta." % sep)
            check("a %r-only fragment does not break sentence splitting"
                  % sep, got == ["alpha.", "beta."], got)
        except IndexError:
            check("a %r-only fragment does not break sentence splitting"
                  % sep, False, "IndexError")

    # --- 17. the switch -------------------------------------------------------
    saved = os.environ.pop(mi.ENV, None)
    try:
        check("imprint is on when the variable is unset",
              mi.enabled() is True)
        os.environ[mi.ENV] = "0"
        check("imprint opts out with an explicit 0",
              mi.enabled() is False)
    finally:
        if saved is None:
            os.environ.pop(mi.ENV, None)
        else:
            os.environ[mi.ENV] = saved

    print("\nmemory_imprint_test: %s (%d checks)"
          % ("PASS" if ok else "FAIL", checks))
    print("MEMORY-IMPRINT-DONE")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    sys.exit(code)
