"""Docs model end-to-end: a folder of files becomes durable context.

Evidence classes:
  1. ingest      - "read the documents in <folder>" loads N files; counts honest.
  2. answering   - every consumer question type over the loaded archive: date,
                   doc-find, money, conflict, expiry, diff, name.
  3. fallthrough - abstains (unattested subject) reach the tool pipeline with
                   the docs reason on the no_tool note; smalltalk, facts and
                   tool CRUD all still work WHILE the archive is loaded.
  4. lifecycle   - forget clears; a fresh ToolCtl (new session, same user)
                   lazily re-ingests from the manifest; another user never sees
                   the archive; a non-path "answer questions about X" falls
                   through instead of aborting.
  5. rendering   - rebar_api.render turns docs responses into chat text.
Run with the venv python (numpy+sklearn). Exit 0 iff all gates green.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes from this test
TMP_DATA = "/tmp/rebar_docs_test/data"   # explicit data root: NEVER the real tool_data
os.environ["REBAR_DATA_ROOT"] = TMP_DATA

import rebartools.tool_ctl as tool_ctl
import rebar_api

FOLDER = "/tmp/rebar_docs_test/folder"
FILES = {
    "meeting-notes.md": (
        "# Notes\n\nDentist appointment on 09/12/26 at 10:00. Bring the card.\n"
        "Standup: Sarah will prepare the slides for the review.\n"),
    "warranty.md": (
        "Kitchen mixer: the two-year warranty started on 03/09/26. Keep the receipt.\n"),
    "delivery.md": (
        "Order note: the preferred delivery date for the desk is 15/12/26.\n"),
    "delivery-update.md": (
        "Update: the desk delivery moved, it arrives on 18/12/26 now.\n"),
    "plumber.md": (
        "The plumber fixed the tap and charged 40 dollars. Good work.\n"),
    "vet.md": "Our new vet is named Fernandes. First visit went fine.\n",
    "plan-v1.md": "Plan: budget 300 dollars, timeline 3 weeks, one developer.\n",
    "plan-v2.md": "Plan: budget 450 dollars, timeline 5 weeks, one developer.\n",
    "noise.md": "Random note. The window is clean. Nothing about anything else.\n",
    "glossary.md": (
        "### Q7: the quarterly review\n\n- **Scope:** budget planning.\n"
        "- **Owner:** Sarah.\n\nSee also Q8 for budget limits.\n\n"
        "### Q8: the budget limit\n\nThe budget limit caps quarterly spending.\n\n- **Set by:** the Q7 review.\n\n"
        "### Q4: the mid-quarter check\n\nThe mid-quarter check reviews the budget limit.\n\n"
        "### Q012: the archive convention\n\nThe archive convention pads identifiers.\n"),
    # bare-heading cross-reference stub: sorts before glossary.md, must NOT win
    "glossary-index.md": ("### Q7 {#q7}\n\nSee Q7: the quarterly review in glossary.md.\n\n"
                          "| Q7 | Q9 |\n"),
    # a second file with a prose mention: feeds the multi-source "More info" line
    "standup.md": (
        "Weekly standup notes.\n\n"
        "We discussed Q7 scope and Sarah will prepare the budget slide.\n"),
    # disposition stories: a rename mapping table and a removal sentence
    "history.md": (
        "### Renamed terms\n\n"
        "| Old | New |\n|---|---|\n| Q3 | Q4 |\n\n"
        "Q5 was removed after the audit.\n"),
    # a long prose paragraph with no heading: the stub path must trim at a
    # sentence boundary instead of the 300-char axe, and title with the file
    "manual.md": (
        "When a package shows two or more HIGH findings, the escalation "
        "policy starts and the on-call reviewer gets paged. The quarantine "
        "window shrinks to two hours and the finding ids are attached to the "
        "escalation ledger entry. Every escalation is reviewed the next "
        "morning against the quarantine exits to catch any drift or missed "
        "follow-up. Later audits compare the ledger against the actual "
        "quarantine exits to confirm nothing was missed.\n"),
    # inline code in a definition: code spans must survive the composition
    "release.md": (
        "### Q10: the release pipeline\n\n"
        "The pipeline runs `make release` after `VERSION` is set.\n"),
    # a compound severity and a long Condition: the severity must stay whole
    # in one meta segment, and the Fires-when bullet must finish its clause
    "rules11.md": (
        "### Q11: the audit gate\n\n"
        "The audit gate watches maintainer churn on stored history.\n\n"
        "- **Category:** audit\n"
        "- **Severity:** MEDIUM (weight 0 on members); HIGH when a takeover is detected\n"
        "- **Condition:** A package in the audit set has more than one maintainer "
        "key change in a single cycle, and the newest change was not reviewed\n"),
    # a wrapped prose sentence: the extra must complete the wrapped line,
    # not cite the fragment that ends at the line break
    "evidence.md": (
        "Q11 evidence comes from the stored history and\n"
        "keeps a per-cycle count of maintainer changes.\n"),
    # an id-list line mentioning the term: id lists are indices, not
    # explanations - they must never be cited as extras
    "lists.md": (
        "(Q001/Q002/Q003/Q004/Q011/Q11). Grouped rules read stored history and "
        "keep counts per cycle.\n"),
    # a changelog is a temporal record, not a definitional source; its ISO
    # dates live in headings, which a timeline request must still find
    "changelog.md": (
        "## 2026-12-05\n\n"
        "Q11 now also covers adopted packages. Q7 got a budget slide too.\n\n"
        "## 2026-12-04\n\n"
        "Q10 got a faster release pipeline.\n"),
    # a section with several sentences: the whatis teaser keeps two, a
    # depth follow-up must expand to the rest
    "deep.md": (
        "### Q13: the deep rule\n\n"
        "Q13 controls the deploy flow. It first checks the lock file. "
        "Then it verifies the manifest. Finally it writes the bundle. "
        "The failures are logged to the audit trail.\n"),
    # numbered steps: a diagram request must turn these into a flowchart
    "pipeline.md": (
        "## the release pipeline\n\n"
        "1. Freeze the branch\n"
        "2. Run the test suite\n"
        "3. Build the tarball\n"
        "4. Sign with the audit key\n"
        "5. Publish to the mirror\n"),
    # a two-column mapping table: a diagram request must turn it into edges
    "stages.md": (
        "| rule | stage |\n"
        "| --- | --- |\n"
        "| Q10 | build |\n"
        "| Q11 | audit |\n"
        "| Q7 | planning |\n"),
    # scattered component relations: backtick pairs and a prose pair
    "arch.md": (
        "The `Engine` writes records to `Sink`.\n\n"
        "`RecordStream` is wired to `Sink`.\n\n"
        "The Indexer watches every package change.\n"),
}

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-28s %s %s" % (name, "PASS" if cond else "FAIL", detail), flush=True)


def val(r):
    return (r or {}).get("value", "")


# --- setup ---
shutil.rmtree("/tmp/rebar_docs_test", ignore_errors=True)
os.makedirs(FOLDER)
for name, body in FILES.items():
    open(os.path.join(FOLDER, name), "w").write(body)

alice = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)

# --- 1. ingest ---
r = alice.handle("read the documents in %s" % FOLDER)
gate("ingest done", r.get("status") == "done" and r.get("action") == "ingest", json.dumps(r)[:120])
gate("ingest counts", r.get("files") == len(FILES) and r.get("bytes", 0) > 1000,
     "%s files, %s bytes" % (r.get("files"), r.get("bytes")))
gate("manifest written", os.path.exists(os.path.join(
    alice.data, "docs_manifest.json")))

# --- 2. answering over the archive ---
r1 = alice.handle("when is the dentist appointment")
gate("date question", val(r1) == "09/12/26 at 10:00", json.dumps(r1)[:160])

r2 = alice.handle("find the document that talks about the warranty")
gate("doc question", val(r2) == "warranty.md", json.dumps(r2)[:160])

r3 = alice.handle("how much did the plumber charge")
gate("money question", val(r3) == "40 dollars", json.dumps(r3)[:160])

r4 = alice.handle("when is the delivery of the desk")
gate("date conflict", r4.get("status") == "conflict" and "15/12/26" in r4.get("value", "")
     and "18/12/26" in r4.get("value", ""), json.dumps(r4)[:160])

r5 = alice.handle("when does the mixer warranty expire")
gate("expiry arithmetic", val(r5) == "03/09/28", json.dumps(r5)[:160])

r6 = alice.handle("what changed between the plans")
gate("diff question", "300 -> 450" in val(r6) and "3 -> 5" in val(r6),
     json.dumps(r6)[:160])

r7 = alice.handle("what is the name of the vet")
gate("name question", val(r7) == "Fernandes", json.dumps(r7)[:160])

# definition lookup: identifier question prefers the DEFINITION heading over the
# bare cross-reference stub (the trustsight rules measured this trap), and an
# unknown identifier refuses with the docs reason
r7b = alice.handle("what is Q7")
# the source names the file and the section it was read from
# ("glossary.md > Q7: ..."), so leading with the glossary IS the claim this gate
# has always made: the definition heading beat the bare cross-reference stub
gate("whatis question", "quarterly review" in val(r7b)
     and str(r7b.get("source") or "").startswith("glossary.md"),
     json.dumps(r7b)[:160])
r7c = alice.handle("what is Q99")
gate("whatis unattested refuses", r7c.get("status") == "abstain"
     and r7c.get("reason") == "no_tool"
     and "no definition of Q99" in (r7c.get("detail") or ""),
     json.dumps(r7c)[:160])
gate("whatis multi-source", "standup.md" in val(r7b)
     and "glossary-index.md" not in val(r7b)
     and "Want to know about **Q8**?" in val(r7b)
     and "More info:" not in val(r7b), json.dumps(r7b)[:220])
gate("whatis markdown title", val(r7b).startswith("**Q7")
     and "\n*" in val(r7b)
     and "- From *standup.md*:" in val(r7b), val(r7b)[:220])
gate("render markdown unadorned",
     rebar_api.render(r7b) == val(r7b), rebar_api.render(r7b)[:120])
# the ask-back never loops: Q8's section points back at Q7, but Q7 was
# already answered this session - the back-proposal is stripped, not repeated
r7b2 = alice.handle("what is Q8")
gate("whatis ask-back strips shown term",
     "budget limit" in val(r7b2) and "Set by" in val(r7b2)
     and "Want to know about" not in val(r7b2), val(r7b2)[:220])
# the loop breaker must see through SPACED idents too: "what is Q 7" records
# Q7 as shown even though the ident is split, so Q8's back-proposal dies
r7b3 = alice.handle("what is Q 7")
r7b4 = alice.handle("what is Q8")
gate("whatis loop breaker sees spaced idents",
     "budget limit" in val(r7b4)
     and "Want to know about" not in val(r7b4), val(r7b4)[:220])

# disposition: a term with no definition page still gets its story from the
# archive - a rename row in an Old->New mapping table, a removal sentence -
# and only a bare table mention with no story refuses
r7h = alice.handle("what is Q3")
gate("whatis rename story", "renamed to Q4" in val(r7h)
     # the source names the file AND the section it was read from
     # ("history.md > Renamed terms"); leading with history.md is the claim
     and str(r7h.get("source") or "").startswith("history.md")
     and "Want to know about **Q4**?" in val(r7h), json.dumps(r7h)[:220])
# the ask-back is a conversation: "yes" resolves to the proposed question
r7h2 = alice.handle("yes")
gate("whatis ask-back resolves on yes",
     "budget limit" in val(r7h2) or "mid-quarter" in val(r7h2),
     json.dumps(r7h2)[:220])
gate("whatis ask-back never loops",
     "Want to know about" not in val(r7h2), val(r7h2)[:220])
r7h3 = alice.handle("what is Q 4")
gate("whatis spaced ident resolves",
     "mid-quarter check" in val(r7h3), json.dumps(r7h3)[:200])
r7h4 = alice.handle("waht is Q7")
gate("whatis typo resolves",
     "quarterly review" in val(r7h4), json.dumps(r7h4)[:200])
r7i = alice.handle("what is Q5")
gate("whatis removal story", "removed after the audit" in val(r7i)
     # the removal sentence is quoted from the archive, and the source
     # names history.md (with its section) - never a fabricated definition
     and str(r7i.get("source") or "").startswith("history.md"),
     json.dumps(r7i)[:200])
r7j = alice.handle("what is Q9")
gate("whatis mention-only refuses", r7j.get("status") == "abstain"
     and "no definition of Q9" in (r7j.get("detail") or ""),
     json.dumps(r7j)[:160])

# prose stub: a long no-heading paragraph trims at a sentence boundary,
# titles with the file it came from, and never cuts mid-sentence
r9a = alice.handle("what is the escalation policy")
gate("stub trims at sentence boundary",
     val(r9a).startswith("**manual.md**")
     and "escalation policy starts" in val(r9a)
     and "reviewed the next morning" in val(r9a)
     and "Later audits" not in val(r9a)
     and val(r9a).rstrip().endswith("."), json.dumps(r9a)[:200])
# inline code spans survive the composition (code mentions stay code)
r9b = alice.handle("what is Q10")
gate("inline code spans survive",
     "`make release`" in val(r9b) and "`VERSION`" in val(r9b)
     and val(r9b).startswith("**Q10"), json.dumps(r9b)[:200])
# a trailing summary request rides on a real question: the question is
# answered and the summary is refused explicitly, not silently ignored
r9c = alice.handle("what is Q10? make me a summary")
gate("summary request refused honestly",
     "make release" in val(r9c) and "I don't write summaries" in val(r9c),
     json.dumps(r9c)[:220])

# citations: definitions cite their file; changelogs are temporal records and
# never cited as the source of what a thing IS; extras are finished sentences
r11 = alice.handle("what is Q11")
gate("compound severity stays whole",
     "HIGH when a takeover is detected" in val(r11)
     and "takeover... severity" not in val(r11), json.dumps(r11)[:220])
gate("fires-when clause finishes",
     "was not reviewed" in val(r11), json.dumps(r11)[:220])
gate("definition cites its file",
     "from rules11.md" in val(r11), json.dumps(r11)[:220])
gate("wrapped extra completes",
     "- From *evidence.md*: Q11 evidence comes from the stored history and "
     "keeps a per-cycle count" in val(r11), json.dumps(r11)[:220])
gate("id-list never cited",
     "Grouped rules" not in val(r11), json.dumps(r11)[:220])
gate("changelog never cited as definition",
     "changelog" not in val(r11) and "adopted packages" not in val(r11),
     json.dumps(r11)[:220])
gate("changelog excluded from Q7 too",
     "changelog" not in val(r7b), json.dumps(r7b)[:220])

# ---- enumeration: 'list all Q series rules' returns the ids the archive
#      DEFINES - mention-only (Q9) and renamed-away (Q3) ids never appear
r12 = alice.handle("List me all Q series rules")
gate("list family ids",
     val(r12).startswith("**Q-series rules (7 defined)**")
     and "- **Q7**: the quarterly review" in val(r12)
     and "- **Q11**: the audit gate" in val(r12)
     and "- **Q012**" in val(r12)
     and "Q9" not in val(r12) and "Q3" not in val(r12),
     json.dumps(r12)[:300])
r13 = alice.handle("list all rules")
gate("list all kinds",
     val(r13).startswith("**All defined rules (7)**")
     and "- **Q10**: the release pipeline" in val(r13),
     json.dumps(r13)[:220])
r14 = alice.handle("show the shopping list")
gate("shopping list stays with tools",
     r14.get("tool") != "docs", json.dumps(r14)[:160])
r15 = alice.handle("list all Z series rules")
gate("empty family refuses honestly",
     r15.get("status") == "abstain"
     # an empty id family is still a docs enumeration: it refuses with the
     # archive's own reason (no_tool) instead of falling through to a
     # record tool's "list" keyword (which would answer no_record)
     and r15.get("reason") == "no_tool"
     and "no Z-series ids are defined" in (r15.get("detail") or ""),
     json.dumps(r15)[:220])

# ---- explanations: "with an explanation" / "explain to me all X" gives each
#      id its definition paragraph; "explain X" and "explain rule N" resolve
#      like "what is X"; "how many" counts
r16 = alice.handle("List me all Q series rules with an explanation")
gate("list with explanations",
     val(r16).startswith("**Q-series rules (7 defined)**")
     and "- **Q4: the mid-quarter check** — The mid-quarter check reviews the "
         "budget limit." in val(r16)
     and "- **Q11: the audit gate** — The audit gate watches maintainer churn "
         "on stored history." in val(r16)
     and "- **Q7**: the quarterly review\n" in val(r16),   # its section has
         # no definition prose (only meta bullets and a "See also" pointer):
         # a bare title is the honest item, not a fabricated paragraph
     json.dumps(r16)[:400])
r17 = alice.handle("Explain Q11")
gate("explain singular answers the definition",
     "**Q11: the audit gate**" in val(r17), json.dumps(r17)[:260])
r18 = alice.handle("Explain rule 11")
gate("bare number resolves by digits",
     "**Q11: the audit gate**" in val(r18), json.dumps(r18)[:260])
r19 = alice.handle("Explain rule 3")
gate("resolved digits reach the disposition",
     "renamed to Q4" in val(r19), json.dumps(r19)[:260])
r20 = alice.handle("tell me about Q10")
gate("tell me about answers the definition",
     "**Q10: the release pipeline**" in val(r20), json.dumps(r20)[:260])
r21 = alice.handle("how many Q series rules are there")
gate("how many counts",
     val(r21) == "**Q-series rules (7 defined)**", json.dumps(r21)[:160])
r22 = alice.handle("what are the Q rules")
gate("what are the X lists",
     val(r22).startswith("**Q-series rules (7 defined)**"),
     json.dumps(r22)[:220])
r23 = alice.handle("explain the audit gate")
gate("word explain answers the definition",
     "**Q11: the audit gate**" in val(r23), json.dumps(r23)[:260])

# identifiers resolve across zero padding (h59 -> H059 analog) and the
# harness machine requests (title generation, per-turn time notice) get
# graceful replies instead of "I won't answer that"
r7k = alice.handle("what is Q12")
gate("whatis zero-pad resolves", "archive convention" in val(r7k),
     json.dumps(r7k)[:200])
r7l = alice.handle("Time sampled while preparing turn 1, step 1: 2026-12-06T14:48:37-03:00")
gate("harness time notice acked", r7l.get("status") == "smalltalk"
     and r7l.get("reply") == "Ready.", json.dumps(r7l)[:160])
r7m = alice.handle("Generate the session title from this JSON array of human messages:\n"
                   '[{"seq":10,"text":"Read /home/eclipse/Documents/GitHub/trustsight/trustsight/docs"}]')
gate("harness title generated", r7m.get("status") == "smalltalk"
     and r7m.get("reply") == "Read docs", json.dumps(r7m)[:160])

# --- 3. fallthrough while loaded ---
# a tool-matching question falls through to the tool (honest empty result), and
# a tool-less unattested question lands on no_tool carrying the docs reason
r8a = alice.handle("when is the orthodontist appointment")
# the tool receives the question and answers honestly - an empty result or a
# refusal that names the word - and never an answer from the archive about a
# different subject. The refusal shape is what the narrowing guard chose later;
# the intent of this gate is the route and the honesty, not the shape.
gate("tool fallthrough honest",
     r8a.get("tool") == "meetings"
     and (r8a.get("reason") == "no_record"
          or (r8a.get("status") == "done" and r8a.get("records") == [])),
     json.dumps(r8a)[:160])
r8 = alice.handle("what color is the teapot on mars")
gate("unattested falls through", r8.get("status") == "abstain"
     and r8.get("reason") == "no_tool"
     and "documents say" in (r8.get("detail") or ""), json.dumps(r8)[:160])

r9 = alice.handle("hi")
gate("smalltalk unaffected", r9.get("status") == "smalltalk", json.dumps(r9)[:120])

r10 = alice.handle("remember that my sister is Maria")
gate("facts create unaffected", r10.get("status") == "done"
     and r10.get("tool") == "facts", json.dumps(r10)[:160])
r11 = alice.handle("what is my sister's name")
gate("facts query unaffected", r11.get("status") == "done"
     and "Maria" in json.dumps(r11), json.dumps(r11)[:160])

# --- rendering ---
gate("render ingest", "ready" in rebar_api.render(r).lower(), rebar_api.render(r)[:80])
gate("render query", rebar_api.render(r1).startswith("09/12/26"), rebar_api.render(r1)[:80])
gate("render conflict", "conflict" in rebar_api.render(r4).lower(), rebar_api.render(r4)[:80])

# --- determinism ---
same = all(alice.handle(q).get("value") == v for q, v in [
    ("when is the dentist appointment", "09/12/26 at 10:00"),
    ("how much did the plumber charge", "40 dollars")])
gate("determinism", same)

# --- 4. lifecycle ---
r12 = alice.handle("forget the documents")
gate("forget clears", r12.get("status") == "done" and r12.get("action") == "forget",
     json.dumps(r12)[:120])
r13 = alice.handle("when is the dentist appointment")
gate("after forget abstains", r13.get("status") == "abstain"
     and "documents say" not in (r13.get("detail") or ""), json.dumps(r13)[:160])

alice.handle("read the documents in %s" % FOLDER)
fresh = tool_ctl.ToolCtl(user="alice", data=TMP_DATA)  # new instance = new session, same user
r14 = fresh.handle("when is the dentist appointment")
gate("new session re-ingests", val(r14) == "09/12/26 at 10:00", json.dumps(r14)[:160])

bob = tool_ctl.ToolCtl(user="bob", data=TMP_DATA)
r15 = bob.handle("when is the dentist appointment")
gate("isolation per user", r15.get("status") == "abstain"
     and not r15.get("detail"), json.dumps(r15)[:160])

r16 = alice.handle("answer questions about the meaning of life")
gate("non-path falls through", r16.get("status") == "abstain"
     and r16.get("tool") != "docs", json.dumps(r16)[:160])

# a garbled read path (missing slashes, no leading /) must say so instead of
# rendering as a bare refusal (the trustsight session measured this trap)
r17 = alice.handle("Read ome/eclipse/Documents/GitHubftrustsighttrustsight/docs")
gate("garbled path says not found", "path not found" in (r17.get("detail") or "")
     or "path not found" in val(r17), json.dumps(r17)[:200])

# --- depth follow-ups: a bare "more in depth explanation?" re-asks the last
#     answered subject with a raised sentence cap
r24 = alice.handle("what is Q13")
gate("whatis teaser keeps two sentences",
     "Q13 controls the deploy flow." in val(r24)
     and "Finally it writes the bundle" not in val(r24),
     json.dumps(r24)[:260])
r25 = alice.handle("More in depth explanation?")
gate("depth follow-up expands the last answer",
     "Finally it writes the bundle" in val(r25)
     and "logged to the audit trail" in val(r25),
     json.dumps(r25)[:300])
r26 = alice.handle("tell me more about the warranty")
gate("a follow-up with a subject is a new question",
     "two-year warranty" in val(r26), json.dumps(r26)[:260])

# --- diagrams: only structure the archive shows, as fenced mermaid
r27 = alice.handle("diagram the release pipeline")
gate("steps become a flowchart",
     val(r27).startswith("```mermaid") and "flowchart TD" in val(r27)
     and 'n1["Freeze the branch"]' in val(r27)
     and "n1 --> n2" in val(r27), json.dumps(r27)[:300])
r28 = alice.handle("diagram the rule stage map")
gate("mapping table becomes edges",
     "graph LR" in val(r28) and "Q10" in val(r28) and "audit" in val(r28)
     and "rule -->" not in val(r28), json.dumps(r28)[:300])
r29 = alice.handle("diagram the delivery timeline")
gate("dated events become a timeline",
     "timeline" in val(r29) and "15/12/26" in val(r29)
     and "18/12/26" in val(r29), json.dumps(r29)[:300])
r30 = alice.handle("diagram the teapot on mars")
gate("nothing diagrammable refuses honestly",
     "no diagrammable structure" in json.dumps(r30), json.dumps(r30)[:200])
r31 = alice.handle("diagram the changelog timeline")
gate("named timeline reads ISO dates in headings",
     "timeline" in val(r31) and "2026-12-04" in val(r31)
     and "2026-12-05" in val(r31), json.dumps(r31)[:300])
r32 = alice.handle("diagram the telescope timeline")
gate("named timeline refuses rather than another picture",
     ("no dated events found" in json.dumps(r32)
      or "no document retrieved" in json.dumps(r32))
     and "flowchart" not in val(r32), json.dumps(r32)[:200])

# --- architecture graphs: relations scattered across files ---
r33 = alice.handle("diagram the architecture")
gate("architecture graph composes cross-file relations",
     "graph LR" in val(r33) and 'm' in val(r33)
     and "Engine" in val(r33) and "RecordStream" in val(r33)
     and "Sink" in val(r33)
     and '"writes"' in val(r33) and '"wired to"' in val(r33)
     and "relations from" in val(r33), json.dumps(r33)[:300])
r34 = alice.handle("diagram the architecture of Sink")
gate("named component narrows to its neighbourhood",
     "graph LR" in val(r34) and "Engine" in val(r34)
     and "RecordStream" in val(r34)
     and "Indexer" not in val(r34), json.dumps(r34)[:300])
r35 = alice.handle("diagram the architecture of Nothing")
gate("unknown component refuses honestly",
     "no relations mention nothing" in json.dumps(r35)
     and "graph LR" not in val(r35), json.dumps(r35)[:200])

# --- composed architecture: component blocks first, then the big picture ---
# a corpus rich enough for 3 qualified blocks: corroborated backtick
# relations across files, plus prose-only junk that must never become a block
FOLDER2 = "/tmp/rebar_docs_test/blocks"
os.makedirs(FOLDER2)
BLOCKS_FILES = {
    "alpha.md": ("`Gateway` routes requests to `Auth`.\n\n"
                 "`Gateway` calls `Router` for every request.\n"),
    "alpha2.md": "`Gateway` routes requests to `Auth` once per session.\n",
    "beta.md": ("`Auth` validates tokens for `Gateway`.\n\n"
                "`Auth` caches sessions in the store.\n"),
    "beta2.md": "`Auth` validates tokens on every request.\n",
    "gamma.md": ("`Router` maps handlers to `Gateway`.\n\n"
                 "`Router` exposes `Auth` to `Gateway`.\n"),
    "noise2.md": ("The manager requires global options now.\n\n"
                  "Manager watches the officer closely.\n"),
    # a temporal record and a definition page: "explain R087" must answer
    # from the changelog ONLY as framed history (R087 has no definition),
    # while "explain R090" must cite the heading that defines it
    "changelog.md": ("R087 read a host list only, so an upload anywhere but "
                     "a drop host was never claimed as one.\n"),
    "rules.md": ("# R090: drop-host uploads\n\n"
                 "R090 covers the drop-host upload rule for the gateway.\n"),
}
for name, body in BLOCKS_FILES.items():
    open(os.path.join(FOLDER2, name), "w").write(body)
arch = tool_ctl.ToolCtl(user="arch", data=TMP_DATA)
r36 = arch.handle("read the documents in %s" % FOLDER2)
gate("blocks corpus ingested", r36.get("status") == "done"
     and r36.get("files") == len(BLOCKS_FILES), json.dumps(r36)[:120])
r37 = arch.handle("diagram the architecture")
gate("composed graph renders component blocks",
     "subgraph" in val(r37) and "composed from 3 component blocks" in val(r37)
     and '"Gateway"' in val(r37) and '"Auth"' in val(r37)
     and '"Router"' in val(r37), json.dumps(r37)[:400])
gate("corroborated block-to-block edge drawn",
     ' -- "routes" --> SG' in val(r37), val(r37)[-260:])
gate("prose-only junk never becomes a block",
     "manager" not in val(r37).lower()
     and "global options" not in val(r37).lower()
     and "officer" not in val(r37).lower(), val(r37)[:200])
r38 = arch.handle("diagram the architecture of Auth")
gate("scoped query stays flat on the blocks corpus",
     "subgraph" not in val(r38) and '"validates"' in val(r38)
     and '"caches"' in val(r38), json.dumps(r38)[:300])

# --- phrasing robustness: the noun names the deliverable, not the verb ---
# "draft me the architecture" must diagram just like "diagram the
# architecture" - a request verb is never a subject and never a refusal
for phrase in ["draft me the architecture", "sketch the architecture",
              "outline the architecture", "show me the architecture",
              "draft a blueprint of the system"]:
    rx = arch.handle(phrase)
    gate("phrasing: %s" % phrase,
         "subgraph" in val(rx) and "unsupported" not in json.dumps(rx),
         json.dumps(rx)[:160])

# --- a changelog is history, not a definition ---
# R087 exists only in changelog prose: the answer must frame it as a record,
# never present the temporal sentence as what R087 IS; R090 has a definition
# heading, so its explanation must come from the heading instead
r43 = arch.handle("explain R087")
gate("changelog answered as framed history",
     r43.get("status") == "done" and "not defined" in val(r43)
     and "changelog.md" in val(r43) and "records" in val(r43),
     json.dumps(r43)[:300])
r44 = arch.handle("explain R090")
gate("heading definition beats changelog prose",
     r44.get("status") == "done" and "drop-host" in val(r44),
     json.dumps(r44)[:300])

# --- verdict ---
fails = [n for n, ok in GATES if not ok]
print("\n%d/%d gates pass" % (len(GATES) - len(fails), len(GATES)))
if fails:
    print("FAILED: %s" % ", ".join(fails))
    sys.exit(1)
print("DOCS-TEST-DONE")
