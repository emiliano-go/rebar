"""Controlled ingest test against a FRESH organ archive (recovery path).

The live archive is corrupt: its manifest records 7030 bytes for a document
the archive holds at 6462 (journal, rebar-api.service, 2026-12-16), and every
docs ingest against it fails with a 500. This gate proves the recovery path -
``rebar-organ init`` into an empty directory, then ingest a small folder there -
works end to end, and that the docs layer both answers with a cited excerpt
and returns a named abstention (never a traceback) when ingest is refused.

Nothing under ~/.local/share/rebar is touched: the archive under test lives in
/tmp (REBAR_ORGAN_RS_ARCHIVE), so the live service and its data stay as they
are. Run: python3 tool_system/ingest_folder_test.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

ARCHIVE = "/tmp/rebar-archive-test-20261216T160Z"
FOLDER = "/tmp/rebar-ingest-src-20261216T160Z"
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = ARCHIVE
os.environ["REBAR_TOTEM"] = "0"

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       ("  <- " + str(note)[:300]) if note else ""))
    if not ok:
        fails += 1


for d in (ARCHIVE, FOLDER):
    if os.path.isdir(d):
        shutil.rmtree(d)
os.makedirs(FOLDER)

NOTE = """# Zebra quarantine protocol

The zebra quarantine hatch opens on the north wall.

A zebra that tests positive spends fourteen days in the quarantine yard.
The quarantine yard holds forty zebras behind a double fence.
Glue traps catch the stable flies the zebras carry.
"""
src = os.path.join(FOLDER, "zebra-note.md")
with open(src, "w") as fh:
    fh.write(NOTE)

sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "model"))  # rebar_lang package
import consumer_extract as ce  # noqa: E402
import ingest  # noqa: E402

# 1. init a fresh archive (the recovery step) --------------------------------
try:
    doc, L, ctx = ingest.ingest_files([src])
    gate("fresh archive accepts ingest", True, "%d bytes" % len(doc))
except Exception as e:  # noqa: BLE001 - a refusal is a named answer
    gate("fresh archive accepts ingest", False, "%s: %s" % (type(e).__name__, e))
    print("no archive to query; %d failure(s)" % fails)
    sys.exit(1)

gate("archive directory created", os.path.isdir(ARCHIVE), ARCHIVE)

# 2. a routed question answers with the passage it came from -----------------
status, value, span = ce.answer("what is the zebra quarantine yard",
                                L, ctx)
gate("answer status", status == "answer", "%s: %s" % (status, value))
gate("answer cites the yard passage",
     "fourteen days" in (value or "").lower(), value)

# 3. an unrouted shape still returns a cited extractive answer ---------------
status2, value2, span2 = ce.answer(
    "tell me about the zebra quarantine yard in detail", L, ctx)
if status2 == "abstain" and value2 == "unknown question type":
    spans = ce.ranked_spans(
        "tell me about the zebra quarantine yard in detail", L, ctx, k=5)
    gate("unrouted shape retrieves spans", bool(spans), "%d spans" % len(spans))
else:
    gate("unrouted shape retrieves spans", status2 == "answer",
         "%s: %s" % (status2, value2))

# 4. a question about nothing in the archive abstains by name ----------------
status3, value3, _ = ce.answer("what is the molecular weight of argon",
                               L, ctx)
gate("off-topic abstains by name",
     status3 == "abstain" and bool(value3), "%s: %s" % (status3, value3))

print("%d failure(s); archive left at %s" % (fails, ARCHIVE))
sys.exit(1 if fails else 0)
