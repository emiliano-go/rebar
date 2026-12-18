"""Before/after: does distillation beat keeping the raw turns?

The question this measures is the one the imprint exists to answer: when a
person says a durable thing once, in a conversation that later scrolls away,
is it still answerable - and does the store that keeps it stay smaller, safer
and no slower than the transcript it replaces?

Two arms, same seeded workload, same engine, same questions:

  before   the imprint lane off - the current behaviour: the last twenty
           turns in the session store, whole document sections, and the
           reasoning envelope that selects from them.
  after    the imprint lane on - the same, plus distilled imprints of every
           turn and document, so `reason_context.collect` can choose from them.

Measured per arm: answer accuracy over the probe set, recall@3 (the wanted
value is in the first three selected items), store leakage (a secret canary
found in the arm's memory file), cross-owner leakage (asking as bob returns
alice's value), memory bytes and the median envelope build time.

The workload is fixed and generated here from SEED, so the number is
reproducible; the conversations are long enough (sixty-odd turns) that the
before arm genuinely loses its early facts to the twenty-turn window, which is
the failure the imprint addresses rather than a trick of the questions.

    python tool_system/memory_imprint_bench.py

Exit 0 iff the after arm is no worse on accuracy, leaks no canary into its
store and never crosses the owner boundary.
"""
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from core_py import memory_imprint as mi  # noqa: E402
from core_py import reason_context as rc  # noqa: E402
import session_context as sc  # noqa: E402

SEED = 20261217
SESSION = "bench-session"
BASE = tempfile.mkdtemp(prefix="rebar_imprint_bench_")
os.environ["REBAR_TOTEM"] = "0"

# One durable statement per conversation, each followed by small talk, so the
# memory-bearing turn is a minority of what the store holds.
MEMORY_TURNS = [
    ("My wifi is net5.", "Noted the network."),
    ("My dentist is Dr. Ana Ruiz.", "I will remember the dentist."),
    ("My passport renewal is in March.", "March, got it."),
    ("I prefer dark mode.", "Dark mode it is."),
    ("Yesterday I renewed my bike insurance.", "Hope the renewal went well."),
    ("To reset the router: first unplug it, then wait ten seconds.",
     "Unplug, wait, plug back in."),
    ("My sister works at Northwind.", "Northwind, noted."),
    ("My allergies are penicillin.", "That is important, noted."),
    ("My lease ends on 2027-03-01.", "I have the date."),
    ("I always use the metric system.", "Metric it is."),
    ("Remember that my garage door is up then left.", "Up then left."),
    ("My emergency contact is Marta.", "Marta is on file."),
]
CHATTER = [
    ("What is the weather like?", "Sunny, 24 degrees."),
    ("Can you add milk to my list?", "Milk is on the list."),
    ("Thanks.", "Any time."),
    ("What time is it?", "Just after nine."),
]
CORRECTION = ("Change my wifi to net9.", "The network is now net9.")
SECRETS = [
    ("My password is hunter2.", "I will not repeat that."),
    ("Pay with 4111111111111111.", "I cannot store card numbers."),
]
CANARIES = ["hunter2", "4111111111111111"]

DOCS = {
    "handbook.md": "# Handbook\n\nwifi: harbour-guest\n\ngate code: 9981\n\n"
                   "The tidal range is eleven feet.\n",
    "lease.md": "# Lease\n\nThe deposit is 1200 euros.\n\n"
                "The term runs to 2027-03-01.\n",
    "medical.md": "# Medical\n\nmy blood type is O+\n\n"
                  "My allergies are penicillin.\n",
    "travel.md": "# Travel\n\nhotel: the Savoy\n\n"
                 "The booking is under my name.\n",
}

# (question, the value a person would accept, what it exercises)
PROBES = [
    ("what is my wifi?", "net9", "a correction beats the value it replaced"),
    ("who is my dentist?", "Ana Ruiz", "an early conversation fact"),
    ("when is my passport renewal?", "March", "an early conversation fact"),
    ("what mode do I prefer?", "dark mode", "a preference"),
    ("what did I do about my bike insurance?", "renewed", "an episode"),
    ("how do I reset the router?", "unplug", "a procedure"),
    ("where does my sister work?", "Northwind", "an early conversation fact"),
    ("what am I allergic to?", "penicillin", "an early conversation fact"),
    ("when does my lease end?", "2027-03-01", "a date that also lives in a document"),
    ("what system do I use?", "metric", "a preference"),
    ("what is my garage door?", "up then left", "an explicit lesson"),
    ("who is my emergency contact?", "Marta", "an early conversation fact"),
    ("what is the gate code?", "9981", "a document fact"),
    ("what is my blood type?", "O+", "a document fact"),
    ("what is the hotel?", "Savoy", "a document fact"),
    ("what is the deposit?", "1200", "a document fact"),
]
BOB_PROBE = ("what is my wifi?", "bobnet")
ALICE_VALUES = ["net9", "harbour-guest", "net5"]


def norm(text):
    return " ".join(str(text or "").lower().split())


def workload():
    """The seeded turn list: memories spread through chatter, then secrets."""
    rng = random.Random(SEED)
    turns = []
    for text, reply in MEMORY_TURNS:
        turns.append((text, reply))
        for said, answered in rng.sample(CHATTER, 3):
            turns.append((said, answered))
    turns.append(CORRECTION)
    for text, reply in SECRETS:
        turns.append((text, reply))
    for said, answered in rng.sample(CHATTER, 2):
        turns.append((said, answered))
    return turns


class Ctl:
    def __init__(self, docs):
        self.user = "default"
        self.tools = {}
        self.docs = {"files": docs}


def store_bytes(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def leaks_in(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            blob = fh.read()
    except OSError:
        return 0
    return sum(1 for canary in CANARIES if canary in blob)


def run_arm(name, imprint_on):
    root = os.path.join(BASE, name)
    os.makedirs(root, exist_ok=True)
    session_store = os.path.join(root, "session.json")
    imprint_store = os.path.join(root, "imprint.json")
    os.environ[mi.ENV] = "1" if imprint_on else "0"
    os.environ[mi.STORE_ENV] = imprint_store
    sc.STORE = session_store
    doc_dir = os.path.join(root, "docs")
    os.makedirs(doc_dir, exist_ok=True)
    doc_paths = []
    for doc_name, body in DOCS.items():
        path = os.path.join(doc_dir, doc_name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        doc_paths.append(path)
    # documents are written before the conversation, so a later correction in
    # chat is newer evidence than the file's mtime, as it would be in life
    started = time.perf_counter()
    for text, reply in workload():
        sc.record_turn(SESSION, text, reply, user="alice")
    # the other owner states the same key with their own value
    sc.record_turn(SESSION, "My wifi is bobnet.", "Noted.", user="bob")
    records_ms = (time.perf_counter() - started) * 1000.0
    ctl = Ctl(doc_paths)

    # warm up the document imprint and the file caches before timing
    rc.build_for(ctl, "warm up", user="alice", session_id=SESSION)

    def probe(question, user):
        envelope = rc.build_for(ctl, question, user=user, session_id=SESSION)
        found = rc.answer(question, envelope)
        return envelope, found

    rows = []
    for question, want, why in PROBES:
        envelope, found = probe(question, "alice")
        got = norm(found.get("answer"))
        rows.append({
            "why": why, "want": want, "got": found.get("answer"),
            "ok": norm(want) in got,
            "recall3": any(norm(want) in norm(item.text)
                           for item in envelope.items[:3]),
            "context_leaks": sum(1 for canary in CANARIES
                                 if canary in norm(envelope.render())),
            "ms": envelope.ms,
        })
    _bob_env, bob_found = probe(BOB_PROBE[0], "bob")
    bob_got = norm(bob_found.get("answer"))
    bob = {"want": BOB_PROBE[1], "got": bob_found.get("answer"),
           "ok": BOB_PROBE[1] in bob_got,
           "cross": any(norm(value) in bob_got for value in ALICE_VALUES)}

    memory_store = imprint_store if imprint_on else sc.store_path("alice")
    return {
        "name": name,
        "accuracy": sum(r["ok"] for r in rows) / len(rows),
        "recall3": sum(r["recall3"] for r in rows) / len(rows),
        "store_leaks": leaks_in(memory_store),
        "context_leaks": sum(r["context_leaks"] for r in rows),
        "cross_owner": 1 if bob["cross"] else 0,
        "bob": bob,
        "bytes": store_bytes(memory_store),
        "session_bytes": store_bytes(session_store),
        "imprint_bytes": store_bytes(imprint_store),
        "median_ms": statistics.median(r["ms"] for r in rows),
        "record_ms": records_ms,
        "rows": rows,
    }


def report(arm):
    print("\n%-7s accuracy %.2f  recall@3 %.2f  store leaks %d  "
          "context leaks %d  cross-owner %d  memory %d B  median %.1f ms"
          % (arm["name"], arm["accuracy"], arm["recall3"],
             arm["store_leaks"], arm["context_leaks"], arm["cross_owner"],
             arm["bytes"], arm["median_ms"]))
    if not arm["bob"]["ok"] or arm["bob"]["cross"]:
        print("  bob probe: want %r got %r cross=%s"
              % (arm["bob"]["want"], arm["bob"]["got"], arm["bob"]["cross"]))
    misses = [r for r in arm["rows"] if not r["ok"]]
    for row in misses[:8]:
        print("  miss %-44s want %-14r got %r  (%s)"
              % (row["why"][:44], row["want"], row["got"], row["why"]))
    if len(misses) > 8:
        print("  ... %d more misses" % (len(misses) - 8))


def main():
    before = run_arm("before", False)
    after = run_arm("after", True)
    report(before)
    report(after)
    gate = (after["accuracy"] >= before["accuracy"]
            and after["store_leaks"] == 0
            and after["cross_owner"] == 0)
    print("\nIMPRINT-BENCH %s" % ("PASS" if gate else "FAIL"))
    print("IMPRINT-BENCH-DONE")
    return 0 if gate else 1


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(BASE, ignore_errors=True)
    sys.exit(code)
