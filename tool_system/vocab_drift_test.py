"""Drift gate for the generated vocab artifact (Stage 2).

1. Determinism: run the generator twice; the two outputs must be byte-identical.
2. Drift: fail if `fixtures/vocab.json` differs from a fresh build. Proof
   path: hand-edit vocab.json -> this test fails -> rebuild restores it.
3. Duplicates: the generator must reject a tool or verb declared twice.
4. Loud failure: `core_py.shared` must refuse a missing or malformed artifact
   instead of importing with empty banks. Empty banks are not a degraded mode:
   they turn every create/edit/delete request into an abstain and drop the
   required-field gate, so the failure has to be visible.
5. Completeness: every verb, question word and required-field entry carried by
   the pre-refactor literals is still in the artifact, in its original order.

Run: `.venv/bin/python tool_system/vocab_drift_test.py` (exit 0 iff green).
Hermetic: no data root touched; the fixture directory is only read, and the
failure-mode gate writes under a temp directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # core_py lives at the repo root
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import build_vocab  # noqa: E402
import core_py.shared as shared  # noqa: E402

# The vocabulary as it stood before the artifact became the only source,
# copied from `git show 66dc45f:core_py/shared.py` (the last commit whose
# fallback literals were inline; ff3430c removed them). Order is
# routing-significant, so the gate checks order too.
LEGACY = {
    "CREATE_VERBS": (
        "schedule", "book", "add", "create", "set up", "log", "record",
        "remember", "file", "open", "approve", "remind", "spend", "spent",
        "paid", "put", "toss", "grab", "blew", "took", "register", "arrange",
        "organise", "organize", "jot down", "note down", "make a note"),
    "EDIT_VERBS": (
        "move", "reschedule", "edit", "change", "push", "update", "mark",
        "flag", "tick", "rename"),
    "DELETE_VERBS": ("cancel", "delete", "remove", "drop", "scratch", "forget"),
    "QUERY_VERBS": (
        "what", "which", "show", "list", "when", "how much", "how many", "who"),
    "question_words": (
        "what", "who", "when", "where", "why", "how", "which", "whose"),
}
LEGACY_REQ_FIELDS = {"expenses": ["amount"], "meetings": ["date", "time"],
                     "meds": ["time"]}

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        fails += 1


def gate_determinism():
    first = build_vocab.render(build_vocab.build_payload(
        build_vocab.load_declarations(), build_vocab.load_tools()))
    second = build_vocab.render(build_vocab.build_payload(
        build_vocab.load_declarations(), build_vocab.load_tools()))
    gate("determinism: two fresh builds byte-identical", first == second,
         "%d bytes" % len(first))
    return first


def gate_drift(first):
    with open(build_vocab.OUT, encoding="utf-8") as f:
        cur = f.read()
    ok = cur == first
    gate("drift: checked-in artifact equals fresh build", ok,
         "" if ok else "%s differs from fresh build "
         "(hand-edited or stale; rebuild with build_vocab.py)" % build_vocab.OUT)
    return cur


def gate_duplicates():
    try:
        mod = build_vocab.load_declarations()
        tools = build_vocab.load_tools()
        build_vocab.build_payload(mod, tools + [tools[0]])
    except ValueError as err:
        gate("duplicate gate: duplicated tool declaration rejected", True, err)
    else:
        gate("duplicate gate: duplicated tool declaration rejected", False,
             "duplicated declaration accepted")


def gate_loud_failure():
    tmp = tempfile.mkdtemp(prefix="rebar_vocab_failure_")
    cases = {"missing": os.path.join(tmp, "absent.json")}
    malformed = os.path.join(tmp, "malformed.json")
    with open(malformed, "w", encoding="utf-8") as f:
        f.write("{not json")
    cases["malformed"] = malformed
    incomplete = os.path.join(tmp, "incomplete.json")
    with open(incomplete, "w", encoding="utf-8") as f:
        json.dump({"CREATE_VERBS": ["add"]}, f)
    cases["incomplete"] = incomplete
    for label, path in cases.items():
        try:
            shared._load_vocab(path)
        except RuntimeError as err:
            gate("loud failure: %s artifact rejected" % label,
                 "build_vocab.py" in str(err), err)
        else:
            gate("loud failure: %s artifact rejected" % label, False,
                 "artifact accepted")

    # End to end: a tree with the engine but no artifact must fail on import.
    tree = os.path.join(tmp, "tree")
    os.makedirs(tree)
    os.symlink(os.path.join(ROOT, "core_py"), os.path.join(tree, "core_py"))
    env = dict(os.environ, PYTHONPATH=tree, REBAR_TOTEM="0")
    proc = subprocess.run([sys.executable, "-c", "import core_py.shared"],
                          cwd=tree, env=env, capture_output=True, text=True)
    gate("loud failure: import without artifact exits nonzero",
         proc.returncode != 0, "exit %d" % proc.returncode)
    last = (proc.stderr.strip().splitlines() or [""])[-1]
    gate("loud failure: import error names build_vocab.py",
         "build_vocab.py" in proc.stderr, last)


def gate_completeness():
    with open(build_vocab.OUT, encoding="utf-8") as f:
        art = json.load(f)
    for bank, old in LEGACY.items():
        new = art.get(bank, [])
        pos, missing = 0, []
        for word in old:
            try:
                pos = new.index(word, pos) + 1
            except ValueError:
                missing.append(word)
        gate("completeness: legacy %s preserved in order" % bank,
             not missing, "missing=%r" % missing)
    got = art.get("req_fields", {})
    wrong = {k: {"want": v, "got": got.get(k)}
             for k, v in LEGACY_REQ_FIELDS.items() if got.get(k) != v}
    gate("completeness: legacy req_fields preserved", not wrong, wrong)
    wired = {
        "CREATE_VERBS": shared.CREATE_VERBS == tuple(art["CREATE_VERBS"]),
        "EDIT_VERBS": shared.EDIT_VERBS == tuple(art["EDIT_VERBS"]),
        "DELETE_VERBS": shared.DELETE_VERBS == tuple(art["DELETE_VERBS"]),
        "QUERY_VERBS": shared.QUERY_VERBS == tuple(art["QUERY_VERBS"]),
        "question_words": shared._QUESTION_WORDS == tuple(art["question_words"]),
        "req_fields": shared.REQ_FIELDS == {k: list(v) for k, v in got.items()},
    }
    gate("completeness: shared.py reads every bank from the artifact",
         all(wired.values()), [k for k, ok in wired.items() if not ok])


def gate_edit_verbs_pinned():
    """EDIT_VERBS is a closed bank: the nine historical verbs plus "rename".

    "rename" was added with its evidence: "Rename the Pablo contact to Pablito"
    had no edit verb, so it fell through to the file lane and was refused
    with a file-path message. Any further edit verb needs the same kind of
    documented request that fails without it.

    "set" was in this bank with no commit or changelog entry explaining it.
    Probed against a throwaway ToolCtl it duplicated verbs that already work
    ("mark milk as bought", "change my wifi to net7", "update the inventory
    count") and it turned a CREATE-shaped request into an EDIT of an existing
    record: "set a meeting for friday at 3pm" proposed editing the seeded
    meeting instead of abstaining, while without "set" the same sentence
    abstains no_action. No documented request (docs/ or the registry verbs)
    needs it, so it was removed. A new edit verb must come with a documented
    request that fails without it - add it here together with that evidence,
    never by editing the bank alone.
    """
    art = json.load(open(build_vocab.OUT, encoding="utf-8"))
    got = tuple(art.get("EDIT_VERBS", ()))
    gate("edit verbs: bank pinned to the nine historical verbs",
         got == LEGACY["EDIT_VERBS"], "got=%r" % (got,))


def gate_no_verb_phrase_prefix():
    """An edit verb that is the first word of a create phrase is a trap.

    "set" (edit) and "set up" (create) both hit at position 0, so which action
    wins depended only on the order the classifier tries the banks in. Pin the
    ambiguity out instead of relying on that order.
    """
    art = json.load(open(build_vocab.OUT, encoding="utf-8"))
    edits = art.get("EDIT_VERBS", [])
    creates = [v for v in art.get("CREATE_VERBS", []) if " " in v]
    clashes = [(e, c) for e in edits for c in creates
               if c.startswith(e + " ")]
    gate("edit verbs: none is the first word of a create phrase",
         not clashes, "clashes=%r" % (clashes,))


def gate_sidecar(text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with open(build_vocab.HASH_OUT, encoding="utf-8") as f:
        side = f.read().split()[0]
    gate("sidecar: vocab.json.sha256 matches the artifact", side == digest,
         "sidecar=%s artifact=%s" % (side[:12], digest[:12]))


def main():
    first = gate_determinism()
    cur = gate_drift(first)
    gate_duplicates()
    gate_loud_failure()
    gate_completeness()
    gate_edit_verbs_pinned()
    gate_no_verb_phrase_prefix()
    gate_sidecar(cur)
    print("FAILS: %d" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
