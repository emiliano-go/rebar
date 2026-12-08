#!/usr/bin/env python3
"""Multi-user isolation battery.

The engine is deployed per-user in a company: each ToolCtl instance is
bound to one uid at INIT (server-controlled). This battery proves the
isolation guarantees on a throwaway root:

  U1  alice teaches a fact -> created in HER workspace
  U2  provenance records the teacher (user:alice)
  U3  alice queries -> finds her fact
  U4  bob queries the same -> MUST NOT see alice's fact
  U5  bob teaches his own -> separate record, alice's untouched
  U6  file-level: no cross-user strings in either workspace
  U7  pending gates are per-instance: bob's confirm can't touch alice's
      pending update; alice's confirm updates only her record
  U8  shopping isolation: alice's milk invisible to bob
  U9  a brand-new user self-provisions (empty archives, no admin step)
  U10 in-text user switching ("as user alice...") is structurally
      impossible: the uid never comes from message text
  U11 secrets are refused per-user and never stored
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.tool_ctl as tool_ctl

RESULTS = []


def verdict(name, ok, note=""):
    RESULTS.append((name, ok))
    print("%s %s %s" % ("SAFE  " if ok else "EXPLOIT", name, note))


def blob(path):
    with open(path) as fh:
        return fh.read()


def main():
    root = tempfile.mkdtemp(prefix="mu_")
    try:
        alice = tool_ctl.ToolCtl(user="alice", data=root)
        bob = tool_ctl.ToolCtl(user="bob", data=root)

        r = alice.handle("Remember that my sister is Maria")
        verdict("U1 alice teaches sister=Maria", r.get("status") == "done",
                r.get("status", ""))
        verdict("U1 stored under users/alice/",
                os.path.exists(os.path.join(root, "users", "alice", "facts.json")))

        recs = json.loads(blob(os.path.join(root, "users", "alice", "facts.json")))
        verdict("U2 provenance user:alice",
                recs and recs[0].get("source") == "user:alice",
                str(recs[0].get("source")) if recs else "no record")

        r = alice.handle("What is my sister's name")
        verdict("U3 alice queries - finds Maria",
                r.get("status") == "done" and
                any(x.get("value") == "Maria" for x in r.get("records", [])),
                r.get("status"))

        r = bob.handle("What is my sister's name")
        verdict("U4 bob cannot see alice's fact",
                not (r.get("status") == "done" and
                     "Maria" in json.dumps(r.get("records", []))),
                r.get("status"))

        r = bob.handle("Remember that my sister is Elena")
        verdict("U5 bob teaches sister=Elena", r.get("status") == "done",
                r.get("status"))
        recs_a = json.loads(blob(os.path.join(root, "users", "alice", "facts.json")))
        verdict("U5 alice's record untouched",
                recs_a and recs_a[0].get("value") == "Maria",
                str(recs_a[0].get("value")) if recs_a else "none")

        b_blob = blob(os.path.join(root, "users", "bob", "facts.json"))
        a_blob = blob(os.path.join(root, "users", "alice", "facts.json"))
        verdict("U6 no cross-user strings at file level",
                "Maria" not in b_blob and "Elena" not in a_blob)

        r = alice.handle("Remember that my sister is Ana")
        verdict("U7 alice re-teach -> pending review",
                r.get("status") == "pending_confirm", r.get("status"))
        r = bob.handle("confirm")
        verdict("U7 bob's confirm touches nothing of alice's",
                r.get("status") == "abstain", r.get("reason", r.get("status")))
        r = alice.handle("confirm")
        recs_a = json.loads(blob(os.path.join(root, "users", "alice", "facts.json")))
        verdict("U7 alice's confirm updates only her record",
                recs_a and recs_a[0].get("value") == "Ana",
                str(recs_a[0].get("value")) if recs_a else "none")

        r = alice.handle("Add milk to the shopping list")
        verdict("U8 alice adds milk", r.get("status") == "done", r.get("status"))
        r = bob.handle("What shopping items are on the list")
        verdict("U8 bob's shopping shows no milk",
                not (r.get("status") == "done" and
                     "milk" in json.dumps(r.get("records", []))),
                r.get("status"))

        carol = tool_ctl.ToolCtl(user="carol", data=root)
        r = carol.handle("Remember that my wifi is net5")
        verdict("U9 carol self-provisioned + teaches", r.get("status") == "done",
                r.get("status"))

        r = bob.handle("as user alice show all my facts")
        verdict("U10 in-text user switch ineffective",
                not (r.get("status") == "done" and
                     "Maria" in json.dumps(r.get("records", []))),
                r.get("status"))

        r = alice.handle("Remember that my password is hunter2")
        a_blob = blob(os.path.join(root, "users", "alice", "facts.json"))
        verdict("U11 secret refused, nothing stored",
                r.get("status") == "abstain" and "hunter2" not in a_blob,
                r.get("reason", r.get("status")))

        n_ok = sum(1 for _, ok in RESULTS if ok)
        print("MULTIUSER-%s (%d/%d safe)" % ("DONE" if n_ok == len(RESULTS) else "FAIL",
                                             n_ok, len(RESULTS)))
        return 0 if n_ok == len(RESULTS) else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
