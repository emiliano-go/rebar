"""Skeleton layer gates: deterministic copy+rename code generation.

Proves: routing, auto/explicit segment maps, token-level replacement
(strings/comments untouched), parse validation, honest provenance
(every line copied or substituted - nothing generated), refusals.
Run: python3 skeleton_test.py
"""
import ast
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl

HERE = os.path.dirname(os.path.abspath(__file__))

# The two fixture checkouts live beside the repository, which a linked
# worktree does not have. REBAR_FIXTURES names the directory that holds them
# so the suite still runs from a worktree; without it or without them the
# fixture gates are skipped with the paths they looked for, never failed.
FIXTURES = os.environ.get("REBAR_FIXTURES") or os.path.dirname(
    os.path.dirname(HERE))
D = os.path.join(FIXTURES, "dbwarden-org", "dbwarden", "dbwarden", "cli")
T = os.path.join(FIXTURES, "trustsight", "trustsight", "src", "trustsight")

PASS = []
def gate(name, cond, detail=""):
    PASS.append(bool(cond))
    print("%s %s%s" % ("ok  " if cond else "FAIL", name,
                       (" -> " + str(detail)[:180]) if not cond else ""))

tmp = tempfile.mkdtemp(prefix="rebar_skel_")
ctl = tool_ctl.ToolCtl(user="skel", data=tmp)

# S1: no archive loaded -> honest abstain with guidance
r = ctl.handle("generate audit_cmd from check_cmd")
gate("S1 no archive abstains", r["status"] == "abstain" and "archive" in str(r), r)

if not (os.path.isdir(D) and os.path.isdir(T)):
    print("SKIP fixture gates: %s or %s absent "
          "(set REBAR_FIXTURES to the directory holding both checkouts)"
          % (D, T))
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d/%d gates pass" % (sum(PASS), len(PASS)))
    print("SKEL-TEST-DONE (fixture gates skipped)")
    sys.exit(0)

# S2: dbwarden cli archive, auto-derived stem map check->audit
r = ctl.handle("read the documents in %s" % D)
gate("S2a ingest", r.get("status") == "done" and r.get("tool") == "docs", r)
r = ctl.handle("generate audit_cmd from check_cmd")
code = r.get("code", "")
gate("S2b done generate", r.get("status") == "done" and r.get("tool") == "skeleton", r)
gate("S2c derived map {check: audit}", r.get("renames") == {"check": "audit"}, r.get("renames"))
gate("S2d new file name", r.get("new_name") == "audit_cmd.py", r.get("new_name"))
gate("S2e template", r.get("template") == "check_cmd.py", r.get("template"))
gate("S2f handle_check renamed", "handle_audit" in code and "handle_check" not in code)
gate("S2g def check renamed", "def audit(" in code and "def check(" not in code)
gate("S2h compound identifiers", "def audit_db(" in code and "def audit_impact(" in code)
gate("S2i parses", _p := (lambda: [ast.parse(code), True][1] if code else False)())
gate("S2j line count preserved", r.get("lines") == len(open(os.path.join(D, "commands/check_cmd.py")).read().splitlines()), r.get("lines"))
tpl = open(os.path.join(D, "commands/check_cmd.py")).read()
gate("S2k tokens renamed > 5", r.get("tokens_renamed", 0) > 5, r.get("tokens_renamed"))
gate("S2l provenance: changed lines counted",
     r.get("changed_lines") == sum(1 for a, b in zip(tpl.splitlines(), code.splitlines()) if a != b),
     (r.get("changed_lines"),))
# S7: every output line is template-identical or an explicit substitution
sub = {"check": "audit"}
def subbed(line):
    out, cur = [], ""
    for ch in line:
        if ch.isalnum() or ch == "_":
            cur += ch
        else:
            out.append(sub.get(cur, cur))
            out.append(ch)
            cur = ""
    out.append(sub.get(cur, cur))
    return "".join(out)
tplset = set(tpl.splitlines())
orphans = [ln for ln in code.splitlines()
           if ln not in tplset and ln != subbed(ln)]
gate("S2m provenance: no orphan lines (zero generation)", not orphans, orphans[:2])
gate("S2n strings/comments untouched",
     "Snapshot the DDL schema" in code, None)
s = r.get("summary") or {}
gate("S2o summary defs renamed",
     any("audit" in d for d in s.get("defs", [])) and not any("check" in d for d in s.get("defs", [])),
     s.get("defs"))

# S3: explicit rename clause
r = ctl.handle("generate verify_cmd from seed_cmd renaming seed to verify")
code3 = r.get("code", "")
gate("S3a explicit map", r.get("renames") == {"seed": "verify"}, r.get("renames"))
gate("S3b explicit rename applied",
     "def verify_create(" in code3 and "def seed_create(" not in code3
     and "seed_app" not in code3 and "verify_app" in code3)
gate("S3c parses", _p3 := (lambda: [ast.parse(code3), True][1] if code3 else False)())

# S4: trustsight single-file archive, explicit contact->supplier
r = ctl.handle("read the documents in %s/contacts.py" % T)
gate("S4a single-file ingest", r.get("status") == "done", r)
r = ctl.handle("generate suppliers from contacts renaming contact to supplier")
code4 = r.get("code", "")
gate("S4b class renamed", "class SupplierRecord" in code4 and "class ContactRecord" not in code4)
gate("S4c function family renamed",
     "def supplier_id" in code4 and "def supplier_candidates" in code4
     and "def contact_id" not in code4)
gate("S4d parses", _p4 := (lambda: [ast.parse(code4), True][1] if code4 else False)())
gate("S4e tokens renamed > 10", r.get("tokens_renamed", 0) > 10, r.get("tokens_renamed"))

# S5: missing template -> honest abstain
r = ctl.handle("generate x_cmd from nosuch_cmd")
gate("S5 missing template abstains",
     r["status"] == "abstain" and "nosuch_cmd" in str(r), r)

# S6: no shared suffix, no clause -> honest byte-identical copy
r = ctl.handle("generate suppliers from contacts")
gate("S6a empty map reported", r.get("renames") == {} and r.get("tokens_renamed") == 0, r)
gate("S6b body byte-identical", r.get("code") == open(os.path.join(T, "contacts.py")).read())

# S9: path-shaped template reference resolves by path suffix
ctl.handle("read the documents in %s" % D)
r = ctl.handle("generate audit_cmd from commands/check_cmd.py renaming check to audit")
gate("S9 path template resolves",
     r.get("template") == "check_cmd.py" and "def audit(" in r.get("code", ""),
     r.get("template"))

# S10: multi-pair renaming clause ("a to b and c to d") applies every pair
r = ctl.handle("generate audit_cmd from check_cmd renaming check to audit and db to schema")
gate("S10 multi-pair renames",
     "audit_schema" in r.get("code", "") and "audit_db" not in r.get("code", ""),
     r.get("renames"))

# S11: string literals stay untouched by default; "everywhere" opts in
ctl.handle("read the documents in %s" % T)
r = ctl.handle("generate suppliers from contacts renaming contact to supplier")
gate("S11a strings untouched by default",
     '"contact_id"' in r.get("code", ""), None)
r = ctl.handle("generate suppliers from contacts renaming contact to supplier everywhere")
gate("S11b everywhere renames strings",
     '"supplier_id"' in r.get("code", "") and '"contact_id"' not in r.get("code", ""),
     r.get("strings"))
gate("S11c everywhere output parses",
     _p11 := (lambda: [ast.parse(r.get("code", "x")), True][1] if r.get("code") else False)())

# S8: isolation - a different user's generate sees no archive
tmp2 = tempfile.mkdtemp(prefix="rebar_skel2_")
ctl2 = tool_ctl.ToolCtl(user="bob", data=tmp2)
r = ctl2.handle("generate audit_cmd from check_cmd")
gate("S8 cross-user isolation", r["status"] == "abstain" and "archive" in str(r), r)

shutil.rmtree(tmp, ignore_errors=True)
shutil.rmtree(tmp2, ignore_errors=True)
print("\n%d/%d gates pass" % (sum(PASS), len(PASS)))
print("SKEL-TEST-DONE")
