"""Big-repo battery: two large Python codebases through the docs layer.

Both repos trip the documents-only heuristic (>=100 doc files), so 'Read
<repo>' means their documentation corpus. Gates are grep-verified ground
truth; every miss is printed with the model's actual answer for eyeballing.

Run: REBAR_TOTEM=0 python3 bigrepo_test.py
"""
import os
import sys
import time
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rebartools.tool_ctl import ToolCtl

REPOS = [
    ("dbwarden", os.path.join(os.path.dirname(os.path.dirname(HERE)), "dbwarden-org", "dbwarden"), [
        ("doc", "find the document that talks about the architecture deep dive",
         ["architecture-deep-dive"]),
        ("doc", "which file talks about the glossary", ["glossary"]),
        ("doc", "find the document that talks about observability",
         ["observability"]),
        ("whatis", "what is dbwarden", ["declarative schema compiler"]),
        ("verify", "is it true that you declare the schema you want in your "
                   "sqlalchemy models", ["yes", "you declare the schema"]),
        ("verify", "is it true that it compiles model definitions into "
                   "reviewable sql migrations",
         ["yes", "compiles model definitions"]),
    ]),
    ("trustsight", os.path.join(os.path.dirname(os.path.dirname(HERE)), "trustsight", "trustsight"), [
        ("doc", "find the document that talks about the threat model",
         ["threat-model"]),
        ("doc", "which file talks about release signing", ["release-signing"]),
        ("doc", "find the document that talks about deception", ["deception"]),
        ("whatis", "what is trustsight",
         ["immune-inspired security intelligence", "immune system"]),
        ("verify", "is it true that trustsight is the instrument panel",
         ["yes", "instrument panel"]),
        ("verify", "is it true that it audits pkgbuild updates",
         ["yes", "audits pkgbuild"]),
    ]),
]


def classify(r, expected):
    if r.get("tool") == "docs" and r.get("action") == "query":
        v = (str(r.get("value", "")) + " " + str(r.get("source", ""))).lower()
        if r.get("status") == "conflict":
            return "CONFLICT", v
        if any(e in v for e in expected):
            return "ok", v
        return "WRONG", v
    note = ""
    if r.get("detail"):
        note = " (%s)" % r["detail"][:100]
    return "ABSTAIN", "%s/%s%s" % (r.get("status"), r.get("reason", ""), note)


def main():
    n = ok = wrong = abst = conflict = 0
    for name, path, qs in REPOS:
        data = tempfile.mkdtemp(prefix="bigrepo_")
        ctl = ToolCtl(user="br", data=data)
        t0 = time.time()
        ing = ctl.handle("read the documents in %s" % path)
        dt = time.time() - t0
        print("### %s ingest: %s (%.0fs)" % (name, {
            "status": ing.get("status"), "files": ing.get("files"),
            "bytes": ing.get("bytes"),
            "documents_only": ing.get("documents_only"),
            "note": ing.get("note", ""), "skipped": len(ing.get("skipped", []))},
            dt))
        if ing.get("status") != "done":
            print("   INGEST FAILED:", ing)
            continue
        c_ok = c_wrong = c_abst = c_conf = 0
        for kind, q, expected in qs:
            n += 1
            cls, v = classify(ctl.handle(q), expected)
            if cls == "ok":
                ok += 1
                c_ok += 1
            elif cls == "WRONG":
                wrong += 1
                c_wrong += 1
            elif cls == "CONFLICT":
                conflict += 1
                c_conf += 1
            else:
                abst += 1
                c_abst += 1
            print("   %-5s %-5s %-48s -> %s" % (kind, cls, q[:46], v[:130]))
        print("   %s: ok %d / wrong %d / conflict %d / abstain %d" %
              (name, c_ok, c_wrong, c_conf, c_abst))
    print("TOTAL questions %d: ok %d wrong %d conflict %d abstain %d" %
          (n, ok, wrong, conflict, abst))
    print("BIGREPO-TEST-DONE")


main()
