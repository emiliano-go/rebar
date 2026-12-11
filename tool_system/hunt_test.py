"""Hunt model gates: guard flags, pair flags, honest restraint, edges.

Fixtures build a synthetic corpus (dominant with-guards, acquire/release
pairs), a planted-bug target, a 500-file corpus for the parse cap, and
use the real flask clone for the restraint gate (its 'open' usage is
bare-dominant - mixed corpora must flag nothing).
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:250]))


ROOT = "/tmp/rebar_suites/hunt"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT + "/repo", exist_ok=True)
os.makedirs(ROOT + "/corp2", exist_ok=True)
os.makedirs(ROOT + "/big", exist_ok=True)

# ---- synthetic corpus: 16 with-open functions, 12 acquire/release pairs
corpus = ['""\nCORPUS\n""\n\n']
for i in range(16):
    corpus.append(
        "def save_%d(path, payload):\n"
        "    with open(path, 'w') as handle:\n"
        "        handle.write(payload)\n\n" % i)
    corpus.append(
        "def load_%d(path):\n"
        "    with open(path) as handle:\n"
        "        return handle.read()\n\n" % i)
for i in range(12):
    corpus.append(
        "def locked_%d(store):\n"
        "    lock = store.lock\n"
        "    lock.acquire()\n"
        "    try:\n"
        "        return store.read()\n"
        "    finally:\n"
        "        lock.release()\n\n" % i)
def w(p, s):
    with open(p, "w") as fh:
        fh.write(s)


w(ROOT + "/repo/corpus_ok.py", "".join(corpus))
# filler modules so the archive-default corpus clears the 20-file bar
for i in range(20):
    w(ROOT + "/repo/mod_%02d.py" % i,
      "def filler_%d(x):\n    return x + %d\n" % (i, i))
# planted-bug target
w(ROOT + "/repo/target_bugs.py",
    'def save_report(path, text):\n'
    '    handle = open(path, "w")\n'
    '    handle.write(text)\n'
    '    return handle\n'
    '\n'
    'def safe_load(path):\n'
    '    with open(path) as handle:\n'
    '        return handle.read()\n'
    '\n'
    'def locked_send(store, msg):\n'
    '    store.lock.acquire()\n'
    '    return store.send(msg)\n')
w(ROOT + "/repo/unknown_target.py",
  "def only_unknown():\n    return zzz_mystery_fn(1)\n")
w(ROOT + "/repo/bad_target.py", "def broken(:\n")
# second corpus (same evidence, separate dir, NOT in the archive)
w(ROOT + "/corp2/corpus_ok.py", "".join(corpus))
# big corpus: 500 tiny matching files -> parse cap at 400
for i in range(500):
    w(ROOT + "/big/m_%03d.py" % i,
      "def f_%d(p):\n    with open(p) as h:\n        return h.read()\n" % i)

DATA = tempfile.mkdtemp(prefix="rebarhunt_")
ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
r = ctl.handle("read the whole repo at %s/repo" % ROOT)
gate("H0 archive loaded", r.get("status") == "done"
     and r.get("files", 0) >= 20, r)

# ---- guard + pair flags on the planted target (archive corpus default)
r1 = ctl.handle("hunt bugs in target_bugs.py")
gate("H1 done", r1.get("status") == "done"
     and r1.get("tool") == "hunt", r1)
fl = r1.get("flags") or []
gf = [f for f in fl if f.get("kind") == "guard" and f.get("ident") == "open"]
gate("H2 bare open flagged with evidence",
     len(gf) >= 1 and gf[0]["dominant"] == "with"
     and gf[0]["pct"] >= 0.9 and gf[0]["corpus_total"] >= 15
     and (gf[0].get("example") or {}).get("code"), gf[:1])
gate("H3 flag cites the target line",
     gf and "open" in gf[0]["code"] and gf[0]["line"] == 2, gf[:1])
wl = [f for f in fl if f.get("kind") == "guard" and f.get("ident") == "write"]
gate("H4 write also flagged (attr evidence)",
     len(wl) >= 1 and wl[0]["dominant"] == "with", wl[:1])
gate("H5 safe_load's with-open NOT flagged",
     not [f for f in gf if f["line"] == 6], gf)
pf = [f for f in fl if f.get("kind") == "pair"]
gate("H6 pair flag acquire/release on locked_send",
     any(f.get("ident") == "acquire" and f.get("pair") == "release"
         and f.get("func") == "locked_send" and f.get("rate") >= 0.7
         for f in pf), pf)
gate("H7 confirmed patterns listed",
     (r1.get("confirmed") or {}).get("open", 0) >= 1, r1.get("confirmed"))

# ---- against-corpus + phrase variants
r2 = ctl.handle("find anti-patterns in target_bugs.py against %s/corp2"
                % ROOT)
gate("H8 'find anti-patterns ... against' works",
     r2.get("status") == "done" and any(
         f.get("kind") == "guard" and f.get("ident") == "open"
         for f in (r2.get("flags") or [])), r2)
r2b = ctl.handle("HUNT BUGS IN target_bugs.py AGAINST %s/corp2" % ROOT)
gate("H9 case-insensitive", r2b.get("status") == "done"
     and (r2b.get("flags") or []), r2b)

# ---- honest restraint: real flask corpus is bare-dominant for open
if not os.path.isdir("/tmp/flask"):
    gate("H10 mixed real corpus flags nothing but reports (SKIP: /tmp/flask absent)",
         True)
else:
    r3 = ctl.handle("hunt bugs in target_bugs.py against /tmp/flask")
    gate("H10 mixed real corpus flags nothing but reports",
         r3.get("status") == "done" and not [f for f in (r3.get("flags") or [])
                                             if f.get("ident") == "open"]
         and r3.get("corpus_files", 0) > 0 and r3.get("parsed", 0) > 0,
         {"flags": r3.get("flags"), "cf": r3.get("corpus_files"),
          "parsed": r3.get("parsed")})

# ---- parse cap: 500-file corpus parses at most 400
r4 = ctl.handle("hunt bugs in target_bugs.py against %s/big" % ROOT)
gate("H11 parse cap sampled honestly",
     r4.get("status") == "done" and r4.get("scanned", 0) >= 500
     and r4.get("parsed", 0) == 400,
     {"scanned": r4.get("scanned"), "parsed": r4.get("parsed")})

# ---- edges and refusals
r5 = ctl.handle("hunt bugs in unknown_target.py against %s/corp2" % ROOT)
gate("H12 no corpus evidence -> honest done + note",
     r5.get("status") == "done" and r5.get("flags") == []
     and (r5.get("evidence_idents") or []) == []
     and "no corpus evidence" in (r5.get("note") or ""), r5)
r6 = ctl.handle("hunt bugs in bad_target.py")
gate("H13 non-parsing target refused", r6.get("status") == "abstain"
     and "does not parse" in str(r6.get("detail", "")), r6)
r7 = ctl.handle("hunt bugs in nosuch_target_xyz.py")
gate("H14 missing target refused", r7.get("status") == "abstain", r7)
r8 = ctl.handle("hunt bugs in target_bugs.py against /nope/xyz_dir")
gate("H15 missing corpus refused", r8.get("status") == "abstain"
     and "not a directory" in str(r8.get("detail", "")), r8)
r9 = ctl.handle("hunt bugs in the garden")
gate("H16 no hijack on garden phrase", r9.get("status") == "abstain"
     and "garden" in str(r9.get("detail", "")), r9)
gate("H17 stopword idents not mined",
     "self" not in (r1.get("idents") or []), r1.get("idents"))

# ---- renderer
txt = rebar_api.render(r1)
gate("H18 renderer shows flags with evidence",
     "FLAG" in txt and "corpus uses" in txt
     and "confirmed" in txt.lower(), txt[:400])

print("PASS %d FAIL %d" % (PASS, FAIL))
if FAIL:
    print("HUNT-TEST-FAILED")
    sys.exit(1)
print("HUNT-TEST-DONE")
