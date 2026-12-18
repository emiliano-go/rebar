"""The organisation phrasing layer: what may cross from a person to a group.

Doctrine under test:
- precedence is records, then the person, then the organisation, then the sets
  in code; the sets in code are a starting point and never the ceiling
- a word that names a value anywhere in the data root never promotes, because
  this layer is exactly what tells the copy gate a dropped word was filler
- a group needs several people, not several uses by one person
- promotion records counts and lineage, never request text
- revocation takes effect on the next turn, not the next restart
- with no organisation configured the layer is absent, not empty
"""
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.capture as capture
# The organisation layer's rules are engine rules, so this suite opens the
# engine in process (the proxy would need every private helper on its strict
# allowlist). O8 still exercises the operator CLI, which crosses the wire.
import rebartools.tool_ctl as _proxy
try:
    import engine_inproc as tool_ctl
except Exception:  # pragma: no cover - a checkout without the engine
    tool_ctl = _proxy

ROOT = tempfile.mkdtemp(prefix="rebar_org_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_STATE"] = os.path.join(ROOT, "state.json")
# O8/O11 run the operator CLI, which crosses the MCP wire: consolidation and
# metrics are organisation-wide operations, so this suite declares itself an
# organisation server for the proxy (the in-process half needs no switch).
os.environ.setdefault("REBAR_MCP_ALLOW_CROSS_USER", "1")


def org(name):
    if name is None:
        os.environ.pop("REBAR_ORG", None)
    else:
        os.environ["REBAR_ORG"] = name


def ctl(user="default", root=None):
    return tool_ctl.ToolCtl(user=user, data=root or ROOT)


def rows_with(words, users, uses_each=1):
    """Accepted repairs that dropped `words`, attributed to `users`.

    The wrapper tokens are two letters so the dropped-word rule skips them:
    what is left in the difference is exactly the words under test.
    """
    text = "zz " + " ".join(words) + " 20 lunch"
    out = []
    for u in users:
        for _ in range(uses_each):
            out.append({"verdict": "accepted", "text": text,
                        "proposal": "zz 20 lunch", "user": u})
    return out


def words_in(rep):
    return [c["word"] for c in rep.get("candidates") or []]


def check(n, ok, why=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", n, why))
    return 0 if ok else 1


fails = 0

# O1: the layer is read after the person and before the sets in code
org("acme")
c = ctl("ana")
before = c._copy_ok("zz kindly 20 lunch", "zz 20 lunch")
c._org_save({"kindly": {"users": 3, "uses": 6, "first": "2026-12-01",
                        "last": "2026-12-08",
                        "lineage": ["ana", "bo", "cy"]}})
after = c._copy_ok("zz kindly 20 lunch", "zz 20 lunch")
c._phrasing_add("aside")
person = c._copy_ok("zz aside 20 lunch", "zz 20 lunch")
neither = c._copy_ok("zz mystify 20 lunch", "zz 20 lunch")
fails += check("O1 precedence person then org then code",
               before is False and after is True and person is True
               and neither is False,
               str([before, after, person, neither,
                    sorted(c._phrasing_keep())])[:160])

# O2: a word that names a value is never a candidate, whoever typed it
c = ctl("ana")
c.handle("add zylex to my shopping list")
c.handle("confirm")          # an unknown noun asks before it joins the list
rep = c.consolidate(rows=rows_with(["sorely", "zylex", "abc123"],
                                   ["ana", "bo", "cy"], 3))
fails += check("O2 value words never promote", words_in(rep) == ["sorely"],
               str(words_in(rep))[:160])

# O3: a group needs people, not uses
two = c.consolidate(rows=rows_with(["gruffly"], ["ana", "bo"], 5))
three = c.consolidate(rows=rows_with(["gruffly"], ["ana", "bo", "cy"], 2))
fails += check("O3 three people, not ten uses",
               words_in(two) == [] and words_in(three) == ["gruffly"],
               str([two.get("candidates"), three.get("candidates")])[:160])

# O4: promotion records counts and lineage, and never the request text
prom = c.promote_word("gruffly")
raw = open(c._org_phrasing_path()).read()
ent = c._org_entries().get("gruffly") or {}
fails += check("O4 counts and lineage, no text",
               prom.get("ok") is True and ent.get("users") == 3
               and ent.get("uses") == 6
               and ent.get("lineage") == ["ana", "bo", "cy"]
               and "20 lunch" not in raw and "zz" not in raw,
               str([prom, ent, raw[:120]])[:200])

# O5: revocation is immediate
kept = c._copy_ok("zz gruffly 20 lunch", "zz 20 lunch")
c.revoke_word("gruffly")
gone = c._copy_ok("zz gruffly 20 lunch", "zz 20 lunch")
fails += check("O5 revocation is immediate",
               kept is True and gone is False, str([kept, gone])[:120])

# O6: with no organisation the layer is absent, not empty
ROOT2 = tempfile.mkdtemp(prefix="rebar_org_none_")
org(None)
os.environ["REBAR_STATE"] = os.path.join(ROOT2, "state.json")
c2 = ctl("ana", root=ROOT2)
norep = c2.consolidate(rows=rows_with(["gruffly"], ["ana", "bo", "cy"], 3))
fails += check("O6 no org is absent, not empty",
               c2._org_name() is None and norep.get("written") is None
               and "no org configured" in str(norep.get("reason"))
               and not os.path.isdir(os.path.join(ROOT2, "orgs")),
               str([c2._org_name(), norep.get("reason"),
                    os.path.isdir(os.path.join(ROOT2, "orgs"))])[:160])

# O7: every verdict the engine journals is a verdict the journal accepts
_roots = [os.path.dirname(_proxy.__file__),
           os.path.join(os.path.dirname(os.path.dirname(
               os.path.dirname(_proxy.__file__))), "core_py"),
           os.path.join(os.path.dirname(os.path.dirname(
               os.path.dirname(_proxy.__file__))), "tools")]
_roots = [d for d in _roots if os.path.isdir(d)]
src = "".join(open(os.path.join(d, f)).read()
              for d in _roots for f in os.listdir(d) if f.endswith('.py'))
used = set(re.findall(
    r'_capture_event\(text,\s*r\.get\("reason"\),\s*"([a-z_]+)"', src))
fails += check("O7 every captured verdict is known",
               bool(used) and used <= set(capture.VERDICTS),
               str(sorted(used - set(capture.VERDICTS)))[:160])

# O8: the operator command runs
os.environ["REBAR_STATE"] = os.path.join(ROOT, "state.json")
os.environ["REBAR_DATA_ROOT"] = ROOT
org("acme")
import rebar_cli
rc = rebar_cli.main(["consolidate", "--list"])
fails += check("O8 the operator command runs", rc == 0, str(rc))

# O9: forgetting is enforced on read, so a word nobody needed for 180 days
# stops excusing a drop immediately, and the operator scan is housekeeping on
# top of that, not the mechanism
org("acme")
c = ctl("ana")
c._org_save({"quibbly": {"users": 3, "uses": 6, "first": "2025-01-01",
                         "last": "2025-01-01", "lineage": ["a", "b", "c"]},
             "freshword": {"users": 3, "uses": 6, "first": "2026-12-01",
                           "last": "2026-12-01",
                           "lineage": ["a", "b", "c"]}})
live = c._org_phrasing_get()
before = c._copy_ok("zz quibbly 20 lunch", "zz 20 lunch")
kept_ok = c._copy_ok("zz freshword 20 lunch", "zz 20 lunch")
gone = c._org_prune()
after = c._copy_ok("zz quibbly 20 lunch", "zz 20 lunch")
fails += check("O9 an expired word stops excusing",
               "freshword" in live and "quibbly" not in live
               and before is False and kept_ok is True
               and gone == 1 and after is False
               and "quibbly" not in c._org_entries(),
               str([sorted(live), before, kept_ok, gone, after])[:180])

# O10: the metrics report counts what is on disk and carries no request text
m = c.metrics()
blob = json.dumps(m)
fails += check("O10 metrics count the learning",
               m["records_total"] >= 1 and m["org_words"] == 1
               and m["journal_rows"] == 0 and "shopping" in m["records"]
               and "quibbly" not in blob and "zz" not in blob,
               str({k: m[k] for k in ("records_total", "org_words",
                                      "journal_rows")})[:180])

# O11: the metrics command runs
rc = rebar_cli.main(["metrics"])
fails += check("O11 the metrics command runs", rc == 0, str(rc))

print("ORG-TEST-DONE fails=%d" % fails)
sys.exit(1 if fails else 0)
