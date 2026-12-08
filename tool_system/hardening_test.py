"""Hardening suite: adversarial shapes for the copy+rename layers -
renames (keywords, shadows, camel, digits, unicode, case, values),
test-model smoke synthesis edges (async, defaults, *args, kwonly,
posonly, classes, collisions), assemble edges (relative imports,
aliases, main-guards, docstrings), scaffold edges (single file, out
collisions, caps, traversal). Every gate asserts DESIRED behavior;
failures are bugs to fix, not noise to tolerate."""
import os
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_dev
import skeleton
import rebartools.tool_ctl as tool_ctl

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:250]))


# ---------- fixture ----------
root = tempfile.mkdtemp(prefix="hard_root_")


def w(rel, content, binary=False):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb" if binary else "w",
              **({} if binary else {"encoding": "utf-8"})) as fh:
        fh.write(content)
    return p


w("shapes.py", '''"""Fixture module with every signature shape."""
DEFAULT_COLOR = "#aa3bff"


def area(w: float = 1.0, h: float = 2.0) -> float:
    return w * h


def head(s: str) -> str:
    return s[0]


async def poll(url: str) -> None:
    return None


def gather(*args, **kwargs):
    return len(args) + len(kwargs)


def bind(name: str, *, retries: int) -> int:
    return retries


def split(a: str, /, b: str) -> str:
    return a + b


def raw(x):
    return x


def user2(n: int) -> int:
    return n + 2


def readUser(path: str) -> str:
    return path


class Config:
    pass


def load(cfg: Config) -> Config:
    return cfg


def print_two(msg: str) -> None:
    print(msg)
''')
w("classes.py", '''class Widget:
    def spin(self) -> int:
        return 1
''')
w("guarded.py", '''"""Guarded fixture."""


def deco(fn):
    return fn


@deco
def run(tag: str) -> str:
    return tag


if __name__ == "__main__":
    run("x")
''')
w("gears.py", '''def turn(x: int) -> int:
    return x + 1


def ping(x: int) -> int:
    return x * 2
''')
w("comment_cov.py", '''def spin(n: int) -> int:
    return n * 3
''')
w("test_mention.py", '''from shapes import area


def test_area():
    assert area(2.0, 3.0) == 6.0
    # TODO: cover comment_cov spin later
''')
w("test_partial.py", '''from shapes import area


def test_area():
    assert area(2.0, 3.0) == 6.0
''')
w("test_collide.py", '''from gears import turn


def test_turn():
    assert turn(1) == 2


def test_ping_smoke():
    assert True
''')
w("bad.py", "def broken(:\n    pass\n")
w("util_a.py", '''"""Doc A."""
import os
import sys as system
from json import dumps


def helper(seed: int) -> int:
    return seed + 1 + len(str(os.getpid()) + str(system.maxsize)) % 1


if __name__ == "__main__":
    helper(1)
''')
w("util_b.py", '''"""Doc B."""
from json import loads


def helper(seed: int) -> int:
    return int(bool(loads("1"))) + seed
''')
w("util_c.py", '''"""Doc C."""
import sys
from json import loads


def second(seed: int) -> int:
    return seed * 2 + sys.maxsize % 1


if __name__ == "__main__":
    second(2)
''')
w("pkga/__init__.py", "")
w("pkga/modx.py", '''from . import mody
from .mody import deep


def shallow(n: int) -> int:
    return deep(n) + 1
''')
w("pkga/mody.py", '''def deep(n: int) -> int:
    return n * 2
''')
# scaffold corpora
w("corpus/template-x/src/App.jsx", "export function App() {\n  return <div>hi</div>\n}\n")
w("corpus/template-x/src/main.jsx", "import App from './App.jsx'\n")
w("corpus/template-x/index.html", "<html><body></body></html>\n")
w("corpus/template-x/package.json", '{"name": "template-x"}\n')
w("corpus/template-x/_gitignore", "node_modules\n")
w("corpus/template-x/logo.png", b"\x89PNG\r\n" + b"\x00" * 32, binary=True)
w("corpus/template-x/api.py", "class user_api:\n    def user_list(self):\n        return 'users'\n")
for i in range(401):
    w("corpus/big/big_%03d.txt" % i, "x = %d\n" % i)
w("corpus/heavy/huge.bin", b"\x00" * (600 * 1024), binary=True)
w("corpus/heavy/notes.txt", "heavy notes\n")
w("corpus/a/template-x/src/main.js", "export const v = 1\n")
w("corpus/b/template-x/src/main.js", "export const v = 2\n")

# ---------- load the archive ----------
ctl = tool_ctl.ToolCtl(user="hard", data=tempfile.mkdtemp(prefix="hard_data_"))
r0 = ctl.handle("read the whole repo at %s" % root)
files = ctl.docs["files"] if getattr(ctl, "docs", None) else None
gate("H0 archive loaded", bool(r0.get("files")) and r0.get("status") == "done",
     r0)

# ---------- R: renames in all shapes ----------
gate("R1 digit tokens rename",
     skeleton._rename_token("user2", {"user2": "client2"}) == "client2",
     skeleton._rename_token("user2", {"user2": "client2"}))

seg = skeleton.parse_renames("generate x from y renaming ReadUser to ListUsers")
gate("R2a camel pair expands to chunk segments",
     seg == {"read": "list", "user": "users"}, seg)
gate("R2b ReadUser -> ListUsers",
     skeleton._rename_token("ReadUser", seg) == "ListUsers",
     skeleton._rename_token("ReadUser", seg))
gate("R2c variant ReadUserId -> ListUsersId",
     skeleton._rename_token("ReadUserId", seg) == "ListUsersId",
     skeleton._rename_token("ReadUserId", seg))
gate("R2d documented side effect: bare read -> list",
     skeleton._rename_token("read", seg) == "list",
     skeleton._rename_token("read", seg))

src, stats = skeleton.rename_source(
    "CONTACT_ID = contact(ContactRecord)\n", {"contact": "supplier"})
gate("R8 case shapes", src == "SUPPLIER_ID = supplier(SupplierRecord)\n", src)

src, stats = skeleton.rename_source(
    "def read_user(username):\n    return read_user(username)\n",
    {"read_user": "list_users", "user": "client"})
gate("R9a whole-token beats segment", "def list_users(username):" in src, src)
gate("R9b username is one chunk, untouched", "username" in src, src)

src, stats = skeleton.rename_source("print_two('x')\n", {"print": "emit"})
gate("R12 builtin target", "emit_two('x')" in src, src)

# through the full generate pipeline
rg = ctl.handle("generate broken from shapes.py renaming user2 to class")
gate("R3 rename to keyword refused", rg.get("status") == "abstain", rg)
rg = ctl.handle("generate broken from shapes.py renaming def to lesson")
gate("R4 rename from keyword refused", rg.get("status") == "abstain", rg)
rg = ctl.handle("generate clash from shapes.py renaming head to area")
gate("R5 shadowing rename refused",
     rg.get("status") == "abstain" and "shadow" in rg.get("detail", ""),
     rg)
rg = ctl.handle("generate uni from shapes.py renaming café to coffee")
gate("R6 unicode pair unparsed, no crash",
     rg.get("status") == "done" and rg.get("renames") == {}, rg)
rg = ctl.handle("generate zone from shapes.py renaming area to area")
gate("R7 identity pair is a clean no-op",
     rg.get("status") == "done" and rg.get("tokens_renamed") == 0, rg)
rg = ctl.handle("generate pal from shapes.py renaming area to zone")
gate("R10a value pair inert on python without everywhere",
     rg.get("status") == "done" and "#aa3bff" in rg.get("code", ""), rg)
rg = ctl.handle(
    "generate pal2 from shapes.py renaming area to zone and #aa3bff to "
    "#0066ff everywhere")
gate("R10b value pair substitutes in strings with everywhere",
     rg.get("status") == "done" and "#0066ff" in rg.get("code", "")
     and "#aa3bff" not in rg.get("code", ""), rg)

pairs = " and ".join("seg%02d to new%02d" % (i, i) for i in range(30))
rg = ctl.handle("generate many from shapes.py renaming %s" % pairs)
gate("X4 thirty-pair clause parsed",
     rg.get("status") == "done" and len(rg.get("renames", {})) == 30, rg)
rg = ctl.handle("GENERATE ZONE2 FROM shapes.py renaming area to zone!")
gate("X1 command case-insensitive, X2 trailing punctuation",
     rg.get("status") == "done" and "def zone(" in rg.get("code", ""), rg)
rg = ctl.handle("generate duo from shapes.py renaming area to zone, "
                "head to tail")
gate("X3 comma-separated pairs",
     rg.get("status") == "done" and "def zone(" in rg.get("code", "")
     and "def tail(" in rg.get("code", ""), rg)

# ---------- S: test layer edges ----------
rs = ctl.handle("write tests for shapes.py")
g = rs.get("gate", {})
gate("S1 suite done", rs.get("status") == "done", rs)
gate("S2 uncovered smoke appended",
     sorted(rs.get("smoke_added", [])) == ["bind", "gather", "head",
                                           "poll", "print_two",
                                           "readUser", "split", "user2"],
     rs.get("smoke_added"))
gate("S3 honest skips (untyped + custom annotation)",
     {s["fn"]: s["reason"] for s in rs.get("smoke_skipped", [])}.get("raw",
     "").startswith("untyped") and
     any(s["fn"] == "load" for s in rs.get("smoke_skipped", [])),
     rs.get("smoke_skipped"))
gate("S4 async smoke via asyncio.run",
     "asyncio.run(poll" in rs.get("code", ""), rs.get("code", "")[:120])
gate("S5 defaults called bare", "area()" in rs.get("code", ""), "")
gate("S6 gate honestly reports the failing head smoke",
     g.get("passed", 0) >= 8 and g.get("failed", 0) == 1,
     (g.get("passed"), g.get("failed"), g.get("errors"),
      g.get("output", "")[-400:]))

rs = ctl.handle("write tests for classes.py")
gate("S7 class-only module abstains",
     rs.get("status") == "abstain" and "no public" in rs.get("detail", ""),
     rs)
rs = ctl.handle("write tests for guarded.py")
gate("S8 main-guard module: run smoke passes",
     rs.get("status") == "done" and rs.get("gate", {}).get("failed") == 0
     and "run(" in rs.get("code", ""), rs)
rs = ctl.handle("write tests for bad.py")
gate("S9 non-parsing target refused honestly",
     rs.get("status") == "abstain" and "does not parse"
     in rs.get("detail", ""), rs)
rs = ctl.handle("write tests for test_partial.py")
gate("S10 test file as target refused",
     rs.get("status") == "abstain" and "already a test"
     in rs.get("detail", ""), rs)
rs = ctl.handle("write tests for comment_cov.py")
gate("S11 comment mention counts as covered (documented)",
     rs.get("status") == "abstain" and "already referenced"
     in rs.get("detail", ""), rs)
rs = ctl.handle("write tests for gears.py")
gate("S12 smoke-name collision skipped honestly",
     rs.get("status") == "done" and
     any(s["fn"] == "ping" and "already defines" in s.get("reason", "")
         for s in rs.get("smoke_skipped", []))
     and "ping" not in rs.get("smoke_added", []), rs.get("smoke_skipped"))

# ---------- A: assemble edges ----------
ra = ctl.handle("assemble pk_all.py from pkga/modx.py and pkga/mody.py")
gate("A1 relative imports preserved and parses",
     ra.get("status") == "done" and "from . import mody"
     in ra.get("code", "") and ra.get("gate", {}).get("parses"), ra)
ra = ctl.handle("assemble mixed.py from util_a.py and util_c.py")
code = ra.get("code", "")
gate("A2 alias first-seen kept", "import sys as system" in code, code[:200])
gate("A3 overlapping from-imports merged",
     "from json import dumps, loads" in code, code[:300])
gate("A4 both main-guards kept",
     code.count('__name__ == "__main__"') == 2, code.count("__main__"))
gate("A5 docstring: first kept, rest counted",
     ra.get("docstring") is True and ra.get("dropped_docstrings") == 1, ra)
gate("A6 imports deduped",
     ra.get("imports_emitted", 99) < ra.get("imports_in_sources", 0), ra)
ra = ctl.handle("assemble coll.py from util_a.py and util_b.py")
gate("A7 name collision refused with usable advice",
     ra.get("status") == "abstain" and "helper"
     in ra.get("detail", ""), ra)
ra = ctl.handle("assemble three.py from util_a.py and util_c.py "
                "and gears.py")
gate("A8 three sources assemble", ra.get("status") == "done"
     and ra.get("blocks") >= 4, ra)
ra = ctl.handle("assemble twice.py from util_a.py and util_a.py")
gate("A9 duplicate source refused",
     ra.get("status") == "abstain" and "two distinct"
     in ra.get("detail", ""), ra)
ra = ctl.handle("assemble badsrc.py from util_a.py and bad.py")
gate("A10 non-parsing source refused",
     ra.get("status") == "abstain" and "parse" in ra.get("detail", ""), ra)
ra = ctl.handle("assemble renamed.py from util_a.py and util_c.py "
                "renaming seed to base")
gate("A11 shared renames across sources",
     ra.get("status") == "done" and ra.get("tokens_renamed", 0) >= 2
     and "def helper(base" in ra.get("code", ""), ra)

# ---------- K: scaffold edges ----------
rk = ctl.handle("scaffold solo from corpus/template-x/src/App.jsx")
gate("K1 single file points to generate",
     rk.get("status") == "abstain" and "generate"
     in rk.get("detail", ""), rk)
rk = ctl.handle("scaffold merged from corpus/a/template-x and "
                "corpus/b/template-x")
gate("K2 output collision refused",
     rk.get("status") == "abstain" and "collision"
     in rk.get("detail", ""), rk)
rk = ctl.handle("scaffold big_app from corpus/big")
gate("K3 file cap enforced",
     rk.get("status") == "abstain" and "exceeds"
     in rk.get("detail", ""), rk)
rk = ctl.handle("scaffold heavy_app from corpus/heavy")
gate("K4 oversize binary skipped and reported",
     rk.get("status") == "done" and "huge.bin" in (rk.get("skipped") or [])
     and "heavy_app/notes.txt" in (rk.get("output") or {}), rk)
rk = ctl.handle("scaffold ghost from nosuch_tree")
gate("K5 empty tree refused", rk.get("status") == "abstain", rk)
rk = ctl.handle("scaffold evil from ../etc")
gate("K6 traversal fragment matches nothing",
     rk.get("status") == "abstain", rk)
rk = ctl.handle("scaffold twice from corpus/template-x and "
                "corpus/template-x")
outs = [f.get("out") for f in rk.get("files", [])]
gate("K7 duplicate fragment does not double the tree",
     rk.get("status") == "done" and len(outs) == len(set(outs))
     and len(outs) >= 6, outs)
rk = ctl.handle("SCAFFOLD UPPER FROM corpus/template-x")
gate("K8 scaffold case-insensitive",
     rk.get("status") == "done" and any("App.jsx" in o for o in
                                        rk.get("output", {})), rk)
rk = ctl.handle("scaffold broke from corpus/template-x renaming "
                "user_list to class")
ents = {f.get("out"): f for f in rk.get("files", [])}
gate("K9 rename-break marked invalid, tree still emitted",
     rk.get("status") == "done"
     and ents.get("broke/api.py", {}).get("validated") is False,
     ents.get("broke/api.py"))
gate("K10 binary carried, gitignore renamed",
     "broke/logo.png" in (rk.get("output_b64") or {})
     and any(k.endswith("/.gitignore")
            for k in (rk.get("output") or {})),
     (list((rk.get("output_b64") or {}).keys()),
      list((rk.get("output") or {}).keys()),
      rk.get("skipped")))

print("hardening: %d pass, %d fail" % (PASS, FAIL))
print("HARDENING-DONE")
