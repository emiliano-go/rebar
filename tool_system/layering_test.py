"""Layering gate: imports flow downward only.

model/ (architecture) imports nothing above it. organ/ (serving)
imports model/ only - never core_py/, tools/, tool_system/ or
training/. core_py/ (engine core) imports organ/ and model/ but not
tools/. tools/ (capabilities) may import core_py/, organ/, model/.
Compatibility shims at old locations are exempt by filename (they
exist to re-export the layers below them).

This suite is the enforcement for the 10/12/26 layer split: a new
import that reaches upward fails here instead of becoming coupling.
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:180]))
    if not cond:
        fails += 1


def modules_of(path):
    tree = ast.parse(open(path).read())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out.add(a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            if n.module:
                out.add(n.module.split(".")[0])
            elif n.level:  # relative import inside a package
                out.add("." * n.level)
    return out


def py_files(*dirs):
    out = []
    for d in dirs:
        for fn in sorted(os.listdir(os.path.join(ROOT, d))):
            if fn.endswith(".py") and not fn.endswith("_test.py"):
                out.append(os.path.join(d, fn))
    return out


SHIMS = {"consumer_answer.py", "consumer_arch.py",
         "consumer_extract.py", "consumer_text.py", "ingest.py",
         "kvcache.py", "rebar_system.py"}

arch = [f for f in py_files("model") if os.path.basename(f) not in SHIMS]
bad = [(f, sorted(modules_of(os.path.join(ROOT, f))
                 & {"organ", "core_py", "tools", "rebar_mcp_server",
                    "training"}))
       for f in arch]
bad = [(f, m) for f, m in bad if m]
gate("model architecture imports nothing above it", not bad, bad[:3])

organ_files = py_files("organ") + py_files("organ/consumer")
bad = [(f, sorted(modules_of(os.path.join(ROOT, f))
                 & {"core_py", "tools", "rebar_mcp_server", "training",
                    "tool_system", "rebartools"}))
       for f in organ_files]
bad = [(f, m) for f, m in bad if m]
gate("organ imports no tool implementations", not bad, bad[:3])

bad = [(f, sorted(modules_of(os.path.join(ROOT, f))
                 & {"tools", "rebar_mcp_server"}))
       for f in py_files("core_py")]
bad = [(f, m) for f, m in bad if m]
gate("system core does not import tools", not bad, bad[:3])

bad = [(f, sorted(modules_of(os.path.join(ROOT, f))
                 & {"tool_system", "rebar_api", "api_views", "api_runtime"}))
       for f in py_files("training")]
bad = [(f, m) for f, m in bad if m]
gate("training imports no deployment surface", not bad, bad[:3])

# The tool layer is a separate repository now: enforce its side of the same
# boundary when its checkout is available. tools/ may import core_py/, organ/
# and model/, never the deployment surface. mcp_home() is the client's own
# resolution, so this gate cannot disagree with the server actually used.
try:
    from rebartools.mcp_client import mcp_home
    _mcp = mcp_home()
except Exception:
    _mcp = None
if _mcp and os.path.isdir(os.path.join(_mcp, "tools")):
    tool_files = [os.path.join("tools", fn) for fn in
                  sorted(os.listdir(os.path.join(_mcp, "tools")))
                  if fn.endswith(".py") and not fn.endswith("_test.py")]
    bad = [(f, sorted(modules_of(os.path.join(_mcp, f))
                      & {"tool_system", "rebar_api", "api_views",
                         "api_runtime"}))
           for f in tool_files]
    bad = [(f, m) for f, m in bad if m]
    gate("tool layer imports no deployment surface", not bad, bad[:3])
else:
    print("SKIP tool layer layering (rebar-mcp checkout not found)")

print("LAYERING-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
