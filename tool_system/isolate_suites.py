"""One-shot: move every dev suite onto its own isolated data root.

S suites were written against the shared production workspace
(tool_data/users/default): tools10 even documents 'wipes tool_data'. Running
them as regressions has been resetting the production user's archives. This
script rewrites each suite so that:
  - DATA points at /tmp/rebar_suites/<name>/users/default (wiped at start)
  - every ToolCtl() call becomes ToolCtl(data=ROOT)

Every replacement is counted; a file with zero replacements fails the script.
"""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    "holes_test.py", "facts_test.py", "contacts_test.py",
    "injection_test.py", "tools10.py", "tool_eval.py",
    "test_registry_contract.py", "smalltalk_smoke.py",
]

OLD_DATA_A = 'DATA = os.path.join(HERE, "tool_data", "users", "default")'
OLD_DATA_B = ('DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '
              '"tool_data", "users", "default")')
OLD_DATA_C = ('DATA = os.path.join(os.path.dirname(\n        os.path.abspath'
              '(__file__)), "tool_data", "users", "default")')

fails = 0
for name in SUITES:
    path = os.path.join(HERE, name)
    src = open(path).read()
    if "rebar_suites" in src:
        print("%-26s already isolated, skipped" % name)
        continue
    root = "/tmp/rebar_suites/%s" % name.replace(".py", "")
    new_block = (
        'ROOT = "%s"  # isolated: suites never touch production workspaces\n'
        "import shutil\n"
        "shutil.rmtree(ROOT, ignore_errors=True)\n"
        'DATA = os.path.join(ROOT, "users", "default")\n'
        "os.makedirs(DATA, exist_ok=True)\n"
    ) % root

    if OLD_DATA_A in src:
        src = src.replace(OLD_DATA_A, new_block, 1)
        which = "A"
    elif OLD_DATA_B in src:
        src = src.replace(OLD_DATA_B, new_block, 1)
        which = "B"
    elif OLD_DATA_C in src:
        src = src.replace(OLD_DATA_C, new_block, 1)
        which = "C"
    else:
        print("%-26s FAIL: no DATA definition found" % name)
        fails += 1
        continue

    n_ctor = src.count("ToolCtl()")
    src = src.replace("ToolCtl()", "ToolCtl(data=ROOT)")
    if n_ctor == 0:
        print("%-26s FAIL: zero ToolCtl() calls" % name)
        fails += 1
        continue

    try:
        ast.parse(src)
    except SyntaxError as e:
        print("%-26s FAIL: syntax after patch: %s" % (name, e))
        fails += 1
        continue

    open(path, "w").write(src)
    print("%-26s isolated: DATA form %s, %d ToolCtl() -> data=ROOT"
          % (name, which, n_ctor))

print("ISOLATE-%s" % ("OK" if fails == 0 else "FAIL:%d" % fails))
sys.exit(1 if fails else 0)
