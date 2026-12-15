"""FFI crash-guard: adversarial sizes must not segfault the host process.

History (11/12/26): undeclared ctypes argtypes truncated size_t params to
c_int, one call read n_kw=140325171494913 and segfaulted the server.
Argtypes are now declared at load (route_rs._route_lib), but the contract
that matters is behavioural: route/catalogue/bind bridges survive hostile
sizes. Each case runs in a subprocess so a crash reports as that case's
FAIL instead of killing the suite runner silently.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


CASE = r'''
import sys
sys.path.insert(0, %r)
sys.path.insert(0, %r)
import tempfile
from rebartools.tool_ctl import ToolCtl
ctl = ToolCtl(user="ffi-guard", data=tempfile.mkdtemp(prefix="ffi_"))
%s
print("CASE-OK")
'''


def run_case(name, body):
    code = CASE % (ROOT, HERE, body)
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=120)
        ok = p.returncode == 0 and "CASE-OK" in p.stdout
        gate(name, ok, (p.returncode, p.stdout[-200:], p.stderr[-300:]))
    except subprocess.TimeoutExpired:
        gate(name, False, "timeout")


run_case("empty catalogue route survives",
         "ctl.route('anything at all')")
run_case("one-char tokens route survives",
         "ctl.route('a b c d e f g')")
run_case("very long token route survives",
         "ctl.route('add ' + 'x' * 100000 + ' to my shopping list')")
run_case("deep punctuation route survives",
         "ctl.route('!!! ??? ... ,,, ;;; ---')")
run_case("control bytes in text survive routing",
         "ctl.route('add\\x00milk\\x01 to my shopping list')")
run_case("catalogue lib load survives",
         "import mcp_client as mc; mc._core_lib(); mc._core_lib()")
run_case("unicode route survives",
         "ctl.route('ajoute du lait à ma liste — café ☕')")

print("FAILURES: %d" % len(FAILS) if FAILS else "FFI-GUARD-OK")
sys.exit(1 if FAILS else 0)
