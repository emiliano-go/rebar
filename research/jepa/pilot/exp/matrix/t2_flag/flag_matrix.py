import os, sys, subprocess, tempfile, time, json
ROOT = "/home/eclipse/Documents/GitHub/rebar"
SUB = r'''
import os, sys, time, tempfile
ROOT = %r
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_TOTEM", "0"); os.environ.setdefault("REBAR_DECODER", "0")
from rebartools import tool_ctl
ctl = tool_ctl.ToolCtl(user="t", data=tempfile.mkdtemp(prefix="t2flag_"))
print(json.dumps({"torch": "torch" in sys.modules, "semantic_route": "organ.semantic_route" in sys.modules, "autotrain": "organ.semantic_autotrain" in sys.modules}))
''' % ROOT
base = {k:v for k,v in os.environ.items() if not k.startswith("REBAR_SEMANTIC")}
base["REBAR_TOTEM"]="0"; base["REBAR_DECODER"]="0"
cases = {
 "both_off": {"REBAR_SEMANTIC_FALLBACK":None,"REBAR_SEMANTIC_AUTOROUTE":None},
 "fallback_only": {"REBAR_SEMANTIC_FALLBACK":"1","REBAR_SEMANTIC_AUTOROUTE":None},
 "autoroute_only": {"REBAR_SEMANTIC_FALLBACK":None,"REBAR_SEMANTIC_AUTOROUTE":"1","REBAR_SEMANTIC_AUTOTRAIN_DIR":tempfile.mkdtemp(prefix="t2ar_"),"REBAR_SEMANTIC_HEAD":"/nonexistent/head.npz"},
 "both_on": {"REBAR_SEMANTIC_FALLBACK":"1","REBAR_SEMANTIC_AUTOROUTE":"1","REBAR_SEMANTIC_AUTOTRAIN_DIR":tempfile.mkdtemp(prefix="t2bo_"),"REBAR_SEMANTIC_HEAD":"/nonexistent/head.npz"},
}
import json
for name, extra in cases.items():
    env = dict(base)
    for k,v in extra.items():
        if v is not None: env[k]=v
    r = subprocess.run([sys.executable, "-c", "import json\n"+SUB], env=env, capture_output=True, text=True, timeout=60)
    print(name, "rc", r.returncode, "out", r.stdout.strip()[-300:], "err", r.stderr.strip()[-200:])
