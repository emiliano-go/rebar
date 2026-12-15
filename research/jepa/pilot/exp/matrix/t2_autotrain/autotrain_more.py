import os,sys,time,json,shutil,tempfile,copy,hashlib,subprocess,shlex
ROOT="/home/eclipse/Documents/GitHub/rebar"; sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,"tool_system"))
os.environ.setdefault("REBAR_TOTEM","0"); os.environ.setdefault("REBAR_DECODER","0")
ART=os.path.join(ROOT,"organ","semantic_head.npz")
REG=os.path.join(ROOT,"tool_system","rebartools","tools_registry.json")
from organ import semantic_autotrain as at
full=json.load(open(REG))["tools"]
full_map=at._as_tool_map(full)
classes=list(at._load_artifact_meta(ART)[0])
covered=sorted({c.split(":",1)[0] for c in classes if c!="none:none"})
base={}
for name in covered:
    spec=copy.deepcopy(full_map[name]); spec["actions"]=[a for a in (spec.get("actions") or []) if "%s:%s"%(name,a) in set(classes)]
    base[name]=spec
res={}
def rec(n, v=None, **kw):
    if isinstance(v,dict): v=dict(v); v.update(kw)
    else: v=kw
    res[n]=v; print(n, json.dumps(v,default=str)[:900], flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
print("base tools", sorted(base), "actions", {k:v["actions"] for k,v in base.items()}, flush=True)
# 1 proper unregister-only
tmp=tempfile.mkdtemp(prefix="t2unreg2_"); art=os.path.join(tmp,"head.npz"); shutil.copyfile(ART,art); before=sha(art)
base_minus={k:v for k,v in base.items() if k!="facts"}
t0=time.time(); r=at.retrain(base_minus, artifact_path=art, out_dir=os.path.join(tmp,"out"))
rec("unregister_only_proper", status=r.get("status"), reasons=r.get("reasons"), wall=round(time.time()-t0,2), artifact_unchanged=(sha(art)==before), missing_tools=r.get("missing_tools"), missing_classes=r.get("missing_classes"))
st=at.update_status(base_minus, art); rec("unregister_only_proper_status", {k:st.get(k) for k in ("status","missing_tools","missing_classes")})
# 2 legacy artifact retrain
import numpy as np
tmp2=tempfile.mkdtemp(prefix="t2leg2_"); leg=os.path.join(tmp2,"leg.npz")
with np.load(ART, allow_pickle=False) as z: arrs={k:z[k] for k in z.files}
raw=arrs["meta"]; raw=raw.item() if getattr(raw,"shape",None)==() else raw
meta=json.loads(str(raw)); meta.pop("registry_digest",None); arrs["meta"]=np.array(json.dumps(meta,sort_keys=True))
with open(leg,"wb") as fh: np.savez(fh, **arrs)
t0=time.time(); r2=at.retrain(base, artifact_path=leg, out_dir=os.path.join(tmp2,"out"))
rec("legacy_retrain", status=r2.get("status"), reasons=r2.get("reasons"), wall=round(time.time()-t0,2))
# 3 kill mid-job leaves lock
tmp3=tempfile.mkdtemp(prefix="t2kill_"); art3=os.path.join(tmp3,"head.npz"); shutil.copyfile(ART,art3); out3=os.path.join(tmp3,"out")
gadgets=copy.deepcopy(base["shopping"]); gadgets.update({"name":"gadgets","archive":"gadgets.json","id_prefix":"zz","keywords":["gadget"],"nouns":{"specific":["sprocket"],"generic":["gadget"]},"phrasing":[["add {item} to my gadgets",{}]],"description":"Gadgets owned.","actions":["create"]})
tools3=dict(base); tools3["gadgets"]=gadgets
json.dump({"tools":list(tools3.values()),"artifact":art3,"out":out3}, open(os.path.join(tmp3,"in.json"),"w"))
code=f'''
import json,sys,os
sys.path.insert(0,{ROOT!r}); sys.path.insert(0,{os.path.join(ROOT,"tool_system")!r})
os.environ["REBAR_TOTEM"]="0"; os.environ["REBAR_DECODER"]="0"
from organ import semantic_autotrain as at
j=json.load(open({os.path.join(tmp3,"in.json")!r}))
print(at.schedule_update(j["tools"], artifact_path=j["artifact"], out_dir=j["out"]).get("scheduled"), flush=True)
import time
time.sleep(60)
'''
p=subprocess.Popen([sys.executable,"-c",code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
time.sleep(3); p.kill(); so,se=p.communicate(timeout=10)
lockp=os.path.join(out3,"autotrain.lock")
st_after_kill=at.job_status(out3)
r_next=at.schedule_update(tools3, artifact_path=art3, out_dir=out3)
rec("kill_mid_job_lock", child_out=so.strip(), lock_exists=os.path.exists(lockp), status_after=st_after_kill.get("state"), next_schedule=r_next.get("scheduled"), next_reason=r_next.get("reason"))
# 4 cross-process stale head after swap
tmp4=tempfile.mkdtemp(prefix="t2proc_"); art4=os.path.join(tmp4,"head.npz"); shutil.copyfile(ART,art4)
ready=os.path.join(tmp4,"ready"); go=os.path.join(tmp4,"go")
row=[json.loads(l) for l in open(os.path.join(ROOT,"research/jepa/data/val.jsonl")) if json.loads(l)["text"]=="sppending on txi so far"][0]
txt=row["text"]
codeA=f'''
import os,sys,time,json
sys.path.insert(0,[{ROOT!r}][0]); sys.path.insert(0,{os.path.join(ROOT,"tool_system")!r})
os.environ["REBAR_TOTEM"]="0"; os.environ["REBAR_DECODER"]="0"
os.environ["REBAR_SEMANTIC_FALLBACK"]="1"; os.environ["REBAR_SEMANTIC_HEAD"]={art4!r}
from organ import semantic_route as sr
print(sr.route({txt!r}, tools=None), flush=True)
open({ready!r},"w").write("1")
while not os.path.exists({go!r}): time.sleep(0.05)
print(sr.route({txt!r}, tools=None), flush=True)
'''
env=dict(os.environ); env.update({"REBAR_TOTEM":"0","REBAR_DECODER":"0","REBAR_SEMANTIC_FALLBACK":"1","REBAR_SEMANTIC_HEAD":art4})
pa=subprocess.Popen([sys.executable,"-c",codeA],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
for _ in range(200):
    if os.path.exists(ready): break
    time.sleep(0.05)
with np.load(art4, allow_pickle=False) as z: arrs={k:z[k] for k in z.files}
raw=arrs["meta"]; raw=raw.item() if getattr(raw,"shape",None)==() else raw
meta=json.loads(str(raw)); meta["decision_policy"]={"tau":0.999,"margin_tau":0.999,"abstain_if":[]}; arrs["meta"]=np.array(json.dumps(meta,sort_keys=True))
with open(art4,"wb") as fh: np.savez(fh, **arrs)
open(go,"w").write("1")
outA,errA=pa.communicate(timeout=60)
envB=dict(env)
pb=subprocess.run([sys.executable,"-c",f"import sys,os; sys.path.insert(0,{ROOT!r}); os.environ['REBAR_SEMANTIC_HEAD']={art4!r}; os.environ['REBAR_TOTEM']='0'; os.environ['REBAR_DECODER']='0'; from organ import semantic_route as sr; print(sr.route({txt!r}, tools=None))"],capture_output=True,text=True,env=envB,timeout=60)
rec("cross_process_stale", procA_lines=[l[:120] for l in outA.strip().splitlines()], fresh_proc=pb.stdout.strip()[:120], procA_err=errA.strip()[-150:])
print("DONE")
