import os, sys, time, json, shutil, tempfile, subprocess, copy, hashlib
ROOT="/home/eclipse/Documents/GitHub/rebar"; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT,"tool_system"))
os.environ.setdefault("REBAR_TOTEM","0"); os.environ.setdefault("REBAR_DECODER","0")
ART=os.path.join(ROOT,"organ","semantic_head.npz"); CKPT=os.path.join(ROOT,"models","rebar-intent-v3d.pt")
REG=os.path.join(ROOT,"tool_system","rebartools","tools_registry.json")
from organ import semantic_autotrain as at
res={}
def rec(name, v=None, **kw):
    if isinstance(v, dict):
        v=dict(v); v.update(kw)
    elif v is not None:
        v={"value": v}; v.update(kw)
    else:
        v=kw
    res[name]=v; print(name, json.dumps(v, default=str)[:700], flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda: f.read(1<<20), b""): h.update(c)
    return h.hexdigest()
# 1 full registry vs shipped artifact
full=json.load(open(REG))["tools"]
full_map=at._as_tool_map(full)
st=at.update_status(full_map, ART)
rec("default_registry_vs_shipped_artifact", {k:st.get(k) for k in ("status","missing_tools","missing_actions","missing_classes","digest_ok")})
# 1b init with autoroute flag on & default registry (temp out dir, temp artifact copy) in subprocess; kill after 4s, inspect
tmp=tempfile.mkdtemp(prefix="t2init_"); art_copy=os.path.join(tmp,"head.npz"); shutil.copyfile(ART, art_copy); out=os.path.join(tmp,"out")
env=dict(os.environ); env.update({"REBAR_SEMANTIC_AUTOROUTE":"1","REBAR_SEMANTIC_HEAD":art_copy,"REBAR_SEMANTIC_AUTOTRAIN_DIR":out,"REBAR_SEMANTIC_FALLBACK":None if False else env.get("REBAR_SEMANTIC_FALLBACK",""),"REBAR_TOTEM":"0","REBAR_DECODER":"0"})
env.pop("REBAR_SEMANTIC_FALLBACK",None)
code="import sys,tempfile,time\nsys.path.insert(0,%r);sys.path.insert(0,%r)\nfrom rebartools import tool_ctl\nctl=tool_ctl.ToolCtl(user='t',data=tempfile.mkdtemp())\nprint('INIT_DONE')\ntime.sleep(30)\n"%(ROOT,os.path.join(ROOT,"tool_system"))
t0=time.time(); p=subprocess.Popen([sys.executable,"-c",code],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
time.sleep(4); p.kill(); out_s,err_s=p.communicate(timeout=10)
files=sorted(os.listdir(out)) if os.path.isdir(out) else []
status={}
sp=os.path.join(out,"status.json")
if os.path.exists(sp): status=json.load(open(sp))
rec("autoroute_init_default_registry", elapsed=round(time.time()-t0,1), files=files, status_state=status.get("state"), status_reason=str(status.get("reasons") or status.get("error") or "")[:200], stdout=out_s.strip()[-100:], stderr=err_s.strip()[-200:])
# lock left behind after kill?
rec("autoroute_killed_lock_left", exists_lock=os.path.exists(os.path.join(out,"autotrain.lock")))

# 2 unregister-only retrain rejection
tmp2=tempfile.mkdtemp(prefix="t2unreg_"); art2=os.path.join(tmp2,"head.npz"); shutil.copyfile(ART, art2)
base=at._as_tool_map([t for t in full if t["name"] in ("books","expenses","facts","meds","meetings","shopping")])
base_no_facts={k:v for k,v in base.items() if k!="facts"}
before=sha(art2); t0=time.time()
r=at.retrain(base_no_facts, artifact_path=art2, out_dir=os.path.join(tmp2,"out"))
rec("unregister_only_retrain", status=r.get("status"), reasons=r.get("reasons"), wall=round(time.time()-t0,2), artifact_unchanged=(sha(art2)==before), missing_tools=r.get("missing_tools"), missing_classes=r.get("missing_classes"))
st2=at.update_status(base_no_facts, art2)
rec("unregister_only_update_status_after", {k:st2.get(k) for k in ("status","missing_tools","missing_classes")})

# 3 malformed registrations with flag on should not schedule
from rebartools import tool_ctl
tmp3=tempfile.mkdtemp(prefix="t2reg_")
os.environ["REBAR_SEMANTIC_AUTOROUTE"]="1"; os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"]=os.path.join(tmp3,"out"); os.environ["REBAR_SEMANTIC_HEAD"]=os.path.join(tmp3,"none.npz")
os.environ["REBAR_REGISTRY_FILE"]=os.path.join(tmp3,"reg.json")
json.dump({"tools":copy.deepcopy(full)}, open(os.environ["REBAR_REGISTRY_FILE"],"w"))
ctl=tool_ctl.ToolCtl(user="r", data=os.path.join(tmp3,"data"))
bad_specs={
 "missing_name":{"actions":["create"]},
 "bad_name_upper":{"name":"BadName","archive":"badname.json","id_prefix":"q1","actions":["create"]},
 "path_traversal":{"name":"evil","archive":"../../evil.json","id_prefix":"q2","actions":["create"]},
 "no_actions":{"name":"noact","archive":"noact.json","id_prefix":"q3","actions":[]},
}
out_before=set(os.listdir(os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"])) if os.path.isdir(os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"]) else set()
bad_res={}
for k,spec in bad_specs.items():
    t0=time.time()
    try:
        resp=ctl.register_tool(copy.deepcopy(spec))
        bad_res[k]={"status":resp.get("status"),"reason":resp.get("reason"),"s":round(time.time()-t0,3)}
    except Exception as e:
        bad_res[k]={"exception":repr(e)[:150]}
out_after=set(os.listdir(os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"])) if os.path.isdir(os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"]) else set()
rec("malformed_registrations", responses=bad_res, new_files=sorted(out_after-out_before), outside_evil_exists=any(os.path.exists(p) for p in [os.path.join(tmp3,"evil.json"),os.path.join(ROOT,"evil.json"),os.path.join(tmp3,"../../evil.json")]))
os.environ.pop("REBAR_SEMANTIC_AUTOROUTE",None); os.environ.pop("REBAR_REGISTRY_FILE",None)

# 4 brace/format injection and huge spec
spec={"name":"weirdtool","actions":["create","query"],"archive":"weird.json","id_prefix":"qz","keywords":["zzz"],"nouns":{"specific":["{__class__}","{x}","ok"],"generic":["thing"]},"fields":{"item":"keyword"},"description":"Aa {0.__class__} {item} "+("desc "*50),"phrasing":[["add {item} to my {__class__} {x} {zzz}",{"place":"in {v}"}],["{0} {1} {tool} what is in my weird",{}]]}
try:
    t0=time.time(); rows=at.synthesize_spec_examples(spec, per_action=8, include_negatives=True); dt=time.time()-t0
    rec("brace_injection_synth", n=len(rows), wall=round(dt,3), sample=[r["text"][:80] for r in rows[:5]], labels=[r["action"] for r in rows[:5]], braces_in_output=sum(1 for r in rows if "{" in r["text"] or "}" in r["text"]))
except Exception as e:
    rec("brace_injection_synth", exception=repr(e)[:250])
# huge spec synth
big=copy.deepcopy(spec); big["name"]="bigtool"; big["actions"]=["action%d"%i for i in range(200)]; big["phrasing"]=[["add {item} to bigtool %d"%i,{}] for i in range(500)]
try:
    t0=time.time(); rows=at.synthesize_spec_examples(big, per_action=8, include_negatives=False); dt=time.time()-t0
    rec("huge_spec_synth_200actions_500templates", n=len(rows), wall=round(dt,3))
except Exception as e:
    rec("huge_spec_synth_200actions_500templates", exception=repr(e)[:250])

# 5 digest stability under key/tool order
def shuffle_keys(x):
    if isinstance(x,dict): return {k:shuffle_keys(x[k]) for k in reversed(list(x))}
    if isinstance(x,list): return [shuffle_keys(v) for v in x]
    return x
m1=at._as_tool_map(full); m2=at._as_tool_map([shuffle_keys(copy.deepcopy(t)) for t in reversed(full)])
rec("digest_stability", equal=(at.registry_digest(m1)==at.registry_digest(m2)))

# 6 schedule concurrency/lock/status/failure
tmp4=tempfile.mkdtemp(prefix="t2sched_"); art4=os.path.join(tmp4,"head.npz"); shutil.copyfile(ART, art4); out4=os.path.join(tmp4,"out")
tools_missing=dict(base); tools_missing["gadgets"]={"name":"gadgets","actions":["create"],"archive":"gadgets.json","id_prefix":"zz","keywords":["gadget"],"nouns":{"specific":["sprocket"],"generic":["gadget"]},"phrasing":[["add {item} to my gadgets",{}]],"description":"Gadgets owned."}
os.makedirs(out4); open(os.path.join(out4,"autotrain.lock"),"w").write("x")
t0=time.time(); r_busy=at.schedule_update(tools_missing, artifact_path=art4, out_dir=out4)
os.utime(os.path.join(out4,"autotrain.lock"), (time.time()-7200, time.time()-7200))
r_stale=at.schedule_update(tools_missing, artifact_path=art4, out_dir=out4, gate_config={"max_new_classes":0})
time.sleep(1.0)
st_now=at.job_status(out4)
rec("schedule_lock_stale", busy=r_busy, stale_scheduled=r_stale.get("scheduled"), stale_scheduled2=bool(r_stale.get("scheduled")), after_status=st_now.get("state"), lock_exists_after=os.path.exists(os.path.join(out4,"autotrain.lock")), status_file_exists=os.path.exists(os.path.join(out4,"status.json")))

# job failure: corrupt artifact
tmp5=tempfile.mkdtemp(prefix="t2fail_"); badart=os.path.join(tmp5,"bad.npz"); open(badart,"wb").write(b"not an npz"); out5=os.path.join(tmp5,"out")
r5=at.schedule_update(tools_missing, artifact_path=badart, out_dir=out5)
time.sleep(1.0)
st5=at.job_status(out5)
rec("schedule_job_failure", scheduled=r5.get("scheduled"), state=st5.get("state"), error=str(st5.get("error") or st5.get("reasons") or "")[:150], lock_removed=not os.path.exists(os.path.join(out5,"autotrain.lock")), artifact_exists=os.path.exists(badart), artifact_bytes=open(badart,"rb").read())

# read-only out dir
tmp6=tempfile.mkdtemp(prefix="t2ro_"); out6=os.path.join(tmp6,"out"); os.makedirs(out6); os.chmod(out6,0o500)
try:
    r6=at.schedule_update(tools_missing, artifact_path=art4, out_dir=out6)
    rec("schedule_readonly_outdir_direct", result={k:(v if k!="thread" else "thread") for k,v in r6.items()})
except Exception as e:
    rec("schedule_readonly_outdir_direct", exception=repr(e)[:200])
os.chmod(out6,0o700)

# rollback
tmp7=tempfile.mkdtemp(prefix="t2rb_"); a7=os.path.join(tmp7,"a.npz"); b7=os.path.join(tmp7,"b.npz"); shutil.copyfile(ART,a7); shutil.copyfile(ART,b7)
with open(a7,"ab") as f: f.write(b"junk")
rr=at.rollback(a7, b7)
rec("rollback", status=rr.get("status"), swapped=rr.get("swapped"), restored_equals_backup=(sha(a7)==sha(b7)))

# legacy artifact without registry_digest
import numpy as np
tmp8=tempfile.mkdtemp(prefix="t2leg_"); leg=os.path.join(tmp8,"leg.npz")
with np.load(ART, allow_pickle=False) as z: arrs={k:z[k] for k in z.files}
raw=arrs["meta"]; raw=raw.item() if getattr(raw,"shape",None)==() else raw
meta=json.loads(str(raw)); meta.pop("registry_digest",None); arrs["meta"]=np.array(json.dumps(meta,sort_keys=True))
with open(leg,"wb") as fh: np.savez(fh, **arrs)
stl=at.update_status(base, leg)
rec("legacy_artifact_status", status=stl.get("status"), missing_tools=stl.get("missing_tools"), digest_ok=stl.get("status")=="up_to_date")

print("DONE")
json.dump(res, open("research/jepa/pilot/exp/matrix/t2_autotrain/results.json","w"), indent=1, default=str)
