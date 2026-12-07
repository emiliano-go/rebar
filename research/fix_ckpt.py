import sys, torch
w = torch.load("/data/ornith-byte/runs/ro_next2.pt", map_location="cpu", weights_only=False)
o = torch.load("/data/ornith-byte/rebar8_v7.pt", map_location="cpu", weights_only=False)
w["arm_kw"] = o.get("arm_kw"); w["arch"] = o.get("arch", "Rebar7"); w["gates"] = o.get("gates")
torch.save(w, "/data/ornith-byte/runs/ro_next2_fixed.pt")
print("fixed: arm_kw", w["arm_kw"], "gates", w["gates"])
