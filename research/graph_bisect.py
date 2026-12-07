import sys, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
from rebarloop_fast import load_model
dev="cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model,"slow"): model.slow = None
model.eval()

def try_capture(fn, name, args):
    try:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.no_grad():
                for _ in range(2): fn(*args)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad(): fn(*args)
        g.replay(); torch.cuda.synchronize()
        print("  %-28s CAPTURED" % name)
        return True
    except Exception as exc:
        print("  %-28s %s" % (name, str(exc)[:80]))
        return False

B,T,d = 1,1,model.d
x = torch.randn(B,T,d,device=dev)
pos = torch.arange(0,1,device=dev)
print("bisect:")
try_capture(lambda xx, pp: model.emb(torch.zeros(B,1,dtype=torch.long,device=dev)), "embedding", (x, pos))
zero_kv = (None, None)
try_capture(lambda xx: model.blocks[0](xx, pos, None, None), "block0", (x,))
try_capture(lambda xx: model.norm(xx), "final norm", (x,))
try_capture(lambda xx: torch.nn.functional.linear(model.norm(xx), model.emb.weight), "norm+head", (x,))
