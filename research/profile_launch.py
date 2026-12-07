"""Is decode launch-bound? Batch scaling + a CUDA-graph attempt."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import load_model

dev = "cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.eval()

def bench(fn, n=20, warm=5):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n

print("--- batch scaling at T=1 (flat => launch-bound) ---")
for B in (1, 8, 32, 128):
    ids = torch.randint(1, 200, (B, 1), device=dev)
    print("  B=%-4d %7.2f ms" % (B, bench(lambda: model(ids, ids_cpu=ids.cpu()))))

print("--- CUDA graph at T=1, B=1 ---")
ids = torch.randint(1, 200, (1, 1), device=dev)
try:
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model(ids, ids_cpu=ids.cpu())
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        out = model(ids, ids_cpu=ids.cpu())
    def replay():
        g.replay()
    print("  graph replay: %7.2f ms  (%.0f tok/s)" % (bench(replay), 1000 / bench(replay)))
except Exception as exc:
    print("  graph capture failed:", type(exc).__name__, str(exc)[:120])
