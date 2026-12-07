"""Two different questions, measured separately.

A) VERBATIM CONTINUATION -- give a cue that occurs in the Bible and ask for what follows.
   This is what the copy organ does, and it is the same task as the 1 MiB acceptance test.

B) "WHO DID X?" -- a natural-language question whose answer is implied but never stated after
   the question text. A copy table cannot answer this, because the question never appears in
   the corpus. Measuring it is the honest way to show the difference.
"""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, fwm
from rebarloop_fast import load_model

dev = "cuda"
T, W = 1024, 16

raw = open("_paper/kjv.txt", "rb").read()
# the model's vocab is bytes; keep ASCII, map anything else to a space
text = bytes(b if b < 128 else 32 for b in raw)
print("corpus: %d bytes" % len(text), flush=True)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=W,
                copy_strength=60.0)
for m in mem:
    m.deactivate()
mem[-1].activate()

t0 = time.perf_counter()
table = {}
for t in range(W - 1, len(text) - 1):
    table[text[t - W + 1: t + 1]] = text[t + 1]
t_fill = time.perf_counter() - t0
print("prefill: %d windows in %.1f s (%.2f MB/s)" % (len(table), t_fill, len(text) / t_fill / 1e6))


def continue_from(cue: bytes, nbytes: int):
    row = bytes(b" " * (T - len(cue)) + cue)[-T:]
    ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    got = bytearray()
    for _ in range(nbytes):
        st = {"mem": [None] * (len(model.blocks) - 1) + [table]}
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = int(lg[0, -1].argmax())
        got.append(nxt)
        row = row[-T + 1:] + bytes([nxt])
        ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
    return bytes(got)


# ---- A) verbatim continuation on 50 random verse starts
import random
random.seed(0)
starts = [i for i in range(200, len(text) - 200, 7919)][:50]
ok = 0
t0 = time.perf_counter()
for s in starts:
    cue, want = text[s:s + 24], text[s + 24:s + 54]
    ok += (continue_from(cue, 30) == want)
dt = time.perf_counter() - t0
print("A) verbatim continuation: %d/%d = %.2f | %.0f ms/answer"
      % (ok, len(starts), ok / len(starts), 1000 * dt / len(starts)))

# ---- B) real questions
QS = [
    (b"Who did Adam know?", b"Eve"),
    (b"Who slew Goliath?", b"David"),
    (b"Who was swallowed by a great fish?", b"Jonah"),
    (b"Who betrayed Jesus?", b"Judas"),
    (b"Who denied Jesus three times?", b"Peter"),
    (b"Who was the mother of Isaac?", b"Sarah"),
    (b"Who built the ark?", b"Noah"),
    (b"Who wrestled with an angel?", b"Jacob"),
]
hit = 0
for q, ans in QS:
    got = continue_from(q, 12)
    good = ans.lower() in got.lower()
    hit += good
    print("B) %-38s -> %-24r want %-8s %s"
          % (q.decode(), got.decode("latin1", "replace"), ans.decode(), "HIT" if good else "miss"))
print("B) who-did-x answered: %d/%d" % (hit, len(QS)))
