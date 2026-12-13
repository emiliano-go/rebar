"""Rebar7 streaming copy gate wiring (A1): ByteIndex ambiguity guard,
streaming-vs-full-forward mixed log-prob parity, causality of hits,
decoder wiring smoke, and the long-ckpt default resolution."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg + (("  " + str(detail)) if not ok else ""))
    if not ok:
        fails += 1


import torch  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "model"))
from copyfix2 import ByteIndex, StreamingCopyMixer, stream_hits  # noqa: E402
from v7 import Rebar7  # noqa: E402

torch.manual_seed(7)
m = Rebar7(d=32, layers=2, levels=4, gdn2=True, use_index=False,
           exact_every=4, moe=True, zp=True, window=128)
m.eval()

# ambiguity guard: competing continuations disable the slot forever
bi = ByteIndex(table_bits=10, device="cpu")
bi.store(torch.tensor([12345]), torch.tensor([97]))
_, hit1 = bi.retrieve(torch.tensor([12345]))
check("unambiguous store hits", bool(hit1[0, 0]), hit1)
bi.store(torch.tensor([12345]), torch.tensor([98]))
_, hit2 = bi.retrieve(torch.tensor([12345]))
check("competing continuation disables slot", not bool(hit2[0, 0]), hit2)
bi2 = ByteIndex(table_bits=10, device="cpu")
bi2.store(torch.tensor([777, 777]), torch.tensor([97, 98]))
_, hit3 = bi2.retrieve(torch.tensor([777]))
check("intra-batch competition disables slot", not bool(hit3[0, 0]), hit3)

# parity: incremental StreamingCopyMixer rows == forward_mixed rows
phrase = b"the archive code is h064. "
ids_list = [256] + list(phrase * 8)
ids = torch.tensor([ids_list], dtype=torch.long)
with torch.no_grad():
    lp_full, hits_full = m.forward_mixed(
        ids, byte_index=ByteIndex(device="cpu"))
    base_logits, _ = m(ids)
check("repeated phrase actually hits", int(hits_full.sum()) > 20,
      int(hits_full.sum()))
mixer = StreamingCopyMixer(m)
worst = 0.0
with torch.no_grad():
    for t in range(len(ids_list) - 1):
        mixer.observe(ids_list[t])
        row = mixer.row(base_logits[0, t])
        d = (row - lp_full[0, t]).abs().max().item()
        worst = max(worst, d)
check("streaming mixer == forward_mixed rows", worst < 1e-3, worst)

# causality: hits before the divergence sub-chunk are unchanged
ids_b = ids.clone()
ids_b[0, -24:] = torch.randint(0, 256, (24,))
with torch.no_grad():
    ha, _ = stream_hits(m, ids, ByteIndex(device="cpu"))
    hb, _ = stream_hits(m, ids_b, ByteIndex(device="cpu"))
cut = (len(ids_list) - 24) // 8 * 8
check("hits causally prefix-stable",
      bool((ha[:, :cut] == hb[:, :cut]).all()),
      (ha[:, :cut] != hb[:, :cut]).float().sum().item())

# decoder wiring: v7 ckpt loads as Rebar7, mixed decode runs, gate off runs
tmp = os.path.join(tempfile.mkdtemp(), "tiny_v7.pt")
torch.save({"model": m.state_dict(),
            "arm_kw": {"d": 32, "layers": 2, "window": 128}}, tmp)
os.environ["REBAR_INTENT_CKPT"] = tmp
os.environ["REBAR_DECODER_BACKEND"] = "torch"
os.environ["REBAR_COPYGATE"] = "1"
import intent_decoder as dec  # noqa: E402
check("v7 ckpt detected", dec._ckpt_is_v7(tmp))
check("backend forced torch under copygate", dec.backend() == "torch")
out_on = dec.decode("the archive code is h064. the archive code is", max_new=16)
check("mixed decode returns text", isinstance(out_on, str), repr(out_on)[:60])
os.environ["REBAR_COPYGATE"] = "0"
check("backend rust-eligible when gate off (no dump -> torch)",
      dec.backend() in ("torch", "rust"))
out_off = dec.decode("the archive code is h064. the archive code is", max_new=16)
check("gate-off decode returns text", isinstance(out_off, str), repr(out_off)[:60])
os.environ["REBAR_COPYGATE"] = "1"

# long-ckpt default resolution
os.environ.pop("REBAR_LONG_CKPT", None)
lc = dec.long_ckpt()
check("long default is the 8k hybrid step3500",
      lc.endswith("s2r8k5-w8192-step3500.pt"), lc)
os.environ["REBAR_LONG_CKPT"] = "/tmp/some_long.pt"
check("REBAR_LONG_CKPT wins", dec.long_ckpt() == "/tmp/some_long.pt")
del os.environ["REBAR_LONG_CKPT"]

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
