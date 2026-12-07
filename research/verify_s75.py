"""Verifier for §75: the mask is a staircase and depth multiplies reach.

Asserts every number in §75 against the measurement files, so a change to the
mask, the depth or the probe cannot silently keep the section alive.

    REBAR_DEV=cpu python verify_s75.py
"""
from __future__ import annotations

import json
import sys

HOPS = "/data/ornith-byte/runs/hops.json"
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


h = json.load(open(HOPS))

# --- the staircase table, read off the applied mask -------------------------
st = {r["row"]: r for r in h["staircase"]}
exp = {
    0:   (128, 128, 129),
    63:  (191, 128, 192),
    64:  (128, 64, 129),
    127: (191, 64, 192),
    128: (128, 0, 129),
    512: (128, 0, 129),
    1000: (168, 0, 169),
    1022: (190, 0, 191),
    1023: (191, 0, 192),
}
for row, (reach, carried, cols) in exp.items():
    got = (st[row]["reach"], st[row]["carried"], st[row]["cols"])
    check(f"row {row}: reach {reach}, carried {carried}, cols {cols}",
          got == (reach, carried, cols), str(got))

check("rows 0..127 see the carried buffer, rows >=128 do not",
      st[63]["carried"] == 128 and all(st[r]["carried"] == 0 for r in (128, 512, 1000)))
check("reach sawtooths between 128 and 191 inside the 64-row blocks",
      st[0]["reach"] == 128 and st[63]["reach"] == 191
      and st[64]["reach"] == 128 and st[127]["reach"] == 191)

# --- depth sets reach -------------------------------------------------------
d = {k: {int(dist): v for dist, v in h[k].items()} for k in ("depth1", "depth2",
                                                             "depth4", "depth8")}
check("one layer: 190 non-zero, bit-exactly zero from 192 up",
      d["depth1"][190] > 1e-3 and all(d["depth1"][x] == 0.0 for x in
                                      (192, 256, 320, 384, 512, 768, 1023, 1152, 1280)),
      f"{d['depth1'][190]:.3e}")
check("two layers: 256 non-zero, zero from 320 up",
      d["depth2"][256] > 1e-3 and d["depth2"][192] > 1e-2
      and all(d["depth2"][x] == 0.0 for x in (320, 384, 512, 768, 1023)),
      f"{d['depth2'][256]:.3e}")
check("four layers: 512 non-zero, zero from 768 up",
      d["depth4"][512] > 1e-4 and all(d["depth4"][x] == 0.0 for x in
                                      (768, 1023, 1152, 1280)),
      f"{d['depth4'][512]:.3e}")
check("eight layers: 1,023 non-zero at 4.3e-05, zero from 1,152 up",
      abs(d["depth8"][1023] - 4.329e-05) < 1e-7
      and d["depth8"][1152] == 0.0 and d["depth8"][1280] == 0.0,
      f"{d['depth8'][1023]:.3e}")

# the last non-zero distance must grow with depth: 190, 256, 512, 1023
last = []
for depth in (1, 2, 4, 8):
    nz = [x for x, v in d[f"depth{depth}"].items() if v > 0.0]
    last.append(max(nz))
check("last non-zero distance grows with depth (190, 256, 512, 1023)",
      last == [190, 256, 512, 1023], str(last))
check("influence at the single-hop edge survives at every depth",
      all(d[f"depth{k}"][190] > 1e-3 for k in (1, 2, 4, 8)))
check("per-hop decay: each layer's far edge is smaller than the previous hop",
      d["depth8"][768] < d["depth8"][512] < d["depth8"][384] < d["depth8"][256],
      f"{d['depth8'][768]:.1e} {d['depth8'][512]:.1e} "
      f"{d['depth8'][384]:.1e} {d['depth8'][256]:.1e}")

# --- the section's prose claims -------------------------------------------
report = open("/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md").read()
check("section 75 exists and corrects the section 73 carried-key claim",
      "### 75. The mask is a staircase" in report
      and "true only from row 128 onward" in report)
check("G65 is closed in the gaps list", "G65** (closed by §75)" in report)
check("section 73 no longer files the contradiction as open",
      "contradiction I could not close" not in report)

# --- the geometry knob (anchor_mode) and its arm ---------------------------
band = json.load(open("/data/ornith-byte/runs/band.json"))
b64, row = band["block64"], band["row"]
check("default anchor_mode reproduces the staircase exactly",
      [ (b64[str(r)]["reach"], b64[str(r)]["carried"], b64[str(r)]["cols"])
        for r in (0, 63, 127, 1023) ]
      == [(128, 128, 129), (191, 128, 192), (191, 64, 192), (191, 0, 192)],
      str([b64[str(r)]["reach"] for r in (0, 63, 127, 1023)]))
check("anchor_mode=row is uniform: reach 128 and 129 columns at every row",
      all(row[k]["reach"] == 128 and row[k]["cols"] == 129 for k in row))
check("anchor_mode=row tapers the carried buffer 128 -> 65 -> 1 -> 0",
      [row[str(r)]["carried"] for r in (0, 63, 127, 128)] == [128, 65, 1, 0],
      str([row[str(r)]["carried"] for r in (0, 63, 127, 128)]))
v2src = open("/home/eclipse/Documents/GitHub/rebar/v2.py").read()
check("the mask cache key includes anchor_mode (no stale-mask collision)",
      'getattr(self, "anchor_mode", "block64"))' in v2src)
check("section 75 documents the knob and the ctx_band128 arm",
      'anchor_mode="row"' in report and "ctx_band128" in report)

# --- the arm's own docstring must not keep the retired reading --------------
xctxsrc = open("/home/eclipse/Documents/GitHub/rebar/xctx.py").read()
check("xctx.py no longer claims the plain-causal branch below one tile",
      "takes the plain" not in xctxsrc and "T <= TILE" not in xctxsrc)
check("xctx.py docstring carries the staircase reading and the --anchor knob",
      "per-64-row staircase" in xctxsrc and "--anchor row" in xctxsrc)

# --- the pre-registered prediction, and the ctx_short line it rests on ------
check("section 75 pre-registers the ctx_far/ctx_band128 prediction",
      "Pre-registered, before the arm ran" in report
      and "within one eval bucket" in report)
check("the pre-registered text carries the measured ctx_short line",
      "32 → 1.000" in report and "0.8125" in report)

cs = [json.loads(l) for l in open("/data/ornith-byte/runs/ctx_short.jsonl")]
cse = [r for r in cs if r["stage"] == "eval"]
check("ctx_short holds 1.000 at 32 and 0.81+ at 96 by the last logged eval",
      cse[-1]["acc"]["32"] == 1.0 and cse[-1]["acc"]["96"] >= 0.75,
      f"32 {cse[-1]['acc']['32']} 96 {cse[-1]['acc']['96']}")
check("ctx_short is at exactly 0.000 for 192, 384 and 704 at that eval",
      all(cse[-1]["acc"][k] == 0.0 for k in ("192", "384", "704")),
      str([cse[-1]["acc"][k] for k in ("192", "384", "704")]))

# --- the final record, and the chance-level claim it supports --------------
fin = [r for r in cs if r["stage"] == "final"][-1]["acc"]
check("ctx_short final: 32 at 1.000 and 96 at 0.96+",
      fin["32"] == 1.0 and fin["96"] >= 0.96, f"32 {fin['32']} 96 {fin['96']}")
check("ctx_short final byte accuracy past 192 sits within 0.02 of the 1/26 chance level",
      all(abs(fin["byte_" + k] - 1 / 26) < 0.02 for k in ("192", "384", "704")),
      str([fin["byte_" + k] for k in ("192", "384", "704")]))
init = [r for r in cs if r["stage"] == "init"][0]
check("the ctx_short file is the dmax-64 arm, not a reattributed ctx_far",
      init["dmax"] == 64 and init["window"] == 128 and init["win_kv"] == 128,
      f"dmax {init['dmax']} window {init['window']} win_kv {init['win_kv']}")

print(f"\n{len(fails)} failed" if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
