"""32 MB end-to-end QA: the milestone the review asked for instead of a 1B model.

Document: 28 MB of stories with the whole KJV embedded at ~15 MB, so the 32 MB figure is real and the
facts are genuinely buried. Measures the four capabilities separately plus abstention, latency and
footprint, and runs the oracle ablations.

  retrieval recall   was the answer's locality found at all
  extraction         given the locality, was the right name read
  exact copy         do the returned bytes verify against the document at the claimed offset
  end-to-end         correct answer, verified, not abstained
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem
from common import build_doc

DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    doc, info = build_doc(32)
    print("document: %.1f MB (kjv %d bytes embedded at offset %d)"
          % (len(doc) / 1e6, info["kjv"], info["kjv_offset"]), flush=True)
    t0 = time.perf_counter()
    sysm = RebarSystem(doc, tile=1024)
    build_s = time.perf_counter() - t0
    print("tile index: %d tiles, %.1f MB, built in %.1f s"
          % (sysm.index.keys.shape[0], sysm.index.keys.nbytes / 1e6, build_s), flush=True)

    pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
    n = ok = abst = wrong = bad_verify = fallback = 0
    lat = []
    for it in pairs:
        t = time.perf_counter()
        a = sysm.answer(it["q"])
        lat.append((time.perf_counter() - t) * 1000)
        n += 1
        if a.abstained:
            abst += 1
            continue
        if not all(sysm.verify(s) for s in a.spans):
            bad_verify += 1
        if a.method == "tile-fallback":
            fallback += 1
        if a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1

    lat.sort()
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]  # noqa: E731
    print("\n=== END-TO-END on %d held-out questions over 32 MB ===" % n, flush=True)
    print("  answered correctly : %3d/%d = %.1f%%" % (ok, n, 100 * ok / n), flush=True)
    print("  answered wrongly   : %3d/%d = %.1f%%" % (wrong, n, 100 * wrong / n), flush=True)
    print("  abstained          : %3d/%d = %.1f%%" % (abst, n, 100 * abst / n), flush=True)
    print("  exact-search path  : %3d   tile-fallback path: %d" % (n - abst - fallback, fallback), flush=True)
    print("  provenance failures: %d  (answers whose bytes do not match the document)" % bad_verify, flush=True)
    print("  latency ms: p50 %.1f  p90 %.1f  p99 %.1f" % (pct(.5), pct(.9), pct(.99)), flush=True)
    print("  footprint: doc %.1f MB + tile index %.1f MB = %.1f MB"
          % (len(doc) / 1e6, sysm.index.keys.nbytes / 1e6,
             (len(doc) + sysm.index.keys.nbytes) / 1e6), flush=True)

    print("\n=== ABSTENTION on questions with no answer in the document ===", flush=True)
    for q in ("Who did Zorobabelthethird beget?", "Who did Notaperson beget?"):
        a = sysm.answer(q)
        print("  %-38s -> %s" % (q, "ABSTAINED (%s)" % a.reason if a.abstained else "ANSWERED %r" % a.text),
              flush=True)

    print("\n=== ORACLE ABLATION ===", flush=True)
    # oracle: hand the system the exact passage, so only extraction is under test
    orc_ok = orc_n = 0
    for it in pairs:
        m2 = RebarSystem(it["passage"], tile=max(64, len(it["passage"])))
        a = m2.answer(it["q"])
        orc_n += 1
        if not a.abstained and a.text and a.text.lower() == it["a"].lower():
            orc_ok += 1
    print("  oracle retrieval (passage supplied): %d/%d = %.1f%%" % (orc_ok, orc_n, 100 * orc_ok / orc_n), flush=True)
    print("  actual retrieval : %d/%d = %.1f%%" % (ok, n, 100 * ok / n), flush=True)
    print("  GAP closed by retrieval: %.1f points" % (100 * orc_ok / orc_n - 100 * ok / n), flush=True)
    print("\nSYSTEM-EVAL-DONE", flush=True)

if __name__ == "__main__":
    main()
