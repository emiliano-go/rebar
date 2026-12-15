"""v2 baseline - ONE command for the whole evaluation stack, end to end.

Review item 2 of the v2 milestone: 'a v2 baseline that runs a full evaluation suite end to
end (model, retrieval, controller)'. Gates are the RECORDED baselines (MEGAPLAN); a failing
gate is a regression. Named limits (battery C-trap fabrications, D-refusal, typo refusals)
are gated at their measured values, not at perfection - the battery catches CHANGE; the
named limits are the honest current boundary (MEGAPLAN E5/E9 entries).

Suites, fast controller checks first, model-dependent last (CPU, minutes):
  verify_all      4 scripture/controller suites, 23 checks
  kjv-200         original 200-question eval      (ok >= 42, wrong 0)
  fresh-21        never-seen seed 21              (ok >= 77, wrong 0)
  bom             Book of Mormon corpus shift     (ok >= 50, wrong 0)
  consumer-1..4   personal + personal + personal + ops corpora (wrong 0)
  battery         behavioral battery             (A >= 24, B = 2, C >= 6, E PASS)
  diff-check      corpus-1 diff gold keys
  ingest          md/csv/json passthrough + docx/pdf decoders + mixed-archive e2e
  e2-write        model: loading gate + writing parts (recorded state, gate = gate OPEN + DONE)
  e4-instrument    model: per-pass instrument reproduces E2 slices (1.087 / 1.868 +- 0.003)

Exit 0 = all gates green. Full log in v2_baseline.txt.
"""
import os
import re
import subprocess
import sys
import time

PY = "/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python"
HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.join(HERE, "spike_weights")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")
LOG = []


def run(script, env=None, cwd=HERE):
    t0 = time.time()
    p = subprocess.run([PY, script], cwd=cwd, env=env or ENV,
                       capture_output=True, text=True, timeout=1500)
    LOG.append("### %s (%.0fs, exit %d)\n%s\n%s" % (script, time.time() - t0, p.returncode, p.stdout[-4000:], p.stderr[-800:]))
    return p.stdout, time.time() - t0


GATES = []


def gate(name, cond, detail):
    GATES.append((name, bool(cond), detail))
    print("%-13s %-5s %s" % (name, "PASS" if cond else "FAIL", detail), flush=True)


def main():
    t0 = time.time()

    out, s = run("verify_all.py")
    m = re.search(r"(\d+) suites, (\d+) failed", out)
    gate("verify_all", m and m.group(2) == "0",
         "%s suites, %s failed" % (m.group(1) if m else "?", m.group(2) if m else "?"))

    out, s = run("eval_system.py")
    m = re.search(r"answered correctly :\s*(\d+)/", out)
    w = re.search(r"answered wrongly\s*:\s*(\d+)/", out)
    gate("kjv-200", m and w and w.group(1) == "0" and int(m.group(1)) >= 42,
         "ok %s wrong %s" % (m.group(1) if m else "?", w.group(1) if w else "?"))

    out, s = run("fresh_eval.py", env=dict(ENV, SEED="21"))
    m = re.search(r"ok (\d+) \(", out)
    w = re.search(r"wrong (\d+) \(", out)
    gate("fresh-21", m and w and w.group(1) == "0" and int(m.group(1)) >= 77,
         "ok %s wrong %s" % (m.group(1) if m else "?", w.group(1) if w else "?"))

    out, s = run("corpus_shift.py")
    m = re.search(r"ok (\d+) \(", out)
    w = re.search(r"wrong (\d+) \(", out)
    gate("bom", m and w and w.group(1) == "0" and int(m.group(1)) >= 50,
         "ok %s wrong %s" % (m.group(1) if m else "?", w.group(1) if w else "?"))

    for name, script, need in [("consumer-1", "consumer_extract.py", 9),
                              ("consumer-2", "consumer_fresh.py", 8),
                              ("consumer-3", "consumer_third.py", 9),
                              ("consumer-4", "consumer_cross.py", 12)]:
        out, s = run(script)
        m = re.search(r"ok (\d+) \| wrong (\d+)", out)
        gate(name, m and m.group(2) == "0" and int(m.group(1)) >= need,
             "ok %s wrong %s (need >= %d)" % (m.group(1) if m else "?",
                                              m.group(2) if m else "?", need))

    out, s = run("consumer_behavior.py")
    def bpass(label):
        mm = re.search(label + r"\s+(\d+)/(\d+) pass", out)
        return (int(mm.group(1)), int(mm.group(2))) if mm else (-1, -1)
    a, an = bpass("A-invariance")
    b, bn = bpass("B-direction")
    c, cn = bpass("C-trap")
    d, dn = bpass("D-refusal")
    e = re.search(r"E-reliability\s+PASS", out) is not None
    gate("battery", a >= 24 and b >= 2 and c >= 6 and e,
         "A %d/%d B %d/%d C %d/%d D %d/%d (limits: D informational) E %s" % (a, an, b, bn, c, cn, d, dn, "PASS" if e else "FAIL"))

    out, s = run("e2_diff_check.py")
    gate("diff-check", "DIFF-CHECK PASS" in out, "corpus-1 diff gold keys")

    out, s = run("ingest_test.py")
    gate("ingest", "INGEST-TEST PASS" in out,
         "md/csv/json passthrough + docx/pdf decoders + mixed-archive e2e")

    out, s = run("eval_external.py")
    hit5 = re.search(r"hit@5 0\.(\d+)", out)
    rec100 = re.search(r"@100 0\.(\d+)", out)
    ext_ok = ("EXTERNAL-RETRIEVAL-DONE" in out
              and hit5 is not None and int(hit5.group(1)) >= 50
              and rec100 is not None and int(rec100.group(1)) >= 20)
    gate("external-retrieval", ext_ok,
         "BEIR NFCorpus transfer: hit@5 >= 0.50, recall@100 >= 0.20 (review 3, item 1)")

    out, s = run("e2_write.py")
    comp = re.search(r"compliance: (\d+)/(\d+)", out)
    gate("e2-write", "gate OPEN" in out and "E2-WRITE-DONE" in out,
         "loading gate OPEN; compliance %s/%s (recorded limit 0/8; instructions are text at 40M)"
         % (comp.group(1) if comp else "?", comp.group(2) if comp else "?"))

    out, s = run("eval_early_exit.py", cwd=SW)
    st = re.search(r"stories: fixed-depth BPB\(1\.\.6\): (.+)", out)
    kj = re.search(r"kjv: fixed-depth BPB\(1\.\.6\): (.+)", out)
    st6 = float(st.group(1).split()[-1]) if st else -1
    kj6 = float(kj.group(1).split()[-1]) if kj else -1
    gate("e4-instrument", abs(st6 - 1.087) < 0.003 and abs(kj6 - 1.868) < 0.003,
         "BPB@6 stories %.3f kjv %.3f (E2 slices)" % (st6, kj6))

    npass = sum(1 for _, ok, _ in GATES if ok)
    print("-" * 72)
    print("v2 baseline: %d/%d gates green | %.0fs" % (npass, len(GATES), time.time() - t0))
    open(os.path.join(HERE, "v2_baseline.txt"), "w").write("\n".join(LOG))
    sys.exit(0 if npass == len(GATES) else 1)


if __name__ == "__main__":
    main()
