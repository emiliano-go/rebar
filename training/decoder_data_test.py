"""Decoder v2 corpus gates: refusal share, span grounding, size budget,
prompt-shape identity with organ.render.build_prompt."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import decoder_data  # noqa: E402
from organ.render import build_prompt  # noqa: E402
from training.intent_build import enc  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:150]))
    if not cond:
        fails += 1


specs, _ = decoder_data.registry_specs()
rows, skipped = decoder_data.make_rows(400, 99, specs)
negs = decoder_data.negative_rows(57, 99, specs)
all_rows = rows + negs

pos = [r for r in rows if r["target"] != "none"]
share = len(negs) / len(all_rows)
gate("refusal share ~1/8", 0.08 <= share <= 0.18, round(share, 3))
gate("positives carry tool+derivation+canonical",
     all(r["target"].startswith("tool ") and " >> " in r["target"]
         for r in pos))
gate("every row fits seq1024 with terminators",
     all(len(enc(r)) <= 1024 for r in all_rows),
     max(len(enc(r)) for r in all_rows))
gate("specs render within budget",
     all(len(line) <= 220 for r in all_rows
         for line in r["text"].split("\n") if line.startswith("@")))

def _grounded(r):
    import datetime as _dt
    clean = r["target"].split(" >> ", 1)[1]
    deriv = r["target"].split(" >> ", 1)[0]
    for part in deriv.split(" | ")[2:]:
        _f, _, v = part.partition(" ")
        if v and v not in clean:
            # relative-date derivation: ISO value, weekday/relative surface
            try:
                d = _dt.date.fromisoformat(v)
            except ValueError:
                return False
            words = {d.strftime("%A").lower(), "today", "tomorrow"}
            if not (words & set(clean.lower().split())):
                return False
    return True


bad = [r for r in pos if not _grounded(r)]
gate("derivation values grounded (or relative-date ISO)", len(bad) == 0,
     len(bad))

# prompt identity: enc(row) must equal build_prompt(query, cand_specs, facts)
# for a row whose text we can decompose: last line is the query.
r0 = pos[0]
lines = r0["text"].split("\n")
query = lines[-1]
spec_lines = [l_ for l_ in lines[:-1] if l_.startswith("@")]
facts = lines[0] if not lines[0].startswith("@") else None
# rebuild candidate spec dicts by matching rendered lines to registry specs
by_render = {}
for s in specs:
    from organ.render import render_spec
    by_render[render_spec(s)] = s
cand = [by_render[l_] for l_ in spec_lines]
built = build_prompt(query, cand, facts=facts)
plain = enc(r0)
gate("enc(row) == build_prompt(...) byte-for-byte (minus leading EOT, "
     "which build_streams adds)",
     plain[:len(built) - 1] == built[1:],
     (plain[:12], built[:12]))

# M3 holdout contract: excluded tools never appear as training targets,
# and never among the rendered candidates either (no peeking at the spec)
held_specs, _ = decoder_data.registry_specs(exclude={"orders", "quotes"})
hrows, _ = decoder_data.make_rows(120, 7, held_specs)
gate("excluded tools are never targets",
     all(r["tool"] not in ("orders", "quotes") for r in hrows),
     sorted({r["tool"] for r in hrows})[:6])
gate("excluded tools are never rendered as candidates",
     all("@orders(" not in r["text"] and "@quotes(" not in r["text"]
         for r in hrows))

# ---- synthetic invented families (decv3 spec-copy data) -------------------
import random as _random  # noqa: E402

_syn = decoder_data.synthetic_specs(
    _random.Random(7), 12, {s["name"] for s in specs})
_real_names = {s["name"] for s in specs}
gate("synthetic tool names collide with nothing real or each other",
     len(_syn) == 12
     and all(s["name"] not in _real_names for s in _syn)
     and len({s["name"] for s in _syn}) == 12,
     [s["name"] for s in _syn][:6])
_srows, _sskipped = decoder_data.make_rows(120, 7, _syn)
gate("rows generate from invented specs alone",
     len(_srows) == 120 and _sskipped < 12, (len(_srows), _sskipped))
gate("the derivation names the invented tool from the prompt spec",
     all(("@%s(" % r["tool"]) in r["text"]
         and r["target"].startswith("tool %s |" % r["tool"]) for r in _srows))

# ---- bench-format rows (decv4): canonicals the serving grammar accepts --
from organ.grammar import BenchGrammar  # noqa: E402

_bspecs, _bam, _bdescs = decoder_data.bench_specs_and_fns()
gate("bench specs deduped by sanitized name (serving registers first only)",
     len(_bspecs) == len({s["name"] for s in _bspecs}), len(_bspecs))
_real_names = {s["name"] for s in specs}
gate("bench specs are synthetic and do not reuse registry identities",
     all(s.get("synthetic") and s["name"] not in _real_names
         for s in _bspecs),
     [s["name"] for s in _bspecs if s["name"] in _real_names][:5])
_brows, _bsk = decoder_data.bench_rows(120, 7, specs=_bspecs)
_bg = BenchGrammar(_bdescs)
gate("bench canonicals all feed the serving BenchGrammar",
     len(_brows) == 120
     and all(_bg.feed(r["target"]) for r in _brows))

print("DECODER-DATA-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
