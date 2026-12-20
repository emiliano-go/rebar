#!/usr/bin/env python3
"""Export the shipped canonical-tool grammar as the Rust RbMaskDfa table.

Loads organ/grammar.py standalone (no package side effects), parses the same
CANONICALS/CODE_CANONICALS blocks that organ.decoder.battery_templates()
parses, builds ByteDFA, and writes:

  dfa_battery.bin   n_states u64, start u64, term n_states*u8,
                    allowed n_states*32 u8, trans n_states*256 u32
  dfa_battery.json  state count, start, fanout histogram, templates

Usage: python3 dfa_export.py [repo_root] [out_dir]
"""
import importlib.util
import json
import os
import re
import struct
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(
    os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else HERE


def load_grammar():
    path = os.path.join(ROOT, "organ", "grammar.py")
    spec = importlib.util.spec_from_file_location("rebar_grammar_flat", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def battery_templates(root):
    """Same parse as organ.decoder_ckpt.battery_templates (no import)."""
    src_path = os.path.join(root, "training", "intent_data.py")
    with open(src_path) as fh:
        src = fh.read()
    templates = []
    for name in ("CANONICALS", "CODE_CANONICALS"):
        marker = re.search(r"(?m)^%s = \[" % name, src)
        if marker is None:
            continue
        block = src[marker.end():].split("\n]", 1)[0]
        templates.extend(re.findall(r'\("([^"]+)"', block))
    if not templates:
        raise RuntimeError("no canonical templates found in intent_data.py")
    return templates + ["none"]


def main():
    g = load_grammar()
    templates = battery_templates(ROOT)
    dfa = g.ByteDFA(tuple(templates))
    n = len(dfa)
    start = dfa.start
    term = bytearray(n)
    allowed = bytearray(n * 32)
    trans = []
    fanout = Counter()
    term_count = 0
    for sid in range(n):
        ids, t = dfa.mask(sid)
        term[sid] = 1 if t else 0
        term_count += 1 if t else 0
        for b in ids:
            allowed[sid * 32 + b // 8] |= 1 << (b % 8)
        row = []
        for b in range(256):
            nxt = dfa.step(sid, b)
            row.append(0xFFFFFFFF if nxt is None else nxt)
        trans.extend(row)
        fanout[len(ids)] += 1
    blob = struct.pack("<QQ", n, start)
    blob += bytes(term) + bytes(allowed)
    blob += struct.pack("<%dI" % len(trans), *trans)
    with open(os.path.join(OUT, "dfa_battery.bin"), "wb") as fh:
        fh.write(blob)
    # Per-state classification: a state is a slot state when any live NFA
    # component sits in a value-slot segment, else a literal state. This is
    # what separates wide free-value frontiers from narrow template ones.
    segs = [g._segments(t) for t in templates]
    state_rows = []
    for sid in range(n):
        ids, t = dfa.mask(sid)
        nfa = dfa._states[sid]
        in_slot = any(
            si < len(segs[ti]) and segs[ti][si][0] == "slot"
            for (ti, si, _p, _c) in nfa)
        state_rows.append({
            "sid": sid,
            "fanout": len(ids),
            "term": bool(t),
            "slot": in_slot,
            "nfa_size": len(nfa),
        })
    meta = {
        "templates": templates,
        "n_templates": len(templates),
        "n_states": n,
        "start": start,
        "terminal_states": term_count,
        "fanout_histogram": {str(k): v for k, v in sorted(fanout.items())},
        "slot_states": sum(1 for r in state_rows if r["slot"]),
        "literal_states": sum(1 for r in state_rows if not r["slot"]),
        "fanout_histogram_slot": {},
        "fanout_histogram_literal": {},
        "bytes": len(blob),
    }
    hs, hl = {}, {}
    for r in state_rows:
        h = hs if r["slot"] else hl
        h[r["fanout"]] = h.get(r["fanout"], 0) + 1
    meta["fanout_histogram_slot"] = {str(k): v for k, v in sorted(hs.items())}
    meta["fanout_histogram_literal"] = {str(k): v for k, v in sorted(hl.items())}
    with open(os.path.join(OUT, "dfa_battery.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    with open(os.path.join(OUT, "dfa_battery_states.json"), "w") as fh:
        json.dump(state_rows, fh)
    print("states=%d start=%d terminal=%d bytes=%d" % (n, start, term_count, len(blob)))
    print("fanout histogram:", dict(sorted(fanout.items())))


if __name__ == "__main__":
    main()
