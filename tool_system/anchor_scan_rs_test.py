#!/usr/bin/env python3
"""Equivalence gate for the Rust anchor/stem scan (organ-rs `rb_anchor_scan`).

organ/consumer/consumer_text.py scans spans with the Python anchor regex and
stem rule. The same rule is in organ-rs (`token::anchor_tokens` +
`token::py_token_stem`) and is called in-process through ctypes. This suite
pins the Rust result against the Python rule on golden strings and randomized
text, and pins the opt-out switch.

Skipped, with a line saying so, when librebar_organ.so is not built.

Run: python3 tool_system/anchor_scan_rs_test.py
"""
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT, os.path.join(ROOT, "organ", "consumer")):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("REBAR_TOTEM", "0")

import organ.consumer.consumer_text as ct  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print("%-62s %s  %s" % (name, "ok  " if ok else "FAIL", detail))
    if not ok:
        FAIL.append(name)


def py_matches(text, stems):
    got = set()
    for m in ct._ANCHOR_RX.finditer(text):
        st = ct.token_stem(m.group(0))
        if st in stems:
            got.add(st)
    return got


def py_positions(text, stems):
    return [m.start() for m in ct._ANCHOR_RX.finditer(text)
            if ct.token_stem(m.group(0)) in stems]


def py_line_scores(text, stems):
    lines, df = {}, {}
    for m in ct._ANCHOR_RX.finditer(text):
        st = ct.token_stem(m.group(0))
        if st not in stems:
            continue
        a = text.rfind("\n", 0, m.start()) + 1
        b = text.find("\n", m.end())
        b = len(text) if b < 0 else b
        lines.setdefault((a, b), set()).add(st)
        df[st] = df.get(st, 0) + 1
    out = []
    for (a, b), got in lines.items():
        out.append((sum(1.0 / df[s] for s in got), len(got), -a, text[a:b]))
    out.sort(reverse=True)
    return out


def with_python(fn, *args):
    """Run `fn` with the Rust scan forced off, then restore the loaded library."""
    lib, tried = ct._ANCHOR_LIB, ct._ANCHOR_TRIED
    ct._ANCHOR_LIB, ct._ANCHOR_TRIED = None, True
    try:
        return fn(*args)
    finally:
        ct._ANCHOR_LIB, ct._ANCHOR_TRIED = lib, tried


def main():
    if ct._anchor_lib() is None:
        print("SKIP anchor_scan_rs_test: librebar_organ.so with "
              "rb_anchor_scan is not built")
        return 0

    # --- golden cases: hand-written expectations, byte for byte -----------
    text = "Invoice R116 paid 2026-01-15.\nThe plumber appointment was completed.\nPonies running."
    stems = {ct.token_stem(w) for w in
             ("R116", "plumber", "appointment", "completed", "ponies", "running")}
    check("golden: matched stems",
          ct.anchor_matches(text, stems) == stems,
          repr(sorted(ct.anchor_matches(text, stems))))
    check("golden: positions are character offsets of anchored tokens",
          [text[p:p + 4] for p in ct.anchor_positions(text, stems)][:3]
          == ["R116", "plum", "appo"],
          repr(ct.anchor_positions(text, stems)))
    check("golden: line scores rank the line with more distinct anchors",
          [ln for _, _, _, ln in ct.anchor_line_scores(text, stems)][0]
          .startswith("The plumber appointment"),
          repr(ct.anchor_line_scores(text, stems)[:1]))
    check("golden: empty stem set is empty, not a crash",
          ct.anchor_matches(text, set()) == set()
          and ct.anchor_positions(text, set()) == []
          and ct.anchor_line_scores(text, set()) == [])

    # --- randomized parity against the Python rule -------------------------
    rng = random.Random(20261218)
    alphabet = ("abcXYZ 0123456789_-.,/éñü'\n###")
    words = ["painting", "ponies", "running", "leave", "leaves", "car", "care",
             "R116", "q012", "supply", "harbour", "café", "foo_bar", "ABC123",
             "x", "a1", "2026-01-15"]
    mism = 0
    for trial in range(500):
        if trial % 2:
            text = "".join(rng.choice(alphabet)
                           for _ in range(rng.randrange(0, 160)))
        else:
            text = " ".join(rng.choice(words)
                            for _ in range(rng.randrange(0, 30)))
        stems = {ct.token_stem(w)
                 for w in rng.sample(words, rng.randrange(0, 6))}
        want_m, want_p = py_matches(text, stems), py_positions(text, stems)
        want_l = py_line_scores(text, stems)
        if (ct.anchor_matches(text, stems) != want_m
                or ct.anchor_positions(text, stems) != want_p
                or with_python(ct.anchor_line_scores, text, stems) != want_l):
            mism += 1
            print("mismatch on %r stems=%r" % (text, sorted(stems)))
            break
    check("randomized: 500 texts agree on matches, positions and line scores",
          mism == 0, "mismatched=%d" % mism)

    # --- bytes input stays latin-1 1:1 -------------------------------------
    raw = "café 12 apples".encode("latin-1")
    check("bytes spans decode latin-1 and keep char offsets (é is one char)",
          ct.anchor_positions(raw, {ct.token_stem("caf"),
                                    ct.token_stem("apples")}) == [0, 8],
          repr(ct.anchor_positions(raw, {ct.token_stem("caf"),
                                         ct.token_stem("apples")})))

    # --- nearest-match selection (rb_matches_near) ------------------------
    def py_near(starts, positions, radius):
        return [i for i, m in enumerate(starts)
                if any(p - radius <= m <= p + radius for p in positions)]

    def py_closest(starts, positions, radius):
        out = []
        for p in positions:
            best, bd = None, 10 ** 9
            for i, m in enumerate(starts):
                if p - radius <= m <= p + radius:
                    d = abs(m - p)
                    if d < bd:
                        bd, best = d, i
            if best is not None:
                out.append(best)
        return out

    mism = 0
    for _ in range(1000):
        starts = sorted(rng.sample(range(500), rng.randrange(0, 40)))
        positions = [rng.randrange(500) for _ in range(rng.randrange(0, 20))]
        radius = rng.choice([0, 1, 5, 90, 140, 1000])
        if (ct._rs_match_sel(positions, starts, radius, 0)
                != py_near(starts, positions, radius)
                or ct._rs_match_sel(positions, starts, radius, 1)
                != py_closest(starts, positions, radius)):
            mism += 1
            break
    check("randomized: 1000 near/closest selections agree", mism == 0,
          "mismatched=%d" % mism)

    # --- batched stem hits (rb_stem_hits_many) -----------------------------
    import re as _re
    mism = 0
    for _ in range(300):
        texts = ["".join(rng.choice(alphabet)
                         for _ in range(rng.randrange(0, 90)))
                 for _ in range(rng.randrange(1, 10))]
        terms = list({ct.token_stem(w) for w in words})
        want = [[terms.index(ct.token_stem(w))
                 if ct.token_stem(w) in terms else -1
                 for w in _re.findall(r"[a-z0-9']+", t.lower())]
                for t in texts]
        if ct._rs_stem_hits_many(texts, terms) != want:
            mism += 1
            break
    check("randomized: 300 batched stem sequences agree", mism == 0,
          "mismatched=%d" % mism)

    # --- the opt-out switch, in a cold process ----------------------------
    env = dict(os.environ, REBAR_FASTPATH="0")
    code = ("import sys, os; sys.path[:0] = [%r, %r];"
            "import organ.consumer.consumer_text as ct;"
            "print('off' if ct._anchor_lib() is None else 'on')"
            % (ROOT, os.path.join(ROOT, "organ", "consumer")))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, env=env).stdout.strip()
    check("REBAR_FASTPATH=0 leaves the Python rule in charge", out == "off", out)

    print("anchor_scan_rs_test: %s (%d check(s) failed)"
          % ("OK" if not FAIL else "FAIL", len(FAIL)))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
