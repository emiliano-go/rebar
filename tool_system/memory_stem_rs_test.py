#!/usr/bin/env python3
"""Equivalence gate for the batched memory stems (organ-rs `rb_mem_stem_sets_many`).

organ/consumer/memory_evidence.py builds `{_stem(t) for t in _toks(sent)}` for
every sentence of a memory archive on every question. The same rule is in
organ-rs (`ffi::mem_stem_set`) and is called in-process through ctypes. This
suite pins the Rust result against the Python rule on golden and randomized
text, pins `_idf`/`rank_evidence` to the same answers with and without the
precomputed sets, and pins the opt-out switch.

Skipped, with a line saying so, when librebar_organ.so is not built.

Run: python3 tool_system/memory_stem_rs_test.py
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

import organ.consumer.memory_evidence as me  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print("%-62s %s  %s" % (name, "ok  " if ok else "FAIL", str(detail)[:120]))
    if not ok:
        FAIL.append(name)


def py_sets(texts):
    return [{me._stem(t) for t in me._toks(s)} for s in texts]


def with_python(fn, *args):
    """Run `fn` with the Rust path forced off, then restore the loaded library."""
    lib, tried = me._MEM_LIB, me._MEM_TRIED
    me._MEM_LIB, me._MEM_TRIED = None, True
    try:
        return fn(*args)
    finally:
        me._MEM_LIB, me._MEM_TRIED = lib, tried


ALPHABET = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            " .,;:!?'\"-_/()[]{}#\n\t")
UNICODE = ["é", "ü", "İ", "ß", "東京", "naïve", "café", "ﬁ", "Ω", "🙂", "\u0301"]


def random_text(rng, unicode_too=False):
    n = rng.randrange(0, 90)
    chars = [rng.choice(ALPHABET) for _ in range(n)]
    if unicode_too:
        for _ in range(rng.randrange(0, 6)):
            chars.insert(rng.randrange(0, len(chars) + 1), rng.choice(UNICODE))
    return "".join(chars)


def main():
    lib = me._mem_lib()
    if lib is None:
        print("SKIP memory_stem_rs_test: librebar_organ.so not built "
              "(cargo build --release --manifest-path organ-rs/Cargo.toml)")
        return 0

    # -- golden strings -----------------------------------------------------
    golden = [
        "",
        "I completed a degree in Business Administration at the state "
        "university.",
        "degrees degree biking bikes bike visited visiting",
        "café Riga 2024/05/01 (Mon) 10:00",
        "İstanbul is  not    a token",
        "123 456789 abc123 5th",
    ]
    got = me._stem_sets(golden)
    want_golden = py_sets(golden)
    check("golden sentences agree with the Python rule", got == want_golden,
          "%r" % (got,))

    # -- randomized ASCII and mixed-script text ----------------------------
    rng = random.Random(20261223)
    ascii_texts = [random_text(rng) for _ in range(500)]
    uni_texts = [random_text(rng, unicode_too=True) for _ in range(500)]
    for label, texts in (("ASCII", ascii_texts), ("mixed-script", uni_texts)):
        got = me._stem_sets(texts)
        want = py_sets(texts)
        bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
        detail = ("first mismatch %r: %r vs %r"
                  % (texts[bad[0]], got[bad[0]], want[bad[0]]) if bad else "")
        check("%s: 500 random texts agree" % label, not bad, detail)

    # -- _idf and rank_evidence see the same archive ------------------------
    archive_texts = [
        "I completed a degree in Economics at the state university.",
        "I work at Globex as a software engineer on the platform team.",
        "My dog is Archie and I live in Seattle.",
        "I have read 300 pages of the book so far.",
        "I now have four bikes after buying a gravel bike.",
        "The assistant said Seattle is rainy in winter.",
    ] * 20
    sents = [(None, "user", s, i // 4) for i, s in enumerate(archive_texts)]
    qa = me.analyze("What degree did I complete at the state university?")
    ss = me._stem_sets([s[2] for s in sents])
    idf_rs = me._idf(sents, ss)
    idf_py = with_python(me._idf, sents)
    check("_idf agrees on 120 sentences", idf_rs == idf_py,
          "%d stems" % len(idf_rs))
    ranked_rs = me.rank_evidence(sents, qa, idf_rs, stem_sets=ss)
    ranked_py = with_python(me.rank_evidence, sents, qa, idf_py)
    same = len(ranked_rs) == len(ranked_py) and all(
        a[:2] == b[:2] and a[3:] == b[3:] and round(a[0], 6) == round(b[0], 6)
        for a, b in zip(ranked_rs, ranked_py))
    check("rank_evidence agrees with and without the sets", same,
          "%d ranked" % len(ranked_rs))

    # -- opt-out switch -----------------------------------------------------
    me._MEM_LIB, me._MEM_TRIED = None, False
    saved = os.environ.get("REBAR_FASTPATH")
    os.environ["REBAR_FASTPATH"] = "0"
    try:
        off = me._mem_lib()
        sets_off = me._stem_sets(golden)
    finally:
        if saved is None:
            os.environ.pop("REBAR_FASTPATH", None)
        else:
            os.environ["REBAR_FASTPATH"] = saved
        me._MEM_LIB, me._MEM_TRIED = lib, True
    check("REBAR_FASTPATH=0 falls back to the Python rule",
          off is None and sets_off == want_golden,
          "lib=%r sets_equal=%r" % (off, sets_off == want_golden))

    code = ("import os,sys;os.environ['REBAR_FASTPATH']='0';"
            "sys.path.insert(0,%r);sys.path.insert(0,%r);"
            "import organ.consumer.memory_evidence as m;"
            "print('OFF' if m._mem_lib() is None else 'ON')"
            % (ROOT, os.path.join(ROOT, "organ", "consumer")))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True).stdout.strip()
    check("a fresh process with the switch off never loads the library",
          out == "OFF", out)

    print("\nmemory_stem_rs_test: %d failure(s)" % len(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
