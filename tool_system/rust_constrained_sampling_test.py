"""Rust whole-generation sampling and grammar masking.

rb_sample moved the unconstrained sampling loop into decoder-rs; rb_sample_masked
adds the canonical grammar as an immutable byte DFA, so Rust owns the grammar
cursor and masking costs no Python crossing per byte. This suite pins:
the ABI is refused when it does not match, one seed replays and another does
not, masked greedy agrees with the Python stepper path byte for byte on 20
canonical prompts, masked sampling never leaves the grammar over 200
consecutive bytes, and sample_decode's public shape is unchanged.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

CKPT = os.environ.get(
    "REBAR_INTENT_CKPT",
    os.path.join(REPO, "models", "rebar-intent-v3d.pt"))
PROMPT = b"add milk to my shopping list"
TOOL_PREFIX = b"\ntool> "
VALUES = ["milk", "eggs", "Friday", "the dentist", "2 apples", "a lamp",
          "Beyonce", "the meeting at 3", "bread", "the blue one"]


def gate(name, ok, detail=None):
    print("  %-66s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    return bool(ok)


def fill(template, i):
    """A canonical instance: every slot gets a value, cycled by prompt index."""
    out, j = [], 0
    for part in template.split("}"):
        if "{" in part:
            lit, _slot = part.split("{", 1)
            out.append(lit)
            out.append(VALUES[(i + j) % len(VALUES)])
            j += 1
        else:
            out.append(part)
    return "".join(out)


def main():
    os.environ["REBAR_DECODE_CACHE"] = "0"
    os.environ["REBAR_DECODER_BACKEND"] = "rust"
    os.environ.setdefault("REBAR_THINK", "off")
    lib = os.environ.get("REBAR_DECODER_RS_LIB", "").strip()
    try:
        from organ import decoder_rs
    except Exception as e:
        print("SKIPPED: no decoder_rs (%s)" % e)
        return 0
    if not os.path.exists(CKPT):
        print("SKIPPED: no checkpoint at %s" % CKPT)
        return 0
    passed = 0
    total = 0

    def g(name, ok, detail=None):
        nonlocal passed, total
        total += 1
        if gate(name, ok, detail):
            passed += 1

    # ---- the ABI is refused when it does not match ----------------------
    abi = getattr(decoder_rs, "ABI_VERSION", None)
    check = getattr(decoder_rs, "check_abi", None)
    g("the binding's ABI constant is 5", abi == 5, abi)
    try:
        check(abi)
        ok = check is not None
    except (RuntimeError, TypeError):
        ok = False
    g("a matching ABI is accepted", ok)
    try:
        check(abi - 1)
        refused = False
    except (RuntimeError, TypeError):
        refused = check is not None
    g("a mismatched ABI raises", refused)
    # And the refusal is on the load path, not only in the helper.
    mismatched = False
    if abi is not None:
        decoder_rs.ABI_VERSION = abi + 100
        try:
            mismatched = decoder_rs.load(CKPT, lib=lib or None) is None
        finally:
            decoder_rs.ABI_VERSION = abi
    g("load() refuses a library whose ABI differs", mismatched)

    st = decoder_rs.load(CKPT, lib=lib or None)
    if st is None:
        print("SKIPPED: no fresh Rust dump for %s" % CKPT)
        return 0
    dec = st.dec
    if not getattr(dec, "can_sample", False):
        g("the library exports rb_sample", False)
        return 1
    g("the library exports rb_sample", True)
    g("the library exports rb_sample_masked",
      getattr(dec, "can_sample_masked", False))

    import organ.decoder as D
    from organ.grammar import Grammar, dfa_for

    templates = D.battery_templates()
    eot = decoder_rs.EOT
    prompt = [eot] + list(PROMPT) + list(TOOL_PREFIX)
    try:
        # ---- unmasked determinism by seed -------------------------------
        dec.reset()
        a = dec.sample(prompt, 16, 4.0, 1.0, 12345)
        dec.reset()
        b = dec.sample(prompt, 16, 4.0, 1.0, 12345)
        g("the same seed draws the same ids", a == b, (a, b))
        dec.reset()
        c = dec.sample(prompt, 16, 4.0, 1.0, 12346)
        g("a different seed draws different ids", a != c, (a, c))
        g("the output is bounded and never contains EOT",
          len(a) <= 16 and all(t != eot for t in a), a)

        # ---- masked greedy equals the Python stepper path ---------------
        table = D._rust_mask_table(Grammar(templates))
        g("the canonical grammar is expressible as a DFA table",
          table is not None)

        def python_greedy(fsm, p, max_new):
            """Today's stepper rule: _keep_mask + first-max, one byte at a
            time (organ/decoder.py's _pick_np_raw)."""
            row = list(st.chunk(p))
            out = []
            for _ in range(max_new):
                keep = D._keep_mask(fsm)
                best, bestv = None, None
                for i, v in enumerate(row):
                    if keep[i] and (bestv is None or v > bestv):
                        best, bestv = i, v
                if best in (eot, 10):
                    break
                out.append(best)
                if not fsm.step(best):
                    break
                row = list(st.byte(best))
            return out

        pairs = 0
        diffs = []
        for i in range(20):
            text = fill(templates[i % len(templates)], i)
            p = [eot] + list(text.encode()) + list(TOOL_PREFIX)
            dec.reset()
            got = dec.sample_masked(p, 24, table, 0.0, 1.0, 0)
            want = python_greedy(Grammar(templates), p, 24)
            if got == want:
                pairs += 1
            else:
                diffs.append((text, got, want))
        g("masked greedy equals the Python path on 20 prompts",
          pairs == 20, diffs[:3])

        # ---- masked sampling stays inside the grammar -------------------
        # The tail literal is longer than the budget, so termination cannot
        # be legal before 200 bytes: every byte of a 200-byte run is a live
        # grammar step, and each one is checked against Grammar.allowed().
        long_tmpl = "note {a} " + "z" * 200
        long_table = D._rust_mask_table(Grammar([long_tmpl]))
        p = [eot] + list(b"note ") + list(TOOL_PREFIX)
        dec.reset()
        ids = dec.sample_masked(p, 200, long_table, 1.3, 1.0, 4242)
        fsm = Grammar([long_tmpl])
        inside = True
        bad = None
        for b in ids:
            allow, _term = fsm.allowed()
            if b not in allow:
                inside = False
                bad = b
                break
            if not fsm.step(b):
                inside = False
                bad = b
                break
        g("masked sampling produced 200 consecutive bytes",
          len(ids) == 200, len(ids))
        g("every sampled byte was mask-allowed by the grammar", inside, bad)

        # ---- sample_decode's public shape ------------------------------
        outs = D.sample_decode("add milk to my shopping list", k=2, temp=0.7,
                               max_new=4, seed=123, top_p=1.0)
        g("sample_decode still returns k strings",
          isinstance(outs, list) and len(outs) == 2
          and all(isinstance(s, str) for s in outs), outs)
        couts = D.sample_decode("add milk to my shopping list", k=2, temp=0.7,
                                max_new=8, constrain=True, seed=5)
        valid = True
        for s in couts:
            gg = Grammar(templates)
            for byte in s.encode():
                if not gg.step(byte):
                    valid = False
                    break
        g("constrained sample_decode returns in-grammar strings",
          isinstance(couts, list) and len(couts) == 2
          and all(isinstance(s, str) for s in couts) and valid, couts)
        g("the Rust sample path did not load a torch model",
          getattr(D, "_M", None) is None, getattr(D, "_M", None))
    finally:
        dec.close()

    print("\nrust-constrained-sampling: %d of %d passed" % (passed, total))
    print("rust-constrained-sampling: %s"
          % ("OK" if passed == total else "FAILED"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
