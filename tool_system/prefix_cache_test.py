"""Gates for the decoder prefix-snapshot cache and forced-run batching.

Rust-only: this file imports organ.decoder_rs (ctypes + stdlib), never torch.
It needs the shipped checkpoint/dump and a release build of decoder-rs:

    decoder-rs: cargo build --release
    python3 tool_system/prefix_cache_test.py

Each gate pins one behaviour the cache must not lose:
- a put/get restores the same next row a prefill would have produced;
- tenants never share pages, even for identical snapshots;
- a wrong prefix or a mid-stream position is refused, not spliced;
- disk entries survive a cache instance (a process restart);
- a corrupt page is a miss, not a crash;
- memory and disk caps bound what is stored;
- purge removes one tenant and leaves the other;
- batched forced runs emit exactly the per-byte sequence.
"""
import ctypes
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from organ import decoder_rs as R  # noqa: E402

CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
LIB = os.path.join(REPO, "decoder-rs", "target", "release",
                   "librebar_decoder.so")
FAILS = []
SEEN = []


class Skip(Exception):
    """A gate this host cannot run (no checkpoint or Rust build)."""


def gate(name, ok, detail=None):
    SEEN.append(name)
    print("  %-64s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    if not ok:
        FAILS.append(name)
    return bool(ok)


def check(name, fn):
    try:
        fn()
    except Skip as e:
        print("  %-64s SKIP (%s)" % (name, e))
        return
    except Exception:
        import traceback
        gate(name, False, traceback.format_exc().splitlines()[-1])
        return
    gate(name, True)


def need():
    if not os.path.exists(CKPT):
        raise Skip("no %s" % CKPT)
    if not os.path.exists(LIB):
        raise Skip("no Rust library at %s" % LIB)
    stepper = R.load(CKPT, lib=LIB)
    if stepper is None:
        raise Skip("decoder_rs.load refused the checkpoint")
    return stepper


def prefix(n=96, salt=0):
    return [((i * 7 + salt) % 200) for i in range(n)]


def cache_for(stepper, directory=None, **kw):
    kw.setdefault("fingerprint", "prefix-cache-test")
    kw.setdefault("page_size", 4096)
    return R.PrefixCache(stepper.dec, directory=directory, **kw)


def test_put_get_restores_the_same_row():
    st = need()
    dec = st.dec
    with cache_for(st) as cache:
        toks = prefix()
        st.prefill(toks)
        snap = dec.snapshot()
        want = list(dec.step_into([65]))
        dec.restore(snap)
        dec.snap_free(snap)
        assert cache.put(toks, "acme", "alice", "decode")
        assert cache.get(toks, "acme", "alice", "decode")
        assert dec.position() == len(toks), dec.position()
        got = list(dec.step_into([65]))
        assert got == want, "restore did not replay the row"
        s = cache.stats()
        assert s["hits"] == 1 and s["puts"] == 1, s
        assert s["pages"] > 1, s


def test_tenants_do_not_share_pages():
    st = need()
    dec = st.dec
    with cache_for(st) as cache:
        toks = prefix(64, 3)
        st.prefill(toks)
        assert cache.put(toks, "acme", "alice", "decode")
        one = cache.stats()["pages"]
        assert cache.put(toks, "globex", "bob", "decode")
        two = cache.stats()["pages"]
        assert two == 2 * one, (one, two)
        dec.reset()
        assert cache.get(toks, "globex", "bob", "decode")
        assert not cache.get(toks, "acme", "alice", "other")
        dec.reset()
        assert cache.get(toks, "acme", "alice", "decode")


def test_wrong_prefix_or_position_is_refused():
    st = need()
    dec = st.dec
    with cache_for(st) as cache:
        toks = prefix(48, 5)
        st.prefill(toks)
        assert cache.put(toks, "acme", "alice", "decode")
        dec.reset()
        assert not cache.get(toks[:-1], "acme", "alice", "decode")
        st.prefill(prefix(10, 9))
        before = dec.position()
        assert not cache.get(toks, "acme", "alice", "decode")
        assert dec.position() == before, "a refused restore moved the handle"
        # put refuses a handle that is not at the end of the prefix.
        assert not cache.put(prefix(11, 9), "acme", "alice", "decode")


def test_disk_persists_and_bounds():
    st = need()
    dec = st.dec
    root = tempfile.mkdtemp(prefix="rebar-prefix-py-")
    try:
        toks = prefix(80, 7)
        st.prefill(toks)
        snap = dec.snapshot()
        want = list(dec.step_into([66]))
        dec.restore(snap)
        dec.snap_free(snap)
        c1 = cache_for(st, root, max_bytes=64 << 20)
        assert c1.put(toks, "acme", "alice", "decode")
        assert c1.stats()["disk_bytes"] > 0
        c1.close()
        # A fresh instance is what a restarted process sees.
        c2 = cache_for(st, root, max_bytes=64 << 20)
        assert c2.get(toks, "acme", "alice", "decode")
        assert c2.stats()["disk_hits"] >= 1
        assert list(dec.step_into([66])) == want
        # Another fingerprint must not read those files.
        c3 = cache_for(st, root, fingerprint="other-model")
        dec.reset()
        assert not c3.get(toks, "acme", "alice", "decode")
        c2.close()
        c3.close()
        # A tiny disk cap evicts what was written.
        c4 = cache_for(st, root, max_disk_bytes=1)
        assert c4.stats()["disk_bytes"] <= 1, c4.stats()
        c4.close()
        # A tiny memory cap bounds the pages, even to storing nothing.
        c5 = cache_for(st, None, max_bytes=1024)
        dec.reset()
        st.prefill(toks)
        c5.put(toks, "acme", "alice", "decode")
        s = c5.stats()
        assert s["bytes"] <= 1024 and s["entries"] == 0, s
        c5.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_corrupt_page_is_a_miss():
    st = need()
    dec = st.dec
    root = tempfile.mkdtemp(prefix="rebar-prefix-bad-")
    try:
        toks = prefix(64, 11)
        st.prefill(toks)
        c1 = cache_for(st, root)
        assert c1.put(toks, "acme", "alice", "decode")
        c1.close()
        page_dirs = []
        for base, _, files in os.walk(root):
            if any(f.endswith(".kvpg") for f in files):
                page_dirs.append(base)
        assert page_dirs, "no page file was written"
        victim = os.path.join(
            page_dirs[0],
            sorted(f for f in os.listdir(page_dirs[0])
                   if f.endswith(".kvpg"))[0])
        raw = bytearray(open(victim, "rb").read())
        raw[-1] ^= 0xFF
        open(victim, "wb").write(raw)
        c2 = cache_for(st, root)
        dec.reset()
        assert not c2.get(toks, "acme", "alice", "decode")
        assert c2.stats()["corruption"] >= 1, c2.stats()
        assert dec.position() == 0
        c2.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_purge_leaves_the_other_tenant():
    st = need()
    dec = st.dec
    root = tempfile.mkdtemp(prefix="rebar-prefix-purge-")
    try:
        toks = prefix(48, 13)
        st.prefill(toks)
        c = cache_for(st, root)
        assert c.put(toks, "acme", "alice", "decode")
        assert c.put(toks, "globex", "bob", "decode")
        assert c.purge("acme", "alice", "decode") == 1
        dec.reset()
        assert not c.get(toks, "acme", "alice", "decode")
        assert c.get(toks, "globex", "bob", "decode")
        c.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_batched_forced_runs_match_per_byte():
    from organ.grammar import dfa_for
    st = need()
    dec = st.dec
    dfa = dfa_for(["add {item} to my shopping list"])
    table = R.MaskDfaTable.from_dfa(dfa)
    prompt = [32, 33, 34, 35, 36]
    for temperature, seed in ((0.0, 0), (0.8, 5)):
        dec.reset()
        a = dec.sample_masked(prompt, 20, table, temperature=temperature,
                              seed=seed)
        dec.reset()
        b = dec.sample_masked(prompt, 20, table, temperature=temperature,
                              seed=seed, batch_forced=True)
        assert a == b, (temperature, a, b)
        assert a, "the grammar produced nothing"


def test_serving_shared_prefix_uses_the_cache():
    need()
    from organ import decoder as D
    root = tempfile.mkdtemp(prefix="rebar-prefix-serve-")
    saved = os.environ.get("REBAR_PREFIX_CACHE_DIR")
    try:
        base = prefix(48, 21)
        prompts = [base + [10 + i] + [65, 66, 67] for i in range(3)]
        tenant = ("acme", "alice", "decode")

        os.environ.pop("REBAR_PREFIX_CACHE_DIR", None)
        D._PREFIX_CACHE = None
        want = D.decode_prompts(prompts, max_new=3, constrain=False,
                                tenant=tenant)

        os.environ["REBAR_PREFIX_CACHE_DIR"] = root
        D._PREFIX_CACHE = None
        before = D.prefix_stats()
        got1 = D.decode_prompts(prompts, max_new=3, constrain=False,
                                tenant=tenant)
        got2 = D.decode_prompts(prompts, max_new=3, constrain=False,
                                tenant=tenant)
        after = D.prefix_stats()
        assert got1 == want, (got1, want)
        assert got2 == want, (got2, want)
        assert after["cache_hits"] > before["cache_hits"], (before, after)
        assert after["cache_puts"] > before["cache_puts"], (before, after)
    finally:
        if saved is None:
            os.environ.pop("REBAR_PREFIX_CACHE_DIR", None)
        else:
            os.environ["REBAR_PREFIX_CACHE_DIR"] = saved
        D._PREFIX_CACHE = None
        shutil.rmtree(root, ignore_errors=True)


GATES = [
    ("put/get restores the same row", test_put_get_restores_the_same_row),
    ("tenants never share pages", test_tenants_do_not_share_pages),
    ("wrong prefix or position is refused",
     test_wrong_prefix_or_position_is_refused),
    ("disk persists, and memory/disk caps bound",
     test_disk_persists_and_bounds),
    ("a corrupt page is a miss", test_corrupt_page_is_a_miss),
    ("purge removes one tenant", test_purge_leaves_the_other_tenant),
    ("batched forced runs match per-byte",
     test_batched_forced_runs_match_per_byte),
    ("serving's shared-prefix path uses the cache",
     test_serving_shared_prefix_uses_the_cache),
]


def main():
    print("prefix cache: tenant-scoped snapshots, dedup, persistence, parity")
    for name, fn in GATES:
        check(name, fn)
    print("\nPREFIX-CACHE-%s: %d gate(s), %d failed"
          % ("OK" if not FAILS else "FAILED", len(SEEN), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
