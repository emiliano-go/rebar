#!/usr/bin/env python3
"""Deep organ-core fusion: the typed context, the adapter and the decode hook.

What must hold before any fused number is read:

  * the two byte-safe modes are a mandatory core: an off value or a removal
    is a no-op, and an unknown word only fails to add an optional mode;
  * a fused context can only carry what the turn already holds: another
    owner's item and a credential are dropped, and the prefix is bounded;
  * the same fields, budget and clock produce the same prefix and the same
    fingerprint (deterministic across processes);
  * a value slot admits only grounded values (C1): a document value that is
    not verbatim in its evidence is not offered to the grammar, while the
    untouched template stays when nothing grounded matches;
  * the adapter seam is width-checked and a learned adapter without its
    checkpoint produces no rows instead of invented ones;
  * a hop chain bridges on the last grounded value and never re-packs a
    spent source (C3), and the chain stops when a hop brings nothing new;
  * with the Rust decoder present, memory rows at zero gain are the baseline
    bit for bit, a nonzero row moves it, and clear restores it; a library or
    stepper without the hook falls back to the baseline bytes;
  * ranking never reads the model's confidence (C5).

Run: python3 fusion_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ import fused_context as fc  # noqa: E402
from organ import fused_decode as fd  # noqa: E402
from organ import fusion_adapter as fa  # noqa: E402
from organ.vocab import EOT, TOOL_PREFIX  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    if not cond:
        fails += 1


def clear_env():
    for name in (fc.ENV, fc.BUDGET_ENV, fd.STRICT_ENV, "REBAR_FUSION_AT",
                 fa.ENV, fa.GAIN_ENV, fa.CKPT_ENV):
        os.environ.pop(name, None)


# -- the mode switch --------------------------------------------------------
clear_env()
gate("default ships grammar and trace",
     fd.modes() == frozenset(fd.DEFAULT_MODES)
     and fd.on("grammar") and fd.on("trace"), sorted(fd.modes()))
gate("fields and memory are opt-in", not fd.on("fields")
     and not fd.on("memory"))
for raw, want in ((None, set(fd.DEFAULT_MODES)), ("", set(fd.DEFAULT_MODES)),
                  ("0", set(fd.DEFAULT_MODES)),
                  ("off", set(fd.DEFAULT_MODES)),
                  ("none", set(fd.DEFAULT_MODES)),
                  ("grammar", set(fd.DEFAULT_MODES)),
                  ("fields,memory", set(fd.DEFAULT_MODES)
                   | {"fields", "memory"}),
                  ("score;veto", set(fd.DEFAULT_MODES)),
                  ("all", set(fd.MODES)),
                  ("default", set(fd.DEFAULT_MODES)),
                  ("all,-memory", set(fd.MODES) - {"memory"}),
                  ("-grammar,-trace", set(fd.DEFAULT_MODES)),
                  ("bogus", set(fd.DEFAULT_MODES))):
    if raw is None:
        os.environ.pop(fc.ENV, None)
    else:
        os.environ[fc.ENV] = raw
    gate("switch %r" % (raw,), fd.modes() == frozenset(want), sorted(fd.modes()))
clear_env()


# -- the typed context: isolation, secrets, determinism, budget -------------
from core_py.reason_context import ContextItem  # noqa: E402


def item(kind, text, key=None, value=None, owner=None, source=None, **meta):
    return ContextItem(source_id=source or ("%s:1" % kind), kind=kind,
                       text=text, key=key, value=value, owner=owner,
                       meta=meta)


class Env:
    def __init__(self, items, query="wifi"):
        self.items = items
        self.query = query


items = [item("record", "wifi is net7", key="wifi", value="net7",
              owner="alice", source="record:facts:1", score=3.0),
         item("record", "password is hunter2", key="password",
              value="hunter2", owner="alice", source="record:facts:2"),
         item("record", "car is polo", key="car", value="polo",
              owner="bob", source="record:facts:3"),
         item("record", "wifi is net9", key="wifi", value="net9",
              owner=None, source="record:legacy:4")]
ctx = fc.from_envelope(Env(items), user="alice")
names = [f.name for f in ctx.fields]
gate("another owner's item is dropped", "car" not in names, names)
gate("a credential is dropped", "password" not in names, names)
gate("an ownerless legacy row is kept as public",
     "wifi" in names, names)
anon = fc.from_envelope(Env(items), user=None)
anon_sources = [f.source_id for f in anon.fields]
gate("an unnamed user sees only public rows",
     "record:facts:1" not in anon_sources
     and "record:legacy:4" in anon_sources, anon_sources)
again = fc.from_envelope(Env(items), user="alice")
gate("same fields, same fingerprint",
     ctx.fingerprint() == again.fingerprint(), ctx.fingerprint())
gate("fingerprint changes with a field",
     fc.from_envelope(Env(items[:1]), user="alice").fingerprint()
     != ctx.fingerprint())

small = fc.from_envelope(Env(items), user="alice", budget_chars=12)
gate("the prefix respects the budget",
     len(small.prefix_text()) <= 12, repr(small.prefix_text()))
gate("dropping is counted", small.dropped >= 1, small.dropped)

pkg = {
    "task": {"intent": "q3 total", "scope": "doc:ledger"},
    "evidence": [{"source": {"doc_id": "ledger", "section": "Q3",
                             "start": 1, "end": 9},
                  "excerpt": "sales 4200", "score": 0.5}],
    "computed": [{"name": "total", "value": "4200",
                  "complete_population": True, "arithmetic_verified": True,
                  "refs": [{"doc_id": "ledger", "section": "Q3"}]}],
    "verification": {"complete_population": True,
                     "source_versions_valid": True,
                     "arithmetic_reconciled": True},
}
pctx = fc.from_package(pkg)
gate("computed value is fused and verified",
     any(f.name == "total" and f.verified for f in pctx.fields),
     [f.summary() for f in pctx.fields])
gate("verification travels with the package",
     pctx.verification.get("arithmetic_reconciled") is True)
gate("evidence keeps its source ref",
     any(f.source_id.startswith("ledger:Q3") for f in pctx.fields),
     pctx.sources())


# -- C1: a value slot admits only grounded values ---------------------------
doc_ctx = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="in the hall", kind="document",
                  source_id="doc:1",
                  evidence="the wifi router is in the hall"),
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1")))
gate("verbatim document value is grounded",
     doc_ctx.fields[0].grounded())
not_verbatim = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="basement", kind="document",
                  source_id="doc:2", evidence="the wifi router is in the hall"),))
gate("a document value not in its evidence is not grounded",
     not not_verbatim.fields[0].grounded())
gate("an ungrounded value is never offered to a slot",
     not_verbatim.value_for("wifi") == ())
gate("a record value is grounded by its provenance",
     doc_ctx.value_for("wifi") == ("net7",), doc_ctx.value_for("wifi"))

tmpls = ["remember that my {wifi} is {v}", "add {item} to my list"]
clear_env()
os.environ[fc.ENV] = "grammar"
narrowed = fd.value_templates(tmpls, doc_ctx)
gate("strict narrows a slot to the grounded value",
     "remember that my net7 is {v}" in narrowed
     and "remember that my {wifi} is {v}" not in narrowed, narrowed)
os.environ[fd.STRICT_ENV] = "0"
both = fd.value_templates(tmpls, doc_ctx)
gate("non-strict keeps the generic template",
     "remember that my {wifi} is {v}" in both
     and "remember that my net7 is {v}" in both)
os.environ[fd.STRICT_ENV] = "1"
gate("an unmatched slot keeps its template",
     "add {item} to my list" in fd.value_templates(tmpls, doc_ctx))
os.environ[fc.ENV] = "off"
gate("off cannot disable the grammar",
     "remember that my net7 is {v}" in fd.value_templates(tmpls, doc_ctx))
gate("no context is the baseline templates",
     fd.value_templates(tmpls, None) == tmpls)
clear_env()


# -- the adapter seam -------------------------------------------------------
rows, name = fa.rows_for(doc_ctx, 8)
gate("the hash adapter is the deterministic default",
     name == "hash" and rows is not None and len(rows) == len(doc_ctx.fields))
rows2, _ = fa.rows_for(doc_ctx, 8)
gate("adapters are deterministic", rows == rows2)
gate("row width is the requested width", all(len(r) == 8 for r in rows))
os.environ[fa.ENV] = "zero"
zrows, zname = fa.rows_for(doc_ctx, 8)
gate("the zero adapter injects nothing",
     zname == "zero" and all(v == 0.0 for r in zrows for v in r))
os.environ[fa.ENV] = "learned"
os.environ[fa.CKPT_ENV] = "/nonexistent/proj.npz"
lrows, lname = fa.rows_for(doc_ctx, 8)
gate("a learned adapter without its checkpoint falls back",
     lrows is None and "learned" in lname, lname)
clear_env()
gate("an unknown adapter name resolves to the default",
     fa.get("no-such-adapter").name == "hash")
os.environ[fa.ENV] = "no-such-adapter"
unknown_rows, unknown_why = fa.rows_for(doc_ctx, 8)
gate("an unknown adapter injects nothing and says why",
     unknown_rows is None and "no-such-adapter" in unknown_why, unknown_why)
clear_env()


# -- the prefill layout -----------------------------------------------------
prompt = [EOT] + list(b"hello") + list(TOOL_PREFIX)
os.environ[fc.ENV] = "fields"
head, hpos = fd.embed_prefix(prompt, doc_ctx)
gate("head fields follow the leading EOT",
     head[0] == EOT and hpos and hpos[0] == 2, hpos)
os.environ["REBAR_FUSION_AT"] = "tail"
tail, tpos = fd.embed_prefix(prompt, doc_ctx)
gate("tail fields precede the tool prefix",
     bytes(tail[-len(TOOL_PREFIX):]) == TOOL_PREFIX
     and tpos and tpos[0] > len(prompt) - len(TOOL_PREFIX), tpos)
os.environ[fc.ENV] = "off"
unchanged, nopos = fd.embed_prefix(prompt, doc_ctx)
gate("fields off leaves the prompt untouched",
     unchanged == prompt and nopos == ())
clear_env()


# -- the hop chain (C3) ------------------------------------------------------
def fld(name, value, src, kind="document", evidence=None):
    return fc.FusedField(name=name, value=value, kind=kind, source_id=src,
                         evidence=value if evidence is None else evidence)


first = fc.FusedContext(query="where did Ana work", fields=(
    fld("employer", "Acme", "doc:1", evidence="Ana worked at Acme"),
    fc.state_field("window", "2048")))
archive = {
    "Ana": first,
    "Acme": fc.FusedContext(query="", fields=(
        fld("city", "Lisbon", "doc:2", evidence="Acme is in Lisbon"),)),
    "Lisbon": fc.FusedContext(query="", fields=(
        fld("country", "Portugal", "doc:3", evidence="Lisbon, Portugal"),)),
}
calls = []


def retrieve(query, spent):
    calls.append((query, tuple(spent)))
    for key, found in archive.items():
        srcs = {f.source_id for f in found.fields}
        if key.lower() in query.lower() and not (srcs & set(spent)):
            return found
    return None


chain = fc.fuse_hops("where did Ana work", retrieve, max_hops=3)
gate("the first hop asks the original query",
     calls and calls[0][0] == "where did Ana work", calls[:1])
gate("a later hop bridges on the grounded value",
     len(calls) > 1 and calls[1][0].endswith("Acme"), calls[:2])
gate("a hop never re-packs a spent source",
     set(calls[1][1]) == {"doc:1", "organ:state"}
     and set(calls[2][1]) == {"doc:1", "organ:state", "doc:2"}, calls)
gate("the chain carries one hop per retrieval",
     len(chain.hops) == 3
     and [f.hop for f in chain.context().fields if f.kind != "state"]
     == [2, 1, 0], [f.hop for f in chain.context().fields])
gate("the chain's values stay distinct per hop",
     chain.context().value_for("city") == ("Lisbon",)
     and chain.context().value_for("country") == ("Portugal",))
gate("a hop with nothing new stops the chain",
     fc.fuse_hops("where did Ana work", lambda q, s: None, max_hops=3).hops
     == ())

proposals, final = fd.decode_chain(
    lambda c: "the answer is %s" % [f.value for f in c.fields
                                   if f.kind != "state"][0],
    first, retrieve, max_hops=3)
gate("decode_chain proposes once per hop",
     proposals == ["the answer is Acme", "the answer is Lisbon",
                   "the answer is Portugal"], proposals)
gate("decode_chain returns the grown context",
     final.value_for("country") == ("Portugal",))


# -- C5: confidence is not a ranking signal ---------------------------------
loud = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1", score=1.0),
    fc.FusedField(name="wifi", value="net9", kind="record",
                  source_id="record:2", score=0.1)))
quiet = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1", score=1.0),
    fc.FusedField(name="wifi", value="net9", kind="record",
                  source_id="record:2", score=0.1)))
gate("the model's confidence is not in the context",
     loud.fingerprint() == quiet.fingerprint()
     and not any("confidence" in f.summary() for f in loud.fields))


# -- failure semantics: one bad input is one missing field ------------------
class OddItem:
    source_id = "odd:1"
    kind = "not-a-fused-kind"
    text = "something"
    key = "odd"
    value = "v"
    owner = None
    meta = {}
    stale = False


odd = fc.from_envelope(Env([OddItem()]), user="alice")
gate("an unknown kind is skipped, not fatal",
     odd.fields == (), [f.summary() for f in odd.fields])
gate("a fingerprint survives a non-JSON verification value",
     bool(fc.replace(doc_ctx, verification={"row": object()}).fingerprint()))


# -- grounding: exact token, and whitespace is formatting -------------------
num_short = fc.FusedField(name="n", value="10", kind="document",
                          source_id="doc:n1", evidence="the total is 100")
num_exact = fc.FusedField(name="n", value="10", kind="document",
                          source_id="doc:n2", evidence="it costs $10")
wrapped = fc.FusedField(name="where", value="in the hall", kind="document",
                        source_id="doc:n3", evidence="the router is\n  in the"
                                                      " hall today")
gate("a number is grounded in its own token, not a longer one",
     not num_short.grounded())
gate("a number with its own token is grounded", num_exact.grounded())
gate("whitespace is formatting, not content", wrapped.grounded())


# -- retrieve arity is read from the signature, not from an exception ------
seen = []


def two_arg_boom(query, spent):
    seen.append((query, spent))
    raise TypeError("a real failure inside the retrieval")


try:
    fc.call_retrieve(two_arg_boom, "q", ("s",))
except TypeError:
    pass
gate("an inner TypeError is not retried as an arity probe", len(seen) == 1,
     seen)


def one_arg(query):
    seen.append(query)
    return "ok"


gate("a one-argument retrieve still runs",
     fc.call_retrieve(one_arg, "q", ("s",)) == "ok" and seen[-1] == "q")


# -- memory rows belong to the kept fields, not the first n -----------------
class _Stepper:
    can_fuse = True
    dim = 8


os.environ[fc.ENV] = "fields,memory"
many = fc.FusedContext(query="q", fields=(
    fc.FusedField(name="a", value="x" * 45, kind="record", source_id="s1"),
    fc.FusedField(name="b", value="y" * 45, kind="record", source_id="s2"),
    fc.FusedField(name="c", value="z", kind="record", source_id="s3"),
), budget=70)
_lines, _kept = many.lines()
_rows, _ = fd.rows_for(many, _Stepper(), tuple(range(len(_lines))))
_want, _ = fa.rows_for(fc.replace(many, fields=_kept), 8)
gate("rows follow the kept fields, not the first n",
     len(_kept) < len(many.fields) and _rows == _want,
     (len(_kept), len(many.fields)))
gate("a row/position mismatch injects nothing",
     fd.rows_for(many, _Stepper(), (1,))[0] is None)
clear_env()


# -- the trace is per decode, per thread ------------------------------------
import threading  # noqa: E402

os.environ[fc.ENV] = "trace"
fd.begin()
barrier = threading.Barrier(2)
traces = {}


def _fused_side():
    fd.note_proposal("answer", doc_ctx, adapter="hash", rows=1)
    barrier.wait()
    traces["fused"] = fd.last_trace()


def _plain_side():
    barrier.wait()
    fd.note_fallback("no fused context")
    traces["plain"] = fd.last_trace()


_t1 = threading.Thread(target=_fused_side)
_t2 = threading.Thread(target=_plain_side)
_t1.start()
_t2.start()
_t1.join()
_t2.join()
gate("one thread's verdict is not another's",
     traces["fused"] and traces["fused"]["fused"] is True
     and traces["plain"] and traces["plain"]["fused"] is False, traces)
fd.begin()
gate("begin clears the previous verdict", fd.last_trace() is None)
clear_env()


# -- the Rust hook: optional, position-targeted, bit-identical at zero ------
def rust_pair():
    try:
        from organ import decoder_rs
        from organ.decoder import _ckpt
        stepper = decoder_rs.load(_ckpt())
    except Exception:
        return None
    return stepper


st = rust_pair()
if st is None or not hasattr(st.dec, "set_fusion"):
    print("SKIP the Rust fusion hook (no library/dump/fusion binding here)")
else:
    dim = st.dim
    gate("the decoder reports its width", dim > 0, dim)
    prompt = [EOT] + list(b"hi")
    st.dec.reset()
    base = list(st.chunk(prompt))
    gate("zero gain is the baseline row",
         st.dec.set_fusion([0], [[0.0] * dim], gain=0.0) == 1
         and (st.dec.reset() or True)
         and list(st.chunk(prompt)) == base)
    st.dec.set_fusion([0], [[0.25] * dim], gain=1.0)
    st.dec.reset()
    moved = list(st.chunk(prompt))
    gate("a nonzero row moves the logits", moved != base)
    st.dec.clear_fusion()
    st.dec.reset()
    gate("clear restores the baseline", list(st.chunk(prompt)) == base)
    gate("a row outside the call is inert",
         st.dec.set_fusion([99], [[1.0] * dim], gain=1.0) == 1
         and (st.dec.reset() or True)
         and list(st.chunk(prompt)) == base)
    st.dec.clear_fusion()
    # The prefix cache's geometry tag carries the memory too: KV computed
    # under one memory must not be served to another or to the baseline.
    from organ import decoder_rs_runtime as _drs
    _pc = _drs.PrefixCache(st.dec)
    _tokens = [EOT] + list(b"hey")
    st.dec.clear_fusion()
    st.dec.reset()
    st.chunk(_tokens)
    gate("prefix put under no memory",
         _pc.put(_tokens, org="o", owner="u", scope="mem"))
    st.dec.reset()
    gate("prefix get under no memory",
         _pc.get(_tokens, org="o", owner="u", scope="mem"))
    st.dec.set_fusion([0], [[0.25] * dim], gain=1.0)
    st.dec.reset()
    st.chunk(_tokens)
    gate("a fused handle refuses the baseline entry",
         not _pc.get(_tokens, org="o", owner="u", scope="mem"))
    gate("prefix put under a memory",
         _pc.put(_tokens, org="o", owner="u", scope="mem"))
    st.dec.reset()
    gate("the same memory restores its entry",
         _pc.get(_tokens, org="o", owner="u", scope="mem"))
    st.dec.clear_fusion()
    gate("the baseline refuses the fused entry",
         not _pc.get(_tokens, org="o", owner="u", scope="mem"))
    # CrossFusion (decoder-rs/src/cross_fusion.rs), negotiated through
    # FEATURE_CROSS_FUSION: identity at a zero gate, nonzero injector moves
    # the logits, and the prefix cache refuses a snapshot taken under a
    # different injector identity.
    from organ import decoder_rs_runtime as R
    from organ.decoder_rs_geometry import FEATURE_CROSS_FUSION
    if not st.can_cross_fuse:
        print("SKIP the CrossFusion hook (decoder-rs built without "
              "the cross-fusion feature)")
    else:
        st.dec.reset()
        base = list(st.chunk(prompt))
        zero_w = [0.0] * (4 * dim * dim + dim)
        gate("a zero-gate injector is configured",
             st.dec.set_cross_fusion(0, 4, zero_w, [[0.0] * dim],
                                     mask=[1]) == 1)
        st.dec.set_features(st.dec.active_features | FEATURE_CROSS_FUSION)
        st.dec.reset()
        gate("zero-gate cross fusion is the baseline",
             list(st.chunk(prompt)) == base)
        gate("the zero-gate identity leaves the cache tag at zero",
             st.dec.cross_fusion_digest == 0)
        rng_w = [0.0] * (4 * dim * dim + dim)
        for i in range(dim):
            for proj in range(4):              # Wq, Wk, Wv, Wo diagonals
                rng_w[proj * dim * dim + i * dim + i] = 0.05
            rng_w[4 * dim * dim + i] = 0.2     # gate
        st.dec.set_cross_fusion(0, 4, rng_w, [[0.5] * dim], mask=[1])
        gate("a nonzero injector has a cache identity",
             st.dec.cross_fusion_digest != 0)
        st.dec.reset()
        moved = list(st.chunk(prompt))
        gate("a nonzero injector moves the logits", moved != base)
        pc = R.PrefixCache(st.dec)
        tokens = [EOT] + list(b"hey")
        st.dec.clear_cross_fusion()
        st.dec.set_features(st.dec.active_features & ~FEATURE_CROSS_FUSION)
        st.dec.reset()
        st.chunk(tokens)
        gate("prefix put under the baseline",
             pc.put(tokens, org="o", owner="u", scope="s"))
        st.dec.reset()
        gate("prefix get under the baseline",
             pc.get(tokens, org="o", owner="u", scope="s"))
        st.dec.set_cross_fusion(0, 4, rng_w, [[0.5] * dim], mask=[1])
        st.dec.set_features(st.dec.active_features | FEATURE_CROSS_FUSION)
        st.dec.reset()
        st.chunk(tokens)
        gate("a cross-fused handle refuses the baseline entry",
             not pc.get(tokens, org="o", owner="u", scope="s"))
        gate("prefix put under cross fusion",
             pc.put(tokens, org="o", owner="u", scope="s"))
        st.dec.reset()
        gate("the same injector restores its entry",
             pc.get(tokens, org="o", owner="u", scope="s"))
        st.dec.clear_cross_fusion()
        st.dec.set_features(st.dec.active_features & ~FEATURE_CROSS_FUSION)
        gate("the baseline refuses the cross-fused entry",
             not pc.get(tokens, org="o", owner="u", scope="s"))
        st.dec.clear_cross_fusion()


# -- deterministic fallback: no hook is the baseline bytes ------------------
class FakeStepper:
    can_fuse = False
    dim = 0

    def __init__(self):
        self.rows = []

    def set_fusion(self, positions, rows, gain=1.0):
        self.rows.append(rows)
        return len(rows)

    def clear_fusion(self):
        pass


os.environ[fc.ENV] = "memory"
fake = FakeStepper()
fused_rows, why = fd.rows_for(doc_ctx, fake, (1, 2))
gate("no Rust hook means no rows, and a reason",
     fused_rows is None and "hook" in why, why)
gate("memory mode is still refused without the hook",
     fd.rows_for(doc_ctx, fake, (1, 2))[0] is None)
clear_env()

# -- the fused-core bundle is the same turn context --------------------------
from organ import fused_core as fcore  # noqa: E402

bundle = fcore.Bundle(query="wifi", user="alice")
bundle.add(fcore.value_slot("wifi", "net7", "record:1", owner="alice",
                           score=2.0))
bundle.add(fcore.evidence_slot("the router is in the hall", "doc:1",
                              owner="alice"))
bundle.add(fcore.memory_slot("car", "polo", "mem:1", owner="bob"))
bundle.add(fcore.check_slot("sum", "ok", "calc:1"))
bundle.add(fcore.value_slot("secret", "hunter2", "record:2", owner="alice"))
bctx = fc.from_bundle(bundle, user="alice")
bnames = [f.name for f in bctx.fields]
gate("bundle: another owner's slot is dropped", "car" not in bnames, bnames)
gate("bundle: a credential slot is dropped", "secret" not in bnames, bnames)
gate("bundle: slot kinds map to fused kinds",
     {f.name: f.kind for f in bctx.fields}.get("wifi") == "record"
     and {f.name: f.kind for f in bctx.fields}.get("sum") == "computed",
     sorted((f.name, f.kind) for f in bctx.fields))
gate("bundle: the same bundle reads the same twice",
     bctx.fingerprint() == fc.from_bundle(bundle, user="alice").fingerprint())


# -- the per-hop verifier (C3) -----------------------------------------------
bad_hop = fc.FusedContext(query="", fields=(
    fc.FusedField(name="when", value="2026-02-30", kind="record",
                  source_id="rec:bad"),
    fc.FusedField(name="amount", value="42 kg", kind="record",
                  source_id="rec:kg")))
rejecting = fc.HopChain(query="how many dollars").extend(bad_hop)
gate("the verifier rejects an impossible date and a wrong unit",
     rejecting.hops == () and len(rejecting.verdicts[0]["rejected"]) == 2,
     rejecting.verdicts)
gate("a rejected hop never becomes the bridge",
     rejecting.bridge() == "how many dollars", rejecting.bridge())
kept_hop = fc.HopChain(query="when is it").extend(fc.FusedContext(query="", fields=(
    fc.FusedField(name="when", value="2026-12-18", kind="record",
                  source_id="rec:ok"),)))
gate("a verified hop is kept and bridged",
     len(kept_hop.hops) == 1 and kept_hop.bridge().endswith("2026-12-18"),
     kept_hop.bridge())
in_q = fc.HopChain(query="who is Acme").extend(first)
gate("a value already in the question is not bridged again",
     in_q.bridge() == "who is Acme", in_q.bridge())


# -- failure is the one-shot fallback ----------------------------------------
def boom(query, spent):
    raise RuntimeError("archive down")


props, final = fd.decode_chain(lambda c: "first", first, boom, max_hops=3)
gate("a retrieval failure keeps the one-shot proposal",
     props == ["first"] and final.query == first.query, props)
gate("a chain with no retrievable move is one hop",
     len(fc.fuse_hops("where did Ana work", boom, max_hops=3).hops) == 0)


# -- the union is bounded, newest evidence first ----------------------------
h0 = fc.FusedContext(query="", fields=(fc.FusedField(
    name="a", value="A" * 40, kind="record", source_id="r:1"),))
h1 = fc.FusedContext(query="", fields=(fc.FusedField(
    name="b", value="B" * 8, kind="record", source_id="r:2"),))
union = fc.merge(h0, h1, budget_chars=30)
gate("the newest hop survives a tight union budget",
     [f.name for f in union.fields] == ["b"], union.summary())
ranked = fc.merge(fc.FusedContext(query="q", fields=(
    fc.FusedField(name="a", value="A", kind="record", source_id="r:a",
                  score=0.5),
    fc.FusedField(name="b", value="B", kind="record", source_id="r:b",
                  score=0.5, verified=True))), budget_chars=100)
gate("verified evidence ranks before unverified at the same score",
     [f.name for f in ranked.fields] == ["b", "a"],
     [f.name for f in ranked.fields])

# -- the decoder hook: per-hop decode is opt-in ------------------------------
from organ import decoder as dec  # noqa: E402

_calls = []


def _fake_decode(text, max_new=200, constrain=None, templates=None,
                 emit=None, fused=None):
    _calls.append(None if fused is None else fused.fingerprint())
    return "proposal %d" % len(_calls)


_orig_decode = dec._decode
dec._decode = _fake_decode
try:
    dec._CACHE.clear()
    os.environ[fc.ENV] = "hops,trace"
    out = dec.decode("where did Ana work", fused=first, retrieve=retrieve,
                     max_hops=3)
    gate("the decoder runs one proposal per hop", len(_calls) == 3, _calls)
    gate("the decoder returns the last hop's proposal",
         out == "proposal 3", out)
    trace = fd.last_trace() or {}
    gate("the hop chain leaves a trace",
         trace.get("chain") is True and trace.get("hops") == 3
         and len(trace.get("proposals") or ()) == 3, trace.get("hops"))
    # A hop's memory rows must survive the chain's own note: the chain note
    # replaces the last decode's note, so without hop_memory an injected hop
    # would read as "never reached the decoder".
    fd.begin()
    _chain = fc.HopChain(query="where did Ana work").extend(first, verify=False)
    fd.note_chain(_chain, ["proposal"], [
        {"rows": 4, "memory": "injected", "fields": 1, "matched": ["doc:1"]},
        {"rows": 0, "memory": "memory mode off", "fields": 1}])
    _trace = fd.last_trace() or {}
    gate("the chain trace keeps each hop's memory rows",
         _trace.get("rows") == 4 and len(_trace.get("hop_memory") or ()) == 2
         and _trace["hop_memory"][0]["memory"] == "injected",
         _trace.get("hop_memory"))
    os.environ[fc.ENV] = "off"
    one = dec.decode("where did Ana work", fused=first, retrieve=retrieve)
    gate("without the hops mode the decoder is one-shot",
         len(_calls) == 4 and one == "proposal 4", _calls[-1])
    os.environ[fc.ENV] = "hops"
    dec._CACHE.clear()
    a = dec.decode("cache probe", fused=first, retrieve=lambda q, s: None)
    b = dec.decode("cache probe", fused=h1, retrieve=lambda q, s: None)
    gate("a different fused context is not served from the cache",
         a != b, (a, b))
    os.environ[fc.ENV] = "fields,memory"
    base_key = dec._fused_key(first)
    os.environ["REBAR_FUSION_AT"] = "tail"
    gate("the cache key follows the field position",
         dec._fused_key(first) != base_key)
    os.environ.pop("REBAR_FUSION_AT", None)
    os.environ[fd.STRICT_ENV] = "0"
    gate("the cache key follows strict narrowing",
         dec._fused_key(first) != base_key)
    os.environ.pop(fd.STRICT_ENV, None)
    os.environ[fa.GAIN_ENV] = "2.0"
    gate("the cache key follows the adapter gain",
         dec._fused_key(first) != base_key)
    os.environ.pop(fa.GAIN_ENV, None)
    os.environ[fc.ENV] = "hops,memory"
    os.environ[fa.GAIN_ENV] = "0.5"
    dec._CACHE.clear()
    g1 = dec.decode("gain probe", fused=first, retrieve=lambda q, s: None)
    os.environ[fa.GAIN_ENV] = "0.9"
    g2 = dec.decode("gain probe", fused=first, retrieve=lambda q, s: None)
    gate("a changed adapter gain is not served from the cache", g1 != g2,
         (g1, g2))
finally:
    dec._decode = _orig_decode
    clear_env()


# -- the fallback retriever stays inside the turn's envelope ----------------
from core_py import fallback as fb  # noqa: E402
from core_py import reason_context as rc  # noqa: E402


class Ctl:
    user = "alice"
    actor = "alice"
    _reason_ctx = Env([item("record", "wifi is net7", key="wifi", value="net7",
                            owner="alice", source="record:1"),
                       item("record", "car is polo", key="car", value="polo",
                            owner="bob", source="record:2"),
                       item("record", "city is Lisbon", key="city",
                            value="Lisbon", owner="alice",
                            source="record:3")], query="wifi")


asked = []
_orig_select = rc.select


def _fake_select(query, items, user=None, **kw):
    asked.append((query, [i.source_id for i in items], user))
    return Env(items, query=query)


rc.select = _fake_select
try:
    ret = fb.FallbackMixin._fused_hop_retriever(Ctl())
    got = ret("bridge query", {"record:1"})
finally:
    rc.select = _orig_select
gate("a hop asks with the bridge query, the unspent items and the owner",
     asked == [("bridge query", ["record:2", "record:3"], "alice")], asked)
gate("a hop returns the re-selected context",
     got is not None and got.query == "bridge query", got)
gate("a hop keeps only the turn owner's items",
     "car" not in [f.name for f in got.fields], [f.name for f in got.fields])
gate("no envelope means no retriever",
     fb.FallbackMixin._fused_hop_retriever(
         type("C", (), {"user": "a"})()) is None)

# -- the product chain: opt-in, bridged, spent-excluding, falls back --------

os.environ.pop(fb.CHAIN_ENV, None)
os.environ.pop(fb.CHAIN_HOPS_ENV, None)
gate("the product hop chain is off by default", fb._chain_hops() == 0)
os.environ[fb.CHAIN_ENV] = "1"
gate("the chain defaults to two hops", fb._chain_hops() == 2)
os.environ[fb.CHAIN_HOPS_ENV] = "99"
gate("the hop count is clamped", fb._chain_hops() == fb.CHAIN_MAX_HOPS)
os.environ[fb.CHAIN_HOPS_ENV] = "2"

product_calls = []


def product_retrieve(query, spent):
    product_calls.append((query, tuple(spent)))
    return retrieve(query, spent)


prop, _final, note = fb._run_chain(
    lambda c: "the answer is %s" % [f.value for f in c.fields
                                   if f.kind != "state"][0],
    first, product_retrieve, 3)
gate("the product chain bridges hop by hop",
     prop == "the answer is Portugal"
     and note["bridges"] == ["Acme", "Lisbon", "Portugal"], note)
gate("the product chain spends every source it packed",
     set(note["spent"]) == {"doc:1", "doc:2", "doc:3", "organ:state"},
     note["spent"])
gate("the retrieve call receives the spent set",
     set(product_calls[0][1]) == {"doc:1", "organ:state"}
     and set(product_calls[1][1]) == {"doc:1", "doc:2", "organ:state"},
     product_calls[:2])


def _boom(query, spent):
    raise RuntimeError("archive down")


prop, _final, note = fb._run_chain(lambda c: "Acme", first, _boom, 2)
gate("a retrieval failure stops the chain without raising",
     prop == "Acme" and not note["fallback"], (prop, note["fallback"]))
prop, _final, note = fb._run_chain(lambda c: "", first,
                                  lambda q, s: None, 2)
gate("a chain with no proposal falls back",
     prop is None and note["fallback"], note["fallback"])

_seen = {}
_orig_collect, _orig_select = rc.collect, rc.select


def _fake_collect(ctl, query, user="default", session_id=None):
    return [rc.ContextItem(source_id="s1", kind="document",
                           text="Acme is in Lisbon", owner=user),
            rc.ContextItem(source_id="s2", kind="document",
                           text="Lisbon is in Portugal", owner=user)]


def _fake_select(query, items, user=None, **kw):
    _seen["items"] = [it.source_id for it in items]
    return rc.ContextEnvelope(query=query, items=list(items))


rc.collect, rc.select = _fake_collect, _fake_select
try:
    got = fb._chain_retrieve(None, "alice", None)("Acme", {"s1"})
    gone = fb._chain_retrieve(None, "alice", None)("Acme", {"s1", "s2"})
finally:
    rc.collect, rc.select = _orig_collect, _orig_select
gate("retrieve drops spent sources before selecting",
     _seen.get("items") == ["s2"], _seen)
gate("retrieve returns the fresh typed context",
     got is not None and got.sources() == ["s2"], got and got.sources())
gate("retrieve returns None when every source is spent", gone is None)
os.environ.pop(fb.CHAIN_ENV, None)
os.environ.pop(fb.CHAIN_HOPS_ENV, None)

print("FUSION-%s (%d failed)" % ("OK" if not fails else "FAILED", fails))
sys.exit(1 if fails else 0)
