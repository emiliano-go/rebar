#!/usr/bin/env python3
"""Gates for the latent-tool-context organ (latent_context.py).

The organ is measured elsewhere on LongMemEval; these gates pin the
properties a score depends on: determinism (order-independent store
revision, stable mount id and state), provenance (every record names its
document, turn and date), exact replay (a corrupted cache is refused, not
half-read), and the counterfactual gates (masking the evidence removes the
answer, shuffling does not change it, an unrelated question computes
nothing).  No benchmark data is read here.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import latent_context as LC  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:240]))
    if not cond:
        fails += 1


SESSIONS = [
    ("s000.md", """### s000.md (text)
# Session s000 - 2022/02/20 (Sun) 12:15

## 00 User (2022/02/20 (Sun) 12:15)

I started working with Rachel on 2/15 and I live in Berlin.

## 01 Assistant (2022/02/20 (Sun) 12:16)

Good luck with the house search.
"""),
    ("s001.md", """### s001.md (text)
# Session s001 - 2022/03/02 (Wed) 09:00

## 00 User (2022/03/02 (Wed) 09:00)

I attended the Sunday mass at St. Mary's Church on January 2nd, and it was lovely.

## 01 Assistant (2022/03/02 (Wed) 09:01)

Glad you enjoyed it.
"""),
    ("s002.md", """### s002.md (text)
# Session s002 - 2022/03/10 (Thu) 18:00

## 00 User (2022/03/10 (Thu) 18:00)

By the way, I just came from the Ash Wednesday service at the cathedral on February 1st.
"""),
    ("s003.md", """### s003.md (text)
# Session s003 - 2022/04/01 (Fri) 10:00

## 00 User (2022/04/01 (Fri) 10:00)

My new stand mixer broke down last month and I bought a coffee maker about three weeks ago.
"""),
]
DATES = {name: text.split("\n")[1].split(" - ")[1].split(" (")[0].replace("/", "-")
         for name, text in SESSIONS}


def build(sessions=SESSIONS):
    return LC.compile_sections(sessions, DATES)


def main():
    store = build()
    gate("store is non-empty", len(store) > 0, len(store))
    gate("revision is content-addressed", len(store.revision) == 16,
         store.revision)

    shuffled = build(list(reversed(SESSIONS)))
    gate("store revision is order-independent",
         shuffled.revision == store.revision,
         (store.revision, shuffled.revision))

    masked = build([s for s in SESSIONS if s[0] != "s001.md"])
    q = ("How many days had passed between the Sunday mass at St. Mary's "
         "Church and the Ash Wednesday service at the cathedral?")
    m = LC.mount_for_question(store, q, "2022-04-02")
    gate("span question computes a value", bool(m.computed),
         [c["value"] for c in m.computed])
    gate("span value is 30 days", m.computed and m.computed[0]["value"] == "30 days",
         [c["value"] for c in m.computed])
    gate("span answer cites two records",
         m.computed and len(m.computed[0]["refs"]) == 2,
         m.computed)
    gate("every record has a source", all(r.source.doc for r in m.records),
         [(r.source.doc, r.source.turn, r.date) for r in m.records])
    gate("sources name the documents",
         {s.doc for s in m.sources} == {"s001.md", "s002.md"},
         [s.doc for s in m.sources])

    mm = LC.execute(masked, LC.parse_call(q, "2022-04-02"))
    gate("masked evidence does not answer", not mm.computed, mm.reason)

    sh = LC.execute(store, LC.parse_call(q, "2022-04-02"))
    gate("shuffled store gives the same mount id",
         LC.execute(build(list(reversed(SESSIONS))),
                    LC.parse_call(q, "2022-04-02")).mount_id() == sh.mount_id())

    unrelated = LC.execute(store, LC.parse_call(
        "How many days between the rocket launch and the submarine dive?",
        "2022-04-02"))
    gate("unrelated question computes nothing", not unrelated.computed,
         unrelated.reason)

    mixer = LC.execute(store, LC.parse_call(
        "Which happened first, the stand mixer breakdown or the coffee maker "
        "purchase?", "2022-04-02"))
    gate("choice order uses relative dates", bool(mixer.computed),
         [c["value"] for c in mixer.computed])
    gate("stand mixer (last month) precedes coffee maker (three weeks ago)",
         mixer.computed and "stand mixer" in mixer.computed[0]["value"],
         [c["value"] for c in mixer.computed])

    state = m.state()
    gate("state has the fixed width", len(state) == LC.STATE_DIM, len(state))
    gate("state is normalized",
         abs(sum(x * x for x in state) - 1.0) < 1e-3,
         sum(x * x for x in state))
    gate("state is deterministic", m.state() == LC.mount_for_question(
        store, q, "2022-04-02").state())

    with tempfile.TemporaryDirectory() as td:
        path = LC.save_mount(m, td)
        got = LC.replay(m.mount_id(), td)
        gate("replay returns the mounted bytes",
             got.get("store") == m.store_revision and "records" in got, path)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(got and json.dumps(dict(got, store="edited")))
        bad = LC.replay(m.mount_id(), td)
        gate("a corrupted cache is content_changed",
             bad.get("error") == "content_changed", bad)
        gate("a missing cache is not_found",
             LC.replay("0" * 16, td).get("error") == "not_found")

    saved = os.environ.get(LC.DEPTH_ENV)
    os.environ[LC.DEPTH_ENV] = "summary"
    try:
        deep = LC.mount_for_question(store, q, "2022-04-02")
    finally:
        if saved is None:
            os.environ.pop(LC.DEPTH_ENV, None)
        else:
            os.environ[LC.DEPTH_ENV] = saved
    gate("depth split is opt-in and attached", deep.depth is not None,
         type(deep.depth))
    gate("depth state is the requested tier",
         getattr(deep.depth, "level", "") == "summary",
         getattr(deep.depth, "level", ""))
    gate("depth changes the mount id", deep.mount_id() != m.mount_id(),
         (deep.mount_id(), m.mount_id()))
    gate("depth object carries its stats",
         deep.to_obj().get("depth", {}).get("stats", {}).get("level")
         == "summary", deep.to_obj().get("depth"))
    with tempfile.TemporaryDirectory() as td:
        LC.save_mount(deep, td)
        got = LC.replay(deep.mount_id(), td)
        gate("depth mount replays exactly",
             got.get("depth", {}).get("level") == "summary", got.get("depth"))
    gate("depth is off without the env", m.depth is None, m.depth)

    text = m.text()
    joined = "\n".join(t for _n, t in SESSIONS)
    gate("mount is shorter than the raw sessions", len(text) < len(joined),
         (len(text), len(joined)))
    gate("mount stays under its cap", len(text) <= LC.MAX_MOUNT_CHARS,
         len(text))

    gate("January 2nd resolves",
         LC.resolve_date("on January 2nd", "2022/02/20".replace("/", "-"))
         == "2022-01-02")
    gate("three weeks ago resolves",
         LC.resolve_date("bought it about three weeks ago",
                         "2022-04-01") == "2022-03-11")
    gate("last Sunday resolves before the session",
         LC.resolve_date("last Sunday", "2022-03-02") < "2022-03-02")

    # ---- direct-answer policy: only a two-record computed mount answers --
    saved = os.environ.get(LC.MIN_CONF_ENV)
    os.environ[LC.MIN_CONF_ENV] = "0.7"
    try:
        gate("choice mount may answer above the floor",
             LC.direct_answer(mixer) is not None, LC.direct_answer(mixer))
    finally:
        if saved is None:
            os.environ.pop(LC.MIN_CONF_ENV, None)
        else:
            os.environ[LC.MIN_CONF_ENV] = saved
    gate("the default floor refuses the fixture's weak choice",
         LC.direct_answer(mixer) is None, mixer.confidence)
    gate("span mount does not answer by default",
         LC.direct_answer(m) is None, m.call.op)
    gate("a mount without a value does not answer",
         LC.direct_answer(LC.execute(store, LC.parse_call(
             "How many days between the rocket launch and the submarine dive?",
             "2022-04-02"))) is None)
    saved = os.environ.get(LC.DIRECT_OPS_ENV)
    os.environ[LC.DIRECT_OPS_ENV] = "span_days"
    try:
        gate("the op allowlist is an env knob",
             LC.direct_answer(m) is not None and LC.direct_answer(mixer) is None,
             (LC.direct_answer(m), LC.direct_answer(mixer)))
    finally:
        if saved is None:
            os.environ.pop(LC.DIRECT_OPS_ENV, None)
        else:
            os.environ[LC.DIRECT_OPS_ENV] = saved
    saved = os.environ.get(LC.MIN_CONF_ENV)
    os.environ[LC.MIN_CONF_ENV] = "1.0"
    try:
        gate("the confidence floor is an env knob",
             LC.direct_answer(mixer) is None, mixer.confidence)
    finally:
        if saved is None:
            os.environ.pop(LC.MIN_CONF_ENV, None)
        else:
            os.environ[LC.MIN_CONF_ENV] = saved
    gate("a None mount does not answer", LC.direct_answer(None) is None)

    # ---- owner isolation: the store cache is per context, never global --
    def ctx_for(text):
        raw = text.encode("utf-8")
        return {"doc": raw, "spans": [(0, len(raw), "s000.md")],
                "rust_filemap": {"d0": "s000.md"},
                "rust_doc_dates": {"d0": "2022-02-20"}}

    a = LC.store_from_ctx(ctx_for(SESSIONS[0][1]))
    b = LC.store_from_ctx(ctx_for(SESSIONS[2][1]))
    gate("two contexts never share a store", a.revision != b.revision,
         (a.revision, b.revision))
    same = ctx_for(SESSIONS[0][1])
    gate("one context reuses its store",
         LC.store_from_ctx(same) is LC.store_from_ctx(same))

    # ---- exact replay: the saved bytes, and a corrupted file is refused --
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "%s.json" % mixer.mount_id())
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"call": "corrupted"}')
        LC.save_mount(mixer, td)
        got = LC.replay(mixer.mount_id(), td)
        gate("save_mount repairs a corrupted cache file",
             got.get("store") == mixer.store_revision, got.get("error"))
        with open(path, encoding="utf-8") as fh:
            gate("replay returns the exact canonical bytes",
                 json.load(fh) == json.loads(mixer.canonical()))

    print("%d gate(s) failed" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
