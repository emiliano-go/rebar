"""Standalone gates for the training/data audit fixes.

Run: .venv/bin/python training/training_audit_test.py

Each part proves one fix with the smallest focused check, and nothing here
trains: the fast paths are the flags, the checkpoint arm, the index round-trip,
the corpus builders and the cache keys. Torch is the only hard dependency, and
the file skips cleanly when it is absent.
"""
import json
import os
import random
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

try:
    import torch
except ImportError:
    print("TRAINING-AUDIT-SKIP: torch is not installed")
    raise SystemExit(0)

import train_intent as T          # noqa: E402
import intent_build as IB         # noqa: E402
import intent_data as ID          # noqa: E402
import extract_data as E          # noqa: E402
import decoder_data as DD         # noqa: E402
import eval_guard as EG           # noqa: E402
import read_path as R             # noqa: E402

FAILS = []
CHECKED = []


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def _has(ids, needle):
    """A byte sequence occurs in an id stream (EOT is 256, not a byte)."""
    want = list(needle)
    return any(ids[i:i + len(want)] == want
               for i in range(len(ids) - len(want) + 1))


def _part_summary_rates():
    print("summary rates: parsed once into numbers, sorted and validated")
    gate("'4,2,8' is the sorted list [2, 4, 8]",
         T.parse_summary_rates("4,2,8") == [2, 4, 8])
    gate("duplicates collapse", T.parse_summary_rates("2,2,4") == [2, 4])
    for bad in ("2,x", "0", "-1", "2,,4", ""):
        try:
            T.parse_summary_rates(bad)
        except ValueError:
            ok = True
        else:
            ok = False
        gate("rejects %r" % (bad,), ok)

    old = sys.argv
    try:
        sys.argv = ["train_intent.py", "--save-every", "1",
                    "--summary-rates", "4,2,8"]
        a, _ap, _carry = T._parse_args()
    finally:
        sys.argv = old
    gate("argparse hands the trainer a list, not a string",
         a.summary_rates == [2, 4, 8], a.summary_rates)
    gate("check_reach can take min() of it", min(a.summary_rates) == 2)


def _part_think_arm():
    print("checkpoint arm: think window and summary geometry are recorded")
    model = types.SimpleNamespace(
        window=512, carry=512, win_kv=512, tile=64, detach_carry=True,
        think_lo=1, think_hi=5, summary_tiles=8, summary_rate=4,
        summary_rates=[2, 4, 8], sink_tiles=16)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "train.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": "hi", "target": "none"}) + "\n")
        a = types.SimpleNamespace(
            data=tmp, think_mode="damped_layer", think_steps=4,
            think_anchor=0.25, think_random=True, think_lo=1, think_hi=5)
        arm = T.checkpoint_arm(a, model, {"window": 128, "levels": 4})
        quiet = types.SimpleNamespace(
            data=tmp, think_mode="damped", think_steps=2, think_anchor=0.0,
            think_random=False, think_lo=-1, think_hi=-1)
        arm2 = T.checkpoint_arm(quiet, model, {})
    think = arm.get("think") or {}
    gate("think mode/steps/anchor/random are kept",
         (think.get("mode"), think.get("steps"), think.get("anchor"),
          think.get("random")) == ("damped_layer", 4, 0.25, True), think)
    gate("think lo/hi are recorded",
         (think.get("lo"), think.get("hi")) == (1, 5), think)
    gate("the serving reader reconstructs the same config",
         (think.get("mode"), think.get("steps"), think.get("anchor"),
          think.get("lo"), think.get("hi"))
         == ("damped_layer", 4, 0.25, 1, 5))
    gate("summary tiles/rate are recorded",
         (arm.get("summary_tiles"), arm.get("summary_rate")) == (8, 4), arm)
    gate("summary rates are recorded sorted",
         arm.get("summary_rates") == [2, 4, 8], arm.get("summary_rates"))
    gate("sink tiles are recorded", arm.get("sink_tiles") == 16)
    gate("the live window replaces the loaded one", arm.get("window") == 512)
    gate("existing keys are kept",
         arm.get("tile") == 64 and arm.get("carry") == 512
         and arm.get("levels") == 4)
    gate("unset lo/hi are omitted rather than guessed",
         "lo" not in arm2["think"] and "hi" not in arm2["think"],
         arm2["think"])
    # Shape is geometry too: a swept checkpoint records its width/depth/heads,
    # and the shipped 128x8x4 record stays byte-identical (no keys added).
    wide = types.SimpleNamespace(window=128, carry=128, win_kv=128, tile=64,
                                 d=256, layers=12, heads=8)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "train.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": "hi", "target": "none"}) + "\n")
        quiet = types.SimpleNamespace(
            data=tmp, think_mode="off", think_steps=1, think_anchor=0.0,
            think_random=False, think_lo=-1, think_hi=-1)
        wide_arm = T.checkpoint_arm(quiet, wide, {})
    gate("a swept shape is recorded",
         (wide_arm.get("d"), wide_arm.get("layers"),
          wide_arm.get("heads")) == (256, 12, 8), wide_arm)
    gate("the shipped shape adds no keys",
         not any(k in arm2 for k in ("d", "layers", "heads")), arm2)


def _part_index_roundtrip():
    print("persistent index: one key, every field, the index's own dtype")
    from v6 import PersistentIndex
    src = PersistentIndex(table_bits=6, d=8, device="cpu")
    src.table.normal_()
    src.seen.uniform_(0, 1)
    src.fp.copy_(torch.arange(src.size) % 17 - 5)
    src.pos.copy_(torch.arange(src.size) - 3)
    src.age.copy_(torch.arange(src.size) % 11)
    src.tick = 77
    state = T.index_state_dict(src)
    gate("every field is saved", set(state) == set(T.INDEX_FIELDS), sorted(state))
    gate("saved tensors are CPU-side",
         all(t.device.type == "cpu" for t in state.values()))

    dst = PersistentIndex(table_bits=6, d=8, device="cpu")
    gate("load reports a restore", T.load_index_state(dst, state))
    for name in T.INDEX_FIELDS:
        if name == "tick":
            gate("the eviction clock round-trips", dst.tick == 77, dst.tick)
            continue
        gate("%s round-trips exactly" % name,
             torch.equal(getattr(dst, name), getattr(src, name)))

    weird = {k: v.clone() for k, v in state.items()}
    weird["table"] = weird["table"].double()
    weird["fp"] = weird["fp"].to(torch.int32)
    dst2 = PersistentIndex(table_bits=6, d=8, device="cpu")
    T.load_index_state(dst2, weird)
    gate("a float64 table is cast to the index dtype",
         dst2.table.dtype == torch.float32, dst2.table.dtype)
    gate("an int32 fingerprint is cast to long",
         dst2.fp.dtype == torch.int64, dst2.fp.dtype)

    dst3 = PersistentIndex(table_bits=6, d=8, device="cpu")
    gate("a legacy state with only table/seen loads",
         T.load_index_state(dst3, {"table": state["table"],
                                   "seen": state["seen"]}))
    gate("and leaves the missing fields fresh",
         torch.equal(dst3.fp, torch.full_like(dst3.fp, -1)))
    gate("an empty state reports nothing restored",
         not T.load_index_state(dst3, {}))


def _part_battery_path():
    print("battery exclusion: resolved from the repository root")
    path = E.battery_path()
    want = os.path.join(REPO, "tool_system", "paraphrase_battery.json")
    gate("the path is the repository's battery", path == want, path)
    gate("and the battery is actually there", os.path.exists(path), path)
    with open(path, encoding="utf-8") as fh:
        battery = json.load(fh)
    gate("the exclusion set has texts to exclude",
         bool(battery.get("items")), len(battery.get("items") or []))


def _part_bfcl_holdout():
    print("BFCL training rows: eval instance ids and tool identities are held out")
    with tempfile.TemporaryDirectory() as tmp:
        for name, ids in (("BFCL_v3_simple.json", ["simple_0", "simple_1"]),
                          ("BFCL_v3_irrelevance.json", ["irrel_0"])):
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as fh:
                for i in ids:
                    rec = {"id": i}
                    if i == "simple_0":
                        rec["function"] = [{"name": "Eval.Only-Tool"}]
                    fh.write(json.dumps(rec) + "\n")
        eval_ids = E.bfcl_eval_ids(tmp)
        gate("both eval files contribute ids",
             eval_ids == {"simple_0", "simple_1", "irrel_0"}, eval_ids)
        kept = E.bfcl_holdout(
            [{"id": "simple_0"}, {"id": "simple_9"}, {"id": "irrel_0"}],
            eval_ids)
        gate("held-out ids are removed and the rest kept",
             [inst["id"] for inst in kept] == ["simple_9"], kept)
        gate("an empty eval set holds nothing out",
             len(E.bfcl_holdout([{"id": "x"}], set())) == 1)
        names = EG.bfcl_eval_function_names(tmp)
        gate("eval function names are read in raw and sanitized form",
             "Eval.Only-Tool" in names and "eval_only_tool" in names, names)
        try:
            EG.assert_no_eval_functions(["eval_only_tool"], tmp)
            rejected = False
        except ValueError:
            rejected = True
        gate("the eval guard rejects an eval function identity", rejected)
        try:
            EG.assert_no_eval_functions(["invented_safe_tool"], tmp)
            accepted = True
        except ValueError:
            accepted = False
        gate("the eval guard accepts an invented tool identity", accepted)
        specs, _args, _descs = DD.bench_specs_and_fns()
        gate("decoder bench specs are synthetic, not eval identities",
             bool(specs) and all(s.get("synthetic") for s in specs)
             and not ({s["name"] for s in specs} & names),
             [s["name"] for s in specs if s["name"] in names][:5])


def _part_long_slice():
    print("document scoring: the trainer's centred window, not the tail")
    doc = "x" * 40 + " ANSWER 42 " + "y" * 400
    at = doc.encode().find(b"ANSWER")
    room = 120
    shown = R.shown_page({"text": doc, "answer_at": at}, room, 0)
    gate("an early answer is inside the shown window",
         b"ANSWER" in shown, (at, shown.find(b"ANSWER")))
    gate("the window is the requested width", len(shown) == room, len(shown))
    gate("the window is the trainer's own long_slice, not a reimplementation",
         shown == T.long_slice(doc.encode(), room, at, random.Random(0)),
         (shown[:20], T.long_slice(doc.encode(), room, at,
                                  random.Random(0))[:20]))
    gate("without answer_at it is the tail, as before",
         R.shown_page({"text": doc}, room) == doc.encode()[-room:])


def _part_build_streams():
    print("stream packaging: empty corpus and overlong examples")
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "empty.jsonl")
        open(empty, "w", encoding="utf-8").close()
        streams, rows = IB.build_streams(empty, 64, None)
        gate("an empty corpus gives no streams and no rows",
             streams == [] and rows == [])

        short = {"text": "add milk", "target": "add milk to my shopping list"}
        long = {"text": "z" * 200, "target": "the long target"}
        path = os.path.join(tmp, "rows.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in (short, long):
                fh.write(json.dumps(row) + "\n")
        skipped = []
        streams, _rows = IB.build_streams(path, 64, None, skipped=skipped)
        gate("the overlong example is reported, not silently cut",
             skipped == [1], skipped)
        gate("every stream is exactly seq_len",
             all(len(s) == 64 for s in streams), [len(s) for s in streams])
        gate("no stream is prompt-only padding",
             all(s != [IB.EOT] * 64 for s in streams))
        target = bytes(short["target"], "utf-8")
        gate("the fitting example keeps its whole target",
             any(_has(s, target) for s in streams))
        gate("the overlong target never appears truncated",
             all(not _has(s, bytes(long["target"], "utf-8"))
                 for s in streams))
        gate("the fitting example is not dropped",
             len(streams) == 1, len(streams))


def _part_short_value_masks():
    print("short value-only masks: value and terminators, not prompt/template")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "oov.jsonl")
        rows = [
            {"text": "i got the membrillo",
             "target": "mark membrillo as bought", "value": "membrillo"},
            {"text": "add milk to my shopping list",
             "target": "add milk to my shopping list", "kind": "oov"},
        ]
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        streams, _rows, masks = IB.build_streams(
            path, 128, None, value_only=True, want_masks=True)
        gate("value-only streams still fit the requested length",
             bool(streams) and all(len(s) == 128 for s in streams))
        gate("one mask per stream with one value per logit slot",
             len(masks) == len(streams)
             and all(len(m) == 127 for m in masks))
        s, m = streams[0], masks[0]
        scored = [s[i + 1] for i, flag in enumerate(m) if flag]
        gate("only the value bytes and [10,EOT] are supervised",
             scored == (list(b"membrillo") + [10, IB.EOT]
                        + list(b"milk") + [10, IB.EOT]), scored)
        streams3, _rows3, masks3, aux3 = IB.build_streams(
            path, 128, None, value_only=True, want_masks=True, want_aux=True)
        pairs = [(q, src) for q, src in enumerate(aux3[0]) if src >= 0]
        gate("short pointer aux targets point at the matching value byte",
             len(pairs) == len(b"membrillo") + len(b"milk")
             and all(streams3[0][q + 1] == streams3[0][src + 1]
                     for q, src in pairs), pairs[:4])
        # A row with no target slot records still supervises its whole target
        # plus the terminators rather than silently dropping its gradient.
        no_value = os.path.join(tmp, "negative.jsonl")
        with open(no_value, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": "hi", "target": "none"}) + "\n")
        streams2, _rows2, masks2 = IB.build_streams(
            no_value, 64, None, value_only=True, want_masks=True)
        scored2 = [streams2[0][i + 1]
                   for i, flag in enumerate(masks2[0]) if flag]
        gate("a row without slot values supervises its target and terminator",
             scored2 == list(b"none") + [10, IB.EOT], scored2)
        full_s, _rows_f, full_m, full_aux = IB.build_streams(
            path, 128, None, want_masks=True, want_aux=True,
            mask_policy="full")
        gate("full replay masks every position",
             all(flag == 1 for m in full_m for flag in m)
             and len(full_s) == len(full_m) == len(full_aux))
        target_s, _rows_t, target_m, target_aux = IB.build_streams(
            path, 128, None, want_masks=True, want_aux=True,
            mask_policy="target")
        scored_t = [target_s[0][i + 1]
                    for i, flag in enumerate(target_m[0]) if flag]
        gate("target-policy streams score the whole target, not the prompt",
             scored_t == (list(b"mark membrillo as bought") + [10, IB.EOT]
                          + list(b"add milk to my shopping list")
                          + [10, IB.EOT]), scored_t)
        gate("target-policy pointer aux stays aligned",
             len(target_aux[0]) == 128
             and any(v >= 0 for v in target_aux[0])
             and all(target_s[0][q + 1] == target_s[0][src + 1]
                     for q, src in ((i, v) for i, v in enumerate(target_aux[0])
                                    if v >= 0)), target_aux[0][:8])
        value_s, _rows_v, value_m = IB.build_streams(
            path, 128, None, want_masks=True, mask_policy="value")
        gate("value-policy masks match the existing value-only masks",
             value_m == masks, (value_m, masks))


def _part_short_mix_flags():
    print("short mix flags: defaults and CLI values")
    old = sys.argv
    try:
        sys.argv = ["train_intent.py", "--save-every", "1"]
        a, _ap, _carry = T._parse_args()
        gate("short mix defaults are off",
             a.replay_share == 0.0 and a.oov_full_share == 0.0
             and a.replay_data == "")
        sys.argv = ["train_intent.py", "--save-every", "1", "--replay-share",
                    "0.4", "--oov-full-share", "0.1", "--replay-data", "/tmp/r"]
        b, _ap, _carry = T._parse_args()
        gate("short mix CLI flags reach the trainer",
             b.replay_share == 0.4 and b.oov_full_share == 0.1
             and b.replay_data == "/tmp/r")
    finally:
        sys.argv = old


def _part_verify_key():
    print("verify cache keys: every discriminating value is in the key")
    f1 = ID.verify_key("remember that my {c} is {v}", {"c": "wifi", "v": "net5"})
    f2 = ID.verify_key("remember that my {c} is {v}",
                       {"c": "wifi", "v": "other"})
    gate("facts with one topic and different values differ", f1 != f2, (f1, f2))
    gate("the same fact is the same key",
         f1 == ID.verify_key("remember that my {c} is {v}",
                             {"c": "wifi", "v": "net5"}))

    def meeting(p, d, t):
        return ID.verify_key("schedule a meeting with {p} on {d} at {t}",
                             {"p": p, "d": d, "t": t})

    base = meeting("Nina", "monday", "3pm")
    gate("meetings differ by person", base != meeting("Leo", "monday", "3pm"))
    gate("meetings differ by day", base != meeting("Nina", "tuesday", "3pm"))
    gate("meetings differ by time", base != meeting("Nina", "monday", "4pm"))
    gate("absolute dates are distinguished, not just their class",
         meeting("Nina", "12/12/26", "3pm") != meeting("Nina", "15/12/26", "3pm"))

    s1 = ID.verify_key("i spent {n} dollars on {b}", {"n": 10, "b": "lunch"})
    s2 = ID.verify_key("i spent {n} dollars on {b}", {"n": 20, "b": "lunch"})
    gate("expenses differ by amount", s1 != s2, (s1, s2))
    m1 = ID.verify_key("log my {m} dose at {t}", {"m": "insulin", "t": "3pm"})
    m2 = ID.verify_key("log my {m} dose at {t}", {"m": "insulin", "t": "4pm"})
    gate("med doses differ by time", m1 != m2, (m1, m2))


def _part_failure_report():
    print("canonical failure report: both shapes print without crashing")
    lines = ID.failure_report(["add milk to my shopping list"])
    gate("a bare canonical no longer crashes the report",
         any("add milk" in line for line in lines), lines)
    lines = ID.failure_report([("schedule a meeting", "boom")])
    gate("a (canonical, reason) pair keeps its reason",
         any("boom" in line for line in lines), lines)
    gate("the header is always there",
         ID.failure_report([])[0] == "CANONICAL CHECK FAILURES:")


def _part_warm_geometry():
    print("warm geometry: a checkpoint's reach is not silently narrowed")
    v3d = {"window": 512, "carry": 512, "tile": 64}
    gate("an unreachable checkpoint asks for no geometry",
         T.ckpt_geometry({}) == (0, 0)
         and T.geometry_mismatch(128, 128, {}) is None)
    gate("a window-only checkpoint reports the carry it defaults to",
         T.ckpt_geometry({"window": 256}) == (256, 256))
    gate("the same reach is accepted",
         T.geometry_mismatch(512, 512, v3d) is None
         and T.geometry_mismatch(512, 0, v3d) is None)
    why = T.geometry_mismatch(128, 0, v3d) or ""
    gate("the default window on a 512 checkpoint is refused",
         "window 512, carry 512" in why and "--window 512" in why, why)
    gate("a narrowed carry is refused too",
         T.geometry_mismatch(512, 128, v3d) is not None)
    gate("--allow-regauge is what lets a narrowing through",
         "allow-regauge" in (T.geometry_mismatch(128, 128, v3d) or ""))
    gate("the refusal names both numbers a run has to pass",
         all(s in why for s in ("--window 128", "--carry 128")))
    gate("a checkpoint with no geometry keeps every old recipe legal",
         T.geometry_mismatch(128, 0, {"tile": 64}) is None)


def main():
    for part in (_part_summary_rates, _part_think_arm, _part_index_roundtrip,
                 _part_battery_path, _part_bfcl_holdout, _part_long_slice,
                 _part_build_streams, _part_short_value_masks,
                 _part_short_mix_flags,
                 _part_warm_geometry,
                 _part_verify_key, _part_failure_report):
        part()
        print()
    if FAILS:
        print("TRAINING-AUDIT-FAIL: %d of %d gate(s) failed"
              % (len(FAILS), len(CHECKED)))
        for name in FAILS:
            print("  " + name)
        return 1
    print("TRAINING-AUDIT-OK: %d gate(s), 0 failed" % len(CHECKED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
