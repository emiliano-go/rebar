#!/usr/bin/env python3
"""Hermetic gates for the compositional evaluator.

No model, no device, no /data paths: literal rows in the generator's schema are
enough to check prompt construction, tail visibility, shared normalisation,
grouped scoring, Wilson bounds, calibration bands, JSONL reading and the row
digest.  Run it with the system python3; importing the scorer must not pull in
torch.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_composition as E

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s"
              % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def _one_hot(token, width=260):
    vec = [0.0] * width
    vec[token] = 1.0
    return vec


class _FakeStepper:
    """A stepper double whose logits are handed out in call order."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.chunks = []
        self.bytes = []

    def chunk(self, tokens):
        self.chunks.append(list(tokens))
        return self.steps.pop(0)

    def byte(self, token):
        self.bytes.append(token)
        return self.steps.pop(0)


class _Patched:
    """Temporarily replace module-level lazy loaders used by backend choice."""

    def __init__(self, **attrs):
        self.attrs = attrs
        self.old = {}

    def __enter__(self):
        for name, value in self.attrs.items():
            self.old[name] = getattr(E, name)
            setattr(E, name, value)
        return self

    def __exit__(self, *_exc):
        for name, value in self.old.items():
            setattr(E, name, value)
        return False


def make_row(rid, family, level, target, text="ctx", question="q?",
             split="val", answer_at=None, meta=None, steps=None):
    return {
        "id": rid,
        "split": split,
        "family": family,
        "level": level,
        "text": text,
        "question": question,
        "target": target,
        "steps": [] if steps is None else steps,
        "answer_at": answer_at,
        "meta": {} if meta is None else meta,
    }


def part_prompt():
    print("prompt")
    row = make_row("p1", "proof", 1, "answer", text="abcdef", question="why?")
    gate("default budget keeps the whole text then the question",
         E.prompt_of(row) == "abcdef\nwhy?")
    gate("zero budget is the same whole-text prompt",
         E.prompt_of(row, 0) == "abcdef\nwhy?")
    gate("a positive budget keeps the last bytes of text",
         E.prompt_of(row, 3) == "def\nwhy?")
    gate("a budget longer than the document keeps all of it",
         E.prompt_of(row, 100) == "abcdef\nwhy?")
    gate("a negative budget offers no prompt at all",
         E.prompt_of(row, -1) == "")
    question = "a question much longer than the two-char budget\nsecond line"
    row2 = make_row("p2", "proof", 1, "x", text="0123456789",
                    question=question)
    got = E.prompt_of(row2, 2)
    gate("a short tail budget never truncates the question",
         got == "89\n" + question and got.endswith("\n" + question), got)


def part_exact():
    print("exact match")
    from text_norm import normalise

    gate("case, spacing and trailing period fold through the shared normalise",
         E.exact_of("  Add   Milk. ", "add milk"))
    gate("a non-empty target with a different reply is not exact",
         not E.exact_of("add milk", "add milk now"))
    gate("an empty target never matches, even against an empty reply",
         not E.exact_of("", "") and not E.exact_of(None, None))
    gate("whitespace-only and punctuation-only targets are empty targets",
         not E.exact_of("   ", "   ") and not E.exact_of(".", ""))
    gate("an empty reply cannot match a non-empty target",
         not E.exact_of("done", ""))
    gate("the comparison is text_norm's, not a private copy",
         E.exact_of("Done.", "done")
         and normalise("Done.") == normalise("done"))


def part_evaluate():
    print("evaluate")
    rows = [
        make_row("r1", "proof", 1, "alpha", text="text one", question="q1",
                 meta={"tag": "a"}),
        make_row("r2", "proof", 1, "beta", text="text two", question="q2"),
        make_row("r3", "plan", 2, "gamma", text="text three", question="q3",
                 split="test"),
        make_row("r4", "longspan", 2, "delta", text="x" * 20, question="q4",
                 answer_at=15),
        make_row("r5", "niah", 1, "epsilon", text="x" * 20, question="q5",
                 answer_at=2),
    ]
    hits = {"r1", "r3", "r4"}
    seen = []

    def fake(row, prompt):
        seen.append((row["id"], prompt))
        return row["target"] if row["id"] in hits else "wrong"

    results = E.evaluate(rows, fake, budget=5)
    needed = ("id", "family", "level", "split", "want", "got", "exact",
              "truncated", "visible")
    gate("every result carries the required fields",
         len(results) == len(rows)
         and all(all(key in result for key in needed) for result in results))
    gate("the fake predictor's exact hits are counted",
         [r["id"] for r in results if r["exact"]] == ["r1", "r3", "r4"])
    gate("want/got retain the row target and the reply",
         results[0]["want"] == "alpha" and results[0]["got"] == "alpha"
         and results[1]["got"] == "wrong")
    gate("the predictor is called once per row with prompt_of's prompt",
         len(seen) == len(rows)
         and all(rid == row["id"] and prompt == E.prompt_of(row, 5)
                 for (rid, prompt), row in zip(seen, rows)))
    gate("a row with answer_at=None has visible None",
         results[0]["visible"] is None and results[1]["visible"] is None)
    gate("a long row is truncated at a positive budget",
         results[3]["truncated"] is True and results[4]["truncated"] is True)
    gate("answer at the tail boundary is visible and below it is not",
         results[3]["visible"] is True and results[4]["visible"] is False)
    gate("audit metadata is kept alongside the row",
         results[2]["split"] == "test" and results[0]["meta"] == {"tag": "a"}
         and results[0]["answer_at"] is None and results[3]["answer_at"] == 15)
    gate("the scorer's own import did not load torch into the test process",
         not hasattr(E, "torch") and "torch" not in sys.modules)
    windowed = E.evaluate(rows, fake, budget=0, window=5)
    gate("a model window limits which rows count as visible",
         windowed[3]["visible"] is True and windowed[4]["visible"] is False,
         [(r["id"], r["visible"]) for r in windowed])
    gate("evaluate records the window and budget it scored at",
         all(r["window"] == 5 and r["budget"] == 0 for r in windowed),
         [(r["window"], r["budget"]) for r in windowed])


def part_visible():
    print("visible and truncated")
    text = "0123456789" * 10
    base = {"text": text, "question": "q", "target": "x"}

    def at(pos):
        row = dict(base)
        row["answer_at"] = pos
        return row

    gate("the exact start of the tail window is visible",
         E.visible(at(80), 20) is True)
    gate("one byte before the tail window is outside it",
         E.visible(at(79), 20) is False)
    gate("zero budget shows the whole text, so an answer is visible",
         E.visible(at(0), 0) is True and E.visible(at(99), 0) is True)
    gate("a negative budget shows nothing, so an answer is not visible",
         E.visible(at(50), -1) is False)
    full = E.evaluate([make_row("v0", "niah", 1, "x", text=text,
                                 answer_at=50)],
                      lambda _row, _prompt: "x", budget=len(text))[0]
    gate("a budget equal to the document length is not truncated",
         E.prompt_of(at(50), len(text)) == text + "\nq"
         and full["truncated"] is False and full["visible"] is True)
    gate("no answer_at is None under every budget",
         all(E.visible({"text": text}, b) is None for b in (-1, 0, 5, 500)))
    gate("an out-of-document answer_at is not inside any window",
         E.visible(at(100), 0) is False
         and E.visible(at(-1), 0) is False)
    short = {"text": "abc", "question": "q", "target": "x"}
    gate("a text shorter than the budget is neither truncated nor windowed",
         E.visible({"text": "abc", "answer_at": 1}, 50) is True)
    long_row = make_row("v1", "niah", 1, "needle", text=text,
                        answer_at=2)
    got = E.evaluate([long_row], lambda _row, _prompt: "needle", budget=5)[0]
    gate("evaluate marks a truncated out-of-view row false and truncated",
         got["exact"] is True and got["visible"] is False
         and got["truncated"] is True)
    near = make_row("v2", "niah", 1, "needle", text=text, answer_at=99)
    got2 = E.evaluate([near], lambda _row, _prompt: "needle", budget=5)[0]
    gate("evaluate marks an answer at the end of the window visible",
         got2["visible"] is True and got2["truncated"] is True)
    seen = []
    empty = E.evaluate(
        [near], lambda _row, prompt: seen.append(prompt) or "needle",
        budget=-1)[0]
    gate("a negative budget sends an empty prompt and is not truncated",
         seen == [""] and empty["truncated"] is False
         and empty["visible"] is False, (seen, empty))
    gate("a short row at full context is not truncated",
         E.evaluate([short], lambda _row, _prompt: "x", budget=0)[0][
             "truncated"] is False)
    gate("the model window can hide an answer the full prompt offered",
         E.visible({"text": text, "answer_at": 80}, 0, window=20) is True
         and E.visible({"text": text, "answer_at": 79}, 0, window=20) is False)
    gate("the offered tail and the model window intersect",
         E.visible({"text": text, "answer_at": 80}, 50, window=20) is True
         and E.visible({"text": text, "answer_at": 79}, 50, window=20) is False
         and E.visible({"text": text, "answer_at": 90}, 10, window=20) is True
         and E.visible({"text": text, "answer_at": 89}, 10, window=20) is False)


def part_rust_decode():
    print("rust decode")
    prompt = "ctx\nq?"
    expected_ids = [256] + list(prompt.encode("utf-8")) + list(b"\ntool> ")
    gate("prompt ids are EOT + utf-8(prompt) + TOOL_PREFIX",
         E.prompt_ids(prompt) == expected_ids
         and E.EOT == 256 and E.TOOL_PREFIX == b"\ntool> ",
         E.prompt_ids(prompt))
    gate("the prefix is built from the shared intent_build constants",
         E.prompt_ids("x") == [E.EOT] + list(b"x") + list(E.TOOL_PREFIX))

    want = "PT722"
    steps = [_one_hot(byte) for byte in want.encode("utf-8")]
    steps.append(_one_hot(E.EOT))
    fake = _FakeStepper(steps)
    got = E.decode_rust(fake, prompt, 64)
    gate("prefill is one chunk, then one byte call per generated byte",
         len(fake.chunks) == 1 and fake.chunks[0] == expected_ids
         and fake.bytes == list(want.encode("utf-8")),
         (fake.chunks, fake.bytes))
    gate("the decoded bytes match the exact target and stop on EOT",
         got == want, got)

    fake = _FakeStepper([_one_hot(65), _one_hot(10)])
    got = E.decode_rust(fake, "p", 8)
    gate("a newline stops generation and is not emitted",
         got == "A" and fake.bytes == [65], (got, fake.bytes))

    fake = _FakeStepper([_one_hot(65), _one_hot(299, 300)])
    got = E.decode_rust(fake, "p", 8)
    gate("a token at or above 256 stops generation and is not emitted",
         got == "A" and fake.bytes == [65], (got, fake.bytes))

    fake = _FakeStepper([_one_hot(65)] * 4)
    got = E.decode_rust(fake, "p", 3)
    gate("max_new caps the generated bytes",
         got == "AAA" and fake.bytes == [65, 65, 65], (got, fake.bytes))

    fake = _FakeStepper([_one_hot(195), _one_hot(40), _one_hot(E.EOT)])
    got = E.decode_rust(fake, "p", 8)
    gate("invalid UTF-8 bytes decode with the replacement character",
         got == "\ufffd(", got)

    fake = _FakeStepper([_one_hot(195), _one_hot(169), _one_hot(E.EOT)])
    got = E.decode_rust(fake, "p", 8)
    gate("valid multibyte UTF-8 decodes to its character", got == "\u00e9", got)


def part_backend():
    print("backend selection")
    with tempfile.TemporaryDirectory(prefix="eval-composition-") as tmp:
        ckpt = os.path.join(tmp, "absent.pt")
        backend, reason, stepper, dump = E.resolve_backend(
            "auto", ckpt, "off", 128, 128)
        gate("auto falls back to torch when no fresh dump exists",
             backend == "torch" and stepper is None
             and dump["fresh"] is False and "dump" in reason,
             (backend, reason, dump))
        try:
            E.resolve_backend("rust", ckpt, "off", 128, 128)
        except E.BackendUnavailable as why:
            failed = "rust" in str(why) and "fresh" in str(why)
        else:
            failed = False
        gate("a requested rust backend fails clearly without a dump", failed)

    geom = {"window": 128, "tile": 64, "band": 64,
            "win_kv": 128, "carry": 128}
    dump_info = {"bin": "/tmp/x.pt.rs.bin",
                 "sidecar": "/tmp/x.pt.rs.json",
                 "fresh": True, "geometry": geom}
    fake = object()

    def fresh_status(_ckpt):
        return dict(dump_info, geometry=dict(geom))

    def loader(_ckpt):
        return fake

    with _Patched(dump_status=fresh_status, load_stepper=loader):
        backend, reason, stepper, dump = E.resolve_backend(
            "auto", "/tmp/x.pt", "off", 128, 128)
        gate("a fresh dump with think off selects rust",
             backend == "rust" and stepper is fake
             and "fresh" in reason and dump["fresh"] is True,
             (backend, reason))
        backend, reason, stepper, _ = E.resolve_backend(
            "rust", "/tmp/x.pt", "off", 128, 128)
        gate("an explicit rust request selects rust when available",
             backend == "rust" and stepper is fake, (backend, reason))
        backend, reason, stepper, _ = E.resolve_backend(
            "torch", "/tmp/x.pt", "off", 128, 128)
        gate("torch forces the old path even with a fresh dump",
             backend == "torch" and stepper is None
             and "torch" in reason, (backend, reason))
        for mode in ("naive", "damped", "damped_layer"):
            backend, reason, stepper, _ = E.resolve_backend(
                "auto", "/tmp/x.pt", mode, 128, 128)
            gate("think mode %s forces auto to torch" % mode,
                 backend == "torch" and stepper is None
                 and "think" in reason, (backend, reason))
        try:
            E.resolve_backend("rust", "/tmp/x.pt", "naive", 128, 128)
        except E.BackendUnavailable as why:
            failed = "think" in str(why)
        else:
            failed = False
        gate("a requested rust backend fails clearly under think mode", failed)
        backend, reason, stepper, _ = E.resolve_backend(
            "auto", "/tmp/x.pt", "off", 64, 128)
        gate("a window override falls back to torch",
             backend == "torch" and stepper is None
             and "window" in reason, (backend, reason))
        try:
            E.resolve_backend("rust", "/tmp/x.pt", "off", 64, 128)
        except E.BackendUnavailable as why:
            failed = "window" in str(why)
        else:
            failed = False
        gate("a requested rust backend fails clearly on a window override",
             failed)
        backend, reason, stepper, _ = E.resolve_backend(
            "auto", "/tmp/x.pt", "off", 128, 64)
        gate("a carry override falls back to torch",
             backend == "torch" and stepper is None
             and "carry" in reason, (backend, reason))

    with _Patched(dump_status=fresh_status,
                  load_stepper=lambda _ckpt: None):
        backend, reason, stepper, _ = E.resolve_backend(
            "auto", "/tmp/x.pt", "off", 128, 128)
        gate("auto falls back when the fresh dump's stepper cannot load",
             backend == "torch" and stepper is None
             and "stepper" in reason, (backend, reason))
        try:
            E.resolve_backend("rust", "/tmp/x.pt", "off", 128, 128)
        except E.BackendUnavailable as why:
            failed = "stepper" in str(why)
        else:
            failed = False
        gate("a requested rust backend fails clearly when its stepper fails",
             failed)

    gate("unsupported checkpoint features are refused before any backend runs",
         E.feature_refusal("c.pt", {"copy_ngram": 1}, {}) is not None
         and E.feature_refusal("c.pt", {}, {"summary_conv.w": 1}) is not None
         and E.feature_refusal("c.pt", {"window": 512}, {"w": 1}) is None)
    backend, reason = E.decide_backend(
        "auto", "/tmp/x.pt", "off", True, geom, 128, 128,
        feature_refusal="unsupported feature")
    gate("a feature refusal keeps auto on torch",
         backend == "torch" and "unsupported feature" in reason,
         (backend, reason))
    gate("backend selection stays torch-free",
         "torch" not in sys.modules and not hasattr(E, "torch"))


def part_summary():
    print("summary")
    spec = [("proof", 10, 1), ("plan", 5, 1),
            ("longspan", 5, 3), ("niah", 5, 4)]
    rows = []
    hit_ids = set()
    for family, n, hits in spec:
        for i in range(n):
            rid = "%s-%d" % (family, i)
            rows.append(make_row(rid, family, 1, "target-" + rid))
            if i < hits:
                hit_ids.add(rid)

    def fake(row, _prompt):
        return row["target"] if row["id"] in hit_ids else "wrong"

    results = E.evaluate(rows, fake, budget=0)
    summary = E.summarize(results, low=20.0, high=60.0)
    gate("overall counts and rate are right",
         summary["n"] == 25 and summary["exact"] == 9
         and summary["exact_pct"] == 36.0)
    gate("overall CI is the shared Wilson pair",
         summary["exact_ci_pct"] == E.wilson(9, 25))
    gate("the overall band is inside at 36%",
         summary["band"] == "inside")
    fam = summary["by_family"]
    gate("per-family counts and rates are right",
         fam["proof"]["n"] == 10 and fam["proof"]["exact"] == 1
         and fam["proof"]["exact_pct"] == 10.0
         and fam["plan"]["n"] == 5 and fam["plan"]["exact"] == 1
         and fam["longspan"]["n"] == 5 and fam["longspan"]["exact"] == 3
         and fam["niah"]["n"] == 5 and fam["niah"]["exact"] == 4)
    gate("calibration bands cover below, both boundaries and above",
         fam["proof"]["band"] == "under"
         and fam["plan"]["band"] == "inside"
         and fam["longspan"]["band"] == "inside"
         and fam["niah"]["band"] == "over", fam)
    gate("per-level breakdown agrees with the overall",
         summary["by_level"]["1"]["n"] == 25
         and summary["by_level"]["1"]["exact"] == 9
         and summary["by_level"]["1"]["exact_pct"] == 36.0)
    nested = summary["by_family_level"]
    gate("per family x level groups are present and counted",
         len(nested) == 4 and nested["niah"]["1"]["exact"] == 4
         and nested["proof"]["1"]["exact_pct"] == 10.0
         and all("n" in g and "exact" in g and "exact_pct" in g
                 and "exact_ci_pct" in g and "band" in g
                 for g in summary["groups"]))
    gate("every row lands in exactly one family x level group",
         sum(g["n"] for g in summary["groups"]) == summary["n"]
         and sum(g["exact"] for g in summary["groups"])
         == summary["exact"])
    gate("the summary is JSON-serialisable and round-trips",
         json.loads(json.dumps(summary)) == summary)
    empty = E.summarize([])
    gate("an empty summary is none-of-nothing rather than zero percent",
         empty["n"] == 0 and empty["exact"] == 0
         and empty["exact_pct"] is None and empty["exact_ci_pct"] is None
         and empty["band"] is None and empty["groups"] == [])
    gate("calibration bands are None for an empty group",
         E.calibration_band(0, None) is None
         and E.calibration_band(0, 50.0) is None)
    gate("calibration boundary comparisons are inclusive",
         E.calibration_band(5, 19.9) == "under"
         and E.calibration_band(5, 20.0) == "inside"
         and E.calibration_band(5, 60.0) == "inside"
         and E.calibration_band(5, 60.1) == "over")


def part_wilson():
    print("wilson")
    gate("no rows has no interval",
         E.wilson(0, 0) is None and E.wilson(0, -1) is None)
    cases = [(0, 10), (10, 10), (50, 100), (9, 25)]
    gate("intervals stay in percentage bounds and ordered",
         all(E.wilson(k, n)[0] <= E.wilson(k, n)[1]
             and 0.0 <= E.wilson(k, n)[0]
             and E.wilson(k, n)[1] <= 100.0 for k, n in cases))
    gate("zero successes still have a positive upper bound",
         E.wilson(0, 10)[0] == 0.0 and E.wilson(0, 10)[1] > 0.0)
    gate("all successes still have a lower bound below 100",
         E.wilson(10, 10)[1] == 100.0 and E.wilson(10, 10)[0] < 100.0)
    gate("a known 50/100 interval is [40.4, 59.6]",
         E.wilson(50, 100) == [40.4, 59.6], E.wilson(50, 100))
    gate("a known 0/10 interval is [0.0, 27.8]",
         E.wilson(0, 10) == [0.0, 27.8], E.wilson(0, 10))
    gate("a known 10/10 interval is [72.2, 100.0]",
         E.wilson(10, 10) == [72.2, 100.0], E.wilson(10, 10))
    wide = E.wilson(50, 100, 1.96)
    narrow = E.wilson(50, 100, 1.0)
    gate("a smaller z gives a narrower interval",
         (narrow[1] - narrow[0]) < (wide[1] - wide[0])
         and narrow[0] >= wide[0] and narrow[1] <= wide[1])
    from gate_stats import band_pct
    gate("the default interval agrees with gate_stats.band_pct",
         E.wilson(9, 25) == band_pct(9, 25))


def part_read_rows():
    print("read_rows")
    rows = [
        make_row("a", "proof", 1, "one"),
        make_row("b", "plan", 2, "two"),
    ]
    with tempfile.TemporaryDirectory(prefix="eval-composition-") as tmp:
        path = os.path.join(tmp, "rows.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n" + json.dumps(rows[0]) + "\n\n")
            handle.write("   \n" + json.dumps(rows[1]) + "\n")
        gate("blank and whitespace lines are skipped",
             E.read_rows(path) == rows)
        gate("limit 1 returns only the first row",
             E.read_rows(path, 1) == rows[:1])
        gate("a limit beyond the file returns every row",
             E.read_rows(path, 0) == rows and E.read_rows(path, 5) == rows)
        try:
            E.read_rows(path, -1)
        except ValueError:
            rejected = True
        else:
            rejected = False
        gate("a negative limit is rejected rather than meaning all rows",
             rejected)
        blank = os.path.join(tmp, "blank.jsonl")
        with open(blank, "w", encoding="utf-8") as handle:
            handle.write("\n \n\n")
        gate("a blank-only file has no rows", E.read_rows(blank) == [])


def part_rows_sha():
    print("rows_sha")
    a = {"a": 1, "b": 2}
    b = {"b": 2, "a": 1}
    other = {"a": 1, "b": 3}
    digest = E.rows_sha([a])
    gate("the digest is a stable sha256 hex string",
         isinstance(digest, str) and len(digest) == 64
         and all(ch in "0123456789abcdef" for ch in digest))
    gate("the same rows give the same digest",
         E.rows_sha([a]) == digest)
    gate("dict key order does not move the digest",
         E.rows_sha([b]) == digest)
    gate("different rows give a different digest",
         E.rows_sha([other]) != digest)
    gate("the digest covers the whole row list",
         E.rows_sha([a, other]) != E.rows_sha([a]))


def part_generated_rows():
    print("generated rows")
    import composition_data as C

    rows = []
    for family in C.FAMILIES:
        for level in C.LEVELS:
            rows.extend(C.make_rows(family, "val", level, 1, 7))
    results = E.evaluate(rows, lambda row, _prompt: row["target"], budget=0)
    summary = E.summarize(results)
    gate("the scorer consumes every generated family and level",
         len(rows) == len(C.FAMILIES) * len(C.LEVELS)
         and all(result["exact"] for result in results)
         and summary["n"] == len(rows))
    gate("generated rows land in all four families",
         set(summary["by_family"]) == set(C.FAMILIES))


def main():
    part_prompt()
    part_exact()
    part_evaluate()
    part_visible()
    part_rust_decode()
    part_backend()
    part_summary()
    part_wilson()
    part_read_rows()
    part_rows_sha()
    part_generated_rows()
    print("EVAL-COMPOSITION-OK" if not FAILS
          else "EVAL-COMPOSITION-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
