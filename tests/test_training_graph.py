"""Tests for the graph planner harness: grammar, copy binding, data format, synth, manifest,
train and evaluate. Torch runs on CPU only. Fake organs and fake logits only."""

import json

import pytest
import torch

from model.looped.grammar import (BOS, EOS, GrammarError, compile_calls, compile_value,
                                  constrained_greedy)
from model.looped.pointer_bind import (BindError, Span, bind_arguments, bind_grammar,
                                       bind_hybrid, bind_pointer, word_spans)
from organ.graph.contracts import ObservationRef, PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.heads import GraphView
from training.graph import data_format, evaluate, manifest, synth, train

TOOLS = [
    {"name": "get_invoice", "parameters": {"type": "object", "properties": {
        "invoice_id": {"type": "string"}}, "required": ["invoice_id"]}},
    {"name": "get_person", "parameters": {"type": "object", "properties": {
        "person_id": {"type": "string"}}, "required": ["person_id"]}},
    {"name": "add", "parameters": {"type": "object", "properties": {
        "a": {"type": "integer"}, "b": {"type": "integer"},
        "unit": {"enum": ["kg", "g"]}}, "required": ["a", "b"]}},
    {"name": "list_items", "parameters": {"type": "object", "properties": {
        "limit": {"type": "integer"}, "state": {"enum": ["open", "closed"]}},
        "required": ["state"]}},
]


def _valid_calls():
    return [
        b'{"calls":[],"outcome":"abstain"}',
        b'{"calls":[{"operation":"get_invoice","arguments":{"invoice_id":"INV-7"}}],'
        b'"outcome":"continue"}',
        b'{"calls":[{"operation":"add","arguments":{"a":-12,"b":0,"unit":"kg"}},'
        b'{"operation":"list_items","arguments":{"limit":2,"state":"open"}}],'
        b'"outcome":"continue"}',
        b'{"calls":[{"operation":"get_person","arguments":{},"refs":{"person_id":'
        b'{"node":"c0","path":["record","owner"]}}}],"outcome":"continue"}',
        b'{"calls":[],"outcome":"clarify","clarification":"Which id?"}',
    ]


def test_grammar_accepts_valid_and_rejects_invalid_outputs():
    g = compile_calls(TOOLS)
    for data in _valid_calls():
        assert g.accepts(data), data
    bad = [
        b'{"calls":[{"operation":"nope","arguments":{}}],"outcome":"continue"}',
        b'{"calls":[{"operation":"get_invoice","arguments":{}}],"outcome":"continue"}',
        b'{"calls":[{"operation":"add","arguments":{"b":1,"a":2}}],"outcome":"continue"}',
        b'{"calls":[{"operation":"add","arguments":{"a":1.5,"b":1}}],"outcome":"continue"}',
        b'{"calls":[],"outcome":"maybe"}',
        b'{"calls":[{"operation":"add","arguments":{"a":1,"b":2,"unit":"lb"}}],'
        b'"outcome":"continue"}',
        b'{"calls":[],"outcome":"abstain"} ',
        b'{"calls":[{"operation":"add","arguments":{"a":01,"b":2}}],"outcome":"continue"}',
        b'{"calls":[{"operation":"get_person","arguments":{}}],"outcome":"continue"}',
    ]
    for data in bad:
        assert not g.accepts(data), data


def test_grammar_utf8_and_escapes():
    g = compile_value({"type": "string"})
    assert g.accepts('"Ñandú \\u00e9 \\"q\\""'.encode("utf-8"))
    assert not g.accepts(b'"\xc3"')  # truncated UTF-8 sequence
    assert not g.accepts(b'"\xff"')


def test_mask_allows_eos_only_when_accepting():
    g = compile_calls(TOOLS)
    m = g.matcher()
    assert not bool(m.mask()[EOS])
    for byte in _valid_calls()[0]:
        m.advance(byte)
    assert bool(m.mask()[EOS])
    with pytest.raises(GrammarError) as exc:
        m.advance(ord("x"))
    assert exc.value.reason == "byte_not_allowed"


def test_constrained_greedy_output_is_always_valid_even_for_random_logits():
    g = compile_calls(TOOLS)
    gen = torch.Generator().manual_seed(0)
    outcomes = []
    for _ in range(6):
        def random_logits(ids):
            return torch.randn(259, generator=gen) * 3
        try:
            data = constrained_greedy(random_logits, g, max_bytes=800).data
        except GrammarError as exc:
            # Random logits may never pick EOS. That must surface as a typed error.
            assert exc.reason == "too_long"
            outcomes.append("too_long")
            continue
        assert g.accepts(data)
        data_format.decode_target(data, TOOLS, "t", 0)
        outcomes.append("valid")
    assert "valid" in outcomes


def test_pointer_bind_copies_best_span_and_reports_ties():
    request = b"Show invoice INV-7 and invoice INV-9 please"
    base = 3
    row = torch.zeros(base + len(request))
    start = request.index(b"INV-9")
    row[base + start: base + start + 5] = 5.0
    schema = {"type": "string"}
    res = bind_pointer(row, request, base, schema)
    assert res.status == "copied" and res.value == "INV-9"
    tie = torch.zeros(base + len(request))
    res = bind_pointer(tie, b"alpha beta", base, {"enum": ["alpha", "beta"]})
    assert res.status == "ambiguous"


def test_pointer_bind_rejects_values_outside_enum():
    row = torch.zeros(10)
    res = bind_pointer(row, b"purple", 0, {"enum": ["open", "closed"]})
    assert res.status == "no_candidate"


def test_hybrid_copies_above_threshold_and_generates_below():
    request = b"Show invoice INV-7"
    row = torch.zeros(len(request))
    row[request.index(b"INV-7"): request.index(b"INV-7") + 5] = 4.0
    schema = {"type": "string"}
    value = '"gen"'.encode()

    def fake_logits(ids):
        # Prefer the bytes of "gen" then EOS: a deterministic stand-in for the trunk.
        target = list(value) + [EOS]
        step = len(ids) - 1
        out = torch.full((259,), -10.0)
        out[target[min(step, len(target) - 1)]] = 10.0
        return out

    copied = bind_hybrid(row, request, 0, schema, fake_logits, [BOS], threshold=1.0)
    assert copied.status == "copied" and copied.value == "INV-7"
    generated = bind_hybrid(row, request, 0, schema, fake_logits, [BOS], threshold=100.0)
    assert generated.status == "generated" and generated.value == "gen"


def test_bind_arguments_modes_and_typed_errors():
    params = {"type": "object", "properties": {
        "id": {"type": "string"}, "n": {"type": "integer"}}}
    row = torch.zeros(20)
    args, results = bind_arguments(params, b"ref X9 here", 0, {"id": row}, "pointer")
    assert set(results) == {"id"}
    with pytest.raises(BindError) as exc:
        bind_arguments(params, b"x", 0, {"id": row}, "hybrid")
    assert exc.value.reason == "missing_model"
    with pytest.raises(BindError) as exc:
        bind_arguments(params, b"x", 0, {"id": row}, "bogus")
    assert exc.value.reason == "unknown_mode"


def test_word_spans_are_word_aligned():
    spans = word_spans(b"get INV-7, now")
    texts = {b"get INV-7, now"[s.start:s.end] for s in spans}
    assert b"INV-7" in texts and b"get INV-7" in texts
    assert all(isinstance(s, Span) for s in spans)


def _plan(add_nodes, outcome="continue", clarification=None):
    return PlanDelta(turn_id="t", planner_step=0, add_nodes=tuple(add_nodes),
                     terminal=outcome != "continue", outcome=outcome,
                     clarification=clarification)


def test_target_round_trip_with_refs_and_after():
    a = TaskNode(id="s0_c0", operation="get_invoice", arguments={"invoice_id": "INV-7"})
    b = TaskNode(id="s0_c1", operation="get_person", arguments={},
                 inputs={"person_id": ObservationRef("s0_c0", ("record", "owner"))},
                 depends_on=("s0_c0",))
    delta = _plan([a, b])
    data = data_format.encode_target(delta, TOOLS)
    back = data_format.decode_target(data, TOOLS, "t", 0)
    assert [n.id for n in back.add_nodes] == ["s0_c0", "s0_c1"]
    assert back.add_nodes[1].inputs["person_id"].path == ("record", "owner")
    assert set(back.add_nodes[1].depends_on) == {"s0_c0"}
    assert back.outcome == "continue" and back.terminal is False


def test_encode_refuses_unrepresentable_nodes():
    node = TaskNode(id="s0_c0", operation="get_invoice", arguments={"invoice_id": "X"},
                    access="read", required=False)
    with pytest.raises(GraphError) as exc:
        data_format.encode_target(_plan([node]), TOOLS)
    assert exc.value.reason == "unrepresentable_node"


def test_decode_refuses_invalid_outputs():
    with pytest.raises(GraphError) as exc:
        data_format.decode_target(b'{"calls":[],"outcome":"maybe"}', TOOLS, "t", 0)
    assert exc.value.reason == "grammar_rejects"


def test_prompt_is_json_and_token_ids_mark_the_target():
    view = GraphView(turn_id="t", request="Show INV-7", observations=())
    prompt = data_format.prompt_bytes(view, TOOLS)
    assert prompt.endswith(data_format.PROMPT_MARK)
    body = json.loads(prompt[: -len(data_format.PROMPT_MARK)].decode("ascii"))
    assert body["request"] == "Show INV-7"
    ex = data_format.example(view, TOOLS, _plan([]), split="train", family="x",
                             schema_id="s", trace_id="t")
    ids, start = data_format.token_ids(ex)
    assert ids[0] == BOS and ids[-1] == EOS and start == 1 + len(ex.prompt)


@pytest.mark.parametrize("split", synth.SPLITS)
def test_synth_traces_all_verify_and_are_in_their_split(split):
    traces, stats = synth.generate(split, 25, 3)
    assert stats.kept == 25 and not stats.rejected
    for tr in traces:
        assert tr.split == split
        assert all(ex.split == split for ex in tr.examples)


def test_synth_splits_do_not_share_schemas_or_tool_names():
    names = {}
    for split in synth.SPLITS:
        traces, _ = synth.generate(split, 30, 5)
        names[split] = {t["name"] for tr in traces for t in tr.tools}
        ids = {tr.schema_id for tr in traces}
        names[split + "_ids"] = ids
    assert not (names["train_ids"] & names["heldout_schema_ids"])
    assert not (names["train"] & names["heldout_schema"])
    assert not (names["train"] & names["heldout_family"])
    assert not (names["heldout_schema"] & names["heldout_family"])


def test_synth_covers_all_failure_injections():
    seen = set()
    for split in ("train", "heldout_schema"):
        traces, _ = synth.generate(split, 80, 11)
        seen |= {tr.failure for tr in traces}
    assert {"missing_tool", "empty_result", "wrong_first_result", "missing_parameter",
            "parallel", "reference"} <= seen


def test_manifest_refuses_excluded_benchmarks_and_unlisted_sources():
    for bad_name in ("BFCL_v3", "gaia-2", "Hotpot_QA", "MMLU", "gsm8k", "SNIPS_nlu"):
        with pytest.raises(manifest.ManifestError) as exc:
            manifest.Manifest([manifest.Entry(bad_name, "open", "apache-2.0")])
        assert exc.value.reason == "excluded_benchmark"
    m = manifest.default_manifest()
    with pytest.raises(manifest.ManifestError) as exc:
        m.require("bfcl_v3")
    assert exc.value.reason == "excluded_benchmark"
    with pytest.raises(manifest.ManifestError) as exc:
        m.require("unlisted_source")
    assert exc.value.reason == "not_allowed"
    with pytest.raises(manifest.ManifestError) as exc:
        manifest.Manifest([manifest.Entry("x", "open", "unknown")])
    assert exc.value.reason == "license_missing"


def test_manifest_digest_is_stable_and_loads_from_file(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"datasets": [
        {"name": "synth_programmatic", "kind": "programmatic", "license": "repo"}]}))
    loaded = manifest.load_manifest(str(path))
    assert loaded.require("synth_programmatic").kind == "programmatic"
    assert loaded.digest() == manifest.load_manifest(str(path)).digest()


def test_config_refuses_unknown_keys(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"train": {"stepz": 3}}))
    with pytest.raises(train.ConfigError):
        train.load_config(str(path))


def test_loop_depth_sampling_mixes_one_loop_and_deeper():
    import random
    rng = random.Random(0)
    draws = [train.sample_loops(rng, 0.5, 4) for _ in range(400)]
    assert set(draws) == {1, 2, 3, 4}
    assert 0.4 < draws.count(1) / len(draws) < 0.7


def test_overfit_20_traces_on_cpu_decodes_valid_calls(tmp_path):
    torch.manual_seed(0)
    cfg = train.load_config(None)
    cfg["out_dir"] = str(tmp_path / "ovf")
    cfg["threads"] = 4
    cfg["train"].update(steps=60, batch=8, lr=5e-3, log_every=1000,
                        checkpoint_every=1000, one_loop_share=0.5)
    cfg["data"].update(split="train", traces=20, data_seed=1)
    report = train.train(cfg, torch.device("cpu"), resume=False, log=lambda *_: None)
    assert report["steps"] == 60 and report["examples"] >= 20
    ckpt = torch.load(tmp_path / "ovf" / "latest.pt", weights_only=False)
    model = train.build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    traces, _ = synth.generate("train", 20, 1)
    valid = 0
    total = 0
    for tr in traces:
        for ex in tr.examples:
            total += 1
            pred, _reason = evaluate.decode(model, ex, tr.tools, 1, torch.device("cpu"), 1024)
            valid += pred is not None
    assert total >= 20
    assert valid == total  # the grammar makes every decoded plan valid
    assert report["final_loss"] == report["final_loss"]  # not NaN


def test_checkpoint_resume_continues_step_count(tmp_path):
    cfg = train.load_config(None)
    cfg["out_dir"] = str(tmp_path / "r")
    cfg["train"].update(steps=4, batch=2, log_every=100, checkpoint_every=2)
    cfg["data"].update(traces=5)
    train.train(cfg, torch.device("cpu"), resume=False, log=lambda *_: None)
    assert (tmp_path / "r" / "step_000002.pt").exists()
    cfg["train"]["steps"] = 6
    report = train.train(cfg, torch.device("cpu"), resume=True, log=lambda *_: None)
    assert report["steps"] == 6


def test_evaluate_metrics_on_a_known_output():
    gold = b'{"calls":[{"operation":"add","arguments":{"a":1,"b":2}}],"outcome":"continue"}'
    same = evaluate.score(gold, gold)
    assert same["valid"] and same["call_set_exact"] and same["arg_exact"] == 1.0
    wrong = b'{"calls":[{"operation":"add","arguments":{"a":1,"b":3}}],"outcome":"continue"}'
    res = evaluate.score(wrong, gold)
    assert res["op_set_exact"] and not res["call_set_exact"] and res["arg_exact"] == 0.0
    assert evaluate.score(None, gold)["valid"] is False
