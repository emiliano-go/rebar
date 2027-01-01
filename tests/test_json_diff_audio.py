"""Tests for json_schema_mask, artifact_diff, and audio_organ."""
from __future__ import annotations

import json
import pytest

from core_py.loud import FellBack
from organ.graph.errors import GraphError
from organ.graph.turn_graph import TurnGraph
from organ.graph.json_schema_mask import (
    SchemaValidationError,
    project_to_graph,
    render_bound_json,
    validate_schema,
)
from organ.graph.artifact_diff import (
    diff_artifacts,
    diff_dicts,
    diff_tables,
    diff_texts,
)
from organ.graph.audio_organ import AudioOrgan


class _FakeAudioBackend:
    def transcribe(self, audio: bytes | str) -> str:
        return f"transcript:{audio!r}"

    def synthesize(self, text: str) -> bytes:
        return f"wav:{text}".encode("utf-8")


# ---- 1. json_schema_mask ----


def test_validate_schema_rejects_invalid():
    with pytest.raises(SchemaValidationError):
        validate_schema("not-a-dict")
    with pytest.raises(SchemaValidationError):
        validate_schema({"type": "unknown_type"})


def test_project_and_render_bound_json():
    g = TurnGraph()
    schema = {
        "type": "object",
        "required": ["name", "count"],
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    res = project_to_graph(g, schema, {"name": "apples", "count": 5, "tags": ["fruit"]})
    assert res["json"] == {"name": "apples", "count": 5, "tags": ["fruit"]}
    rendered = render_bound_json(g, res["bindings"], schema)
    assert json.loads(rendered) == {"name": "apples", "count": 5, "tags": ["fruit"]}
    live = g.nodes(live_only=True)
    for nid in res["bindings"].values():
        assert nid in live


def test_reverted_node_cannot_be_emitted():
    g = TurnGraph()
    schema = {"type": "object", "properties": {"item": {"type": "string"}}}
    res = project_to_graph(g, schema, {"item": "milk"})
    nid = res["bindings"]["item"]
    g.revert(nid, "bad extraction")
    with pytest.raises(SchemaValidationError):
        render_bound_json(g, res["bindings"], schema)


# ---- 2. artifact_diff ----


def test_diff_dicts_provenance():
    g = TurnGraph()
    ids = diff_dicts(g, {"a": 1, "b": 2}, {"b": 3, "c": 4})
    live = g.nodes(live_only=True)
    kinds = {live[i]["data"]["key"]: live[i]["data"] for i in ids}
    assert kinds["a"]["diff_kind"] == "removed"
    assert kinds["a"]["provenance"] == ["[S1]"]
    assert kinds["b"]["diff_kind"] == "changed"
    assert kinds["b"]["provenance"] == ["[S1]", "[S2]"]
    assert kinds["c"]["diff_kind"] == "added"
    assert kinds["c"]["provenance"] == ["[S2]"]


def test_diff_texts_and_tables():
    g = TurnGraph()
    t_ids = diff_texts(g, "line1\nline2\n", "line1\nline2_mod\nline3\n")
    assert len(t_ids) >= 1
    live = g.nodes(live_only=True)
    assert all(live[i]["kind"] == "evidence" for i in t_ids)

    csv1 = "id,val\n1,a\n2,b\n"
    csv2 = "id,val\n1,a\n2,c\n3,d\n"
    c_ids = diff_tables(g, csv1, csv2, key_col="id")
    live = g.nodes(live_only=True)
    summaries = [live[i]["data"]["summary"] for i in c_ids]
    assert any("changed row[2].val" in s for s in summaries)
    assert any("added row[3]" in s for s in summaries)

    d_ids = diff_artifacts(g, {"x": 1}, {"x": 2})
    assert len(d_ids) == 1


# ---- 3. audio_organ ----


def test_audio_organ_raises_loudly_without_backend():
    g = TurnGraph()
    organ = AudioOrgan()
    with pytest.raises((FellBack, RuntimeError)):
        organ.transcribe_to_graph(g, b"raw-audio")
    with pytest.raises((FellBack, RuntimeError)):
        organ.synthesize_reply(g, "hello")


def test_audio_organ_with_injectable_backend():
    g = TurnGraph()
    organ = AudioOrgan(backend=_FakeAudioBackend())
    nid, transcript = organ.transcribe_to_graph(g, b"pcm")
    assert "transcript:" in transcript
    assert g.nodes(live_only=True)[nid]["kind"] == "evidence"

    audio = organ.synthesize_reply(g, "done", from_node=nid)
    assert audio == b"wav:done"

    g.revert(nid, "noisy audio")
    with pytest.raises(GraphError):
        organ.synthesize_reply(g, "retry", from_node=nid)
