"""What the loop knows about a reply reaches the caller, streamed or not; a body that is not JSON is the caller's fault."""
import io
import json
from email.message import Message
from types import SimpleNamespace

import pytest

import api_http
import step_guard

HANDLER = next(v for v in vars(api_http).values() if isinstance(v, type) and "_mcp_reply" in vars(v))
GOT = {"content": "Your kite is red.", "events": [{"step": "you", "text": "kite?"}], "evidence": [{"id": "f1"}]}


def reply(stream):
    sent = []
    me = SimpleNamespace(_json=lambda code, body: sent.append(body), _sse_end=lambda sse: None)
    HANDLER._mcp_reply(me, "c", 0, "m", GOT, sent.append, stream, 1)
    return sent


def test_the_trace_and_the_citations_reach_the_caller():
    (body,) = reply(False)
    said = body["choices"][0]["message"]
    assert said["trace"] == GOT["events"] and said["evidence"] == body["evidence"] == GOT["evidence"]


def test_a_streamed_reply_ends_with_them():
    last = reply(True)[-1]
    assert last["trace"] == GOT["events"] and last["evidence"] == GOT["evidence"] and last["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("raw", [b"{not json", b'{"a": NaN}', b'{"a": "\xff"}', b"{} {}", b"[" * 100000, b"[1]"])
def test_a_body_that_is_not_a_json_object_is_answered_400(raw):
    sent, headers = [], Message()
    headers["Content-Length"] = str(len(raw))
    me = SimpleNamespace(headers=headers, rfile=io.BytesIO(raw),
                         _json=lambda code, body: sent.append(code), close_connection=False)
    assert HANDLER._read_body(me) is None and sent == [400]


def test_the_journal_is_read_without_asking_the_engine(tmp_path):
    ctl = SimpleNamespace(data=str(tmp_path))        # a handle has no `_path`: it lives in another process
    assert step_guard._journal_rows(ctl, "shopping") == []
    (tmp_path / "journal_shopping.jsonl").write_text(json.dumps({"op": "create"}) + "\n")
    assert step_guard._journal_rows(ctl, "shopping") == [{"op": "create"}]
