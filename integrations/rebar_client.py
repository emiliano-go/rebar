"""Dependency-free Python client for Rebar's HTTP API.

The client speaks the OpenAI-compatible surface in ``docs/reference/openapi.json``
using only the standard library. It keeps one conversation/session id for its
lifetime, so a pending confirmation can be answered by ``confirm()`` or
``decline()`` on the next call.

Example::

    import os
    from rebar_client import RebarClient

    with RebarClient("http://127.0.0.1:8791",
                     api_key=os.environ.get("REBAR_API_KEY")) as client:
        print(client.health()["ok"])
        print(client.models()["data"][0]["id"])

        reply = client.chat([
            {"role": "user", "content": "remember that my sister is Maria"},
        ])
        print(reply["choices"][0]["message"]["content"])

        stream = client.chat([
            {"role": "user", "content": "who is my sister?"},
        ], stream=True)
        for event in stream:
            delta = (event.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                print(delta["content"], end="")
        print()
        print(stream.result["choices"][0]["message"]["content"])

The server sends the optional ``data: [DONE]`` sentinel after the chunk whose
``finish_reason`` is set, then ends the HTTP body. The parser accepts both
forms, plus comments, multi-line ``data:`` fields and trailing whitespace.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid

__all__ = [
    "ChatStream",
    "RebarAPIError",
    "RebarClient",
    "RebarError",
    "RebarProtocolError",
]


class RebarError(Exception):
    """Base class for client-side Rebar failures."""


class RebarAPIError(RebarError):
    """An HTTP error from Rebar, preserving the server's OpenAI error object.

    Attributes:
        status_code: HTTP status, or ``None`` for a transport failure.
        code: the error's machine code, when the server sent one.
        type: the error type, when the server sent one.
        message: the human-readable error message.
        param: the offending parameter, when the server sent one.
        request_id: the server request id, when available.
        error: the original ``error`` value from the response body.
        body: the decoded response body (a dict when it was JSON).
    """

    def __init__(self, message, *, status_code=None, code=None, type=None,
                 param=None, request_id=None, error=None, body=None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.type = type
        self.param = param
        self.request_id = request_id
        self.error = error
        self.body = body

    def __str__(self):
        prefix = "HTTP %s: " % self.status_code if self.status_code else ""
        return prefix + str(self.message)


class RebarProtocolError(RebarError):
    """The server answered with something the documented protocol forbids."""


def _error_from_response(status, payload, reason=""):
    """Build a RebarAPIError from an HTTP error body, preserving its fields."""
    error = payload.get("error") if isinstance(payload, dict) else None
    message = None
    code = type_ = param = request_id = None
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
        type_ = error.get("type")
        param = error.get("param")
        request_id = error.get("request_id")
    elif isinstance(error, str):
        message = error
    elif isinstance(payload, dict):
        message = payload.get("message")
        code = payload.get("code")
        type_ = payload.get("type")
        request_id = payload.get("request_id")
    if not message:
        message = reason or "HTTP %s" % status
    return RebarAPIError(message, status_code=status, code=code, type=type_,
                         param=param, request_id=request_id, error=error,
                         body=payload)


def _decode_body(raw):
    """Decode a response body as JSON, falling back to UTF-8 text."""
    text = raw.decode("utf-8", "replace")
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _iter_sse(response, state):
    """Yield JSON objects from an SSE response.

    Implements the framing rules that matter here: ``data:`` fields accumulate
    until a blank line, multiple data lines join with a newline, comment lines
    start with ``:`` and are ignored, one leading space after the colon is
    removed, and ``[DONE]`` ends the stream. Other fields (``event``, ``id``,
    ``retry``) are ignored because Rebar carries everything in ``data``.
    """
    data_lines = []

    def dispatch():
        if not data_lines:
            return None
        data = "\n".join(data_lines)
        data_lines.clear()
        if data.strip() == "[DONE]":
            state["done"] = True
            return None
        try:
            value = json.loads(data)
        except ValueError as exc:
            raise RebarProtocolError(
                "invalid JSON in SSE data: %s: %r" % (exc, data[:300])) from exc
        if not isinstance(value, dict):
            raise RebarProtocolError(
                "SSE data must be a JSON object, got %s" % type(value).__name__)
        return value

    for raw in response:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            event = dispatch()
            if event is not None:
                yield event
            if state["done"]:
                return
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if not sep:
            field, value = line, ""
        if field != "data":
            continue
        if value.startswith(" "):
            value = value[1:]
        data_lines.append(value)
    # Be liberal about a final event without its terminating blank line.
    event = dispatch()
    if event is not None:
        yield event


def _blank_aggregate():
    return {
        "id": None,
        "object": "chat.completion",
        "created": None,
        "model": None,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "",
                        "reasoning_content": ""},
            "finish_reason": None,
        }],
        "usage": None,
    }


class ChatStream:
    """Iterator of SSE chat chunks with the final aggregate in ``result``.

    Iterating yields each parsed chunk exactly as the server sent it. After the
    iterator is exhausted, ``result`` is an OpenAI-shaped non-streaming
    completion assembled from the deltas, and ``complete`` says whether a
    ``finish_reason`` or ``[DONE]`` was seen. The object is also a context
    manager so the HTTP response is closed even when iteration stops early.
    """

    def __init__(self, response):
        self._response = response
        self.headers = response.headers
        self._state = {"done": False}
        self._events = _iter_sse(response, self._state)
        self._tool_calls = {}
        self.result = _blank_aggregate()
        self.complete = False
        self.done = False
        self._closed = False
        self._finished = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            event = next(self._events)
        except StopIteration:
            self._finish()
            raise
        self._merge(event)
        return event

    def _merge(self, event):
        result = self.result
        for key in ("id", "created", "model"):
            if event.get(key) is not None:
                result[key] = event[key]
        if event.get("usage") is not None:
            result["usage"] = event["usage"]
        choice = (event.get("choices") or [None])[0]
        if not isinstance(choice, dict):
            return
        target = result["choices"][0]
        if choice.get("index") is not None:
            target["index"] = choice["index"]
        delta = choice.get("delta") or {}
        message = target["message"]
        if delta.get("role"):
            message["role"] = delta["role"]
        if delta.get("content"):
            message["content"] += delta["content"]
        if delta.get("reasoning_content"):
            message["reasoning_content"] += delta["reasoning_content"]
        if delta.get("rebar_decoder"):
            message["rebar_decoder"] = (
                message.get("rebar_decoder", "") + delta["rebar_decoder"])
        for call in delta.get("tool_calls") or []:
            index = call.get("index", len(self._tool_calls))
            current = self._tool_calls.setdefault(
                index, {"id": None, "type": "function",
                        "function": {"name": "", "arguments": ""}})
            if call.get("id"):
                current["id"] = call["id"]
            if call.get("type"):
                current["type"] = call["type"]
            fn = call.get("function") or {}
            if fn.get("name"):
                current["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                current["function"]["arguments"] += fn["arguments"]
        for key in ("ui", "evidence", "trace"):
            if event.get(key):
                message[key] = event[key]
        if choice.get("finish_reason") is not None:
            target["finish_reason"] = choice["finish_reason"]
            self.complete = True

    def _finish(self):
        if self._finished:
            return
        self._finished = True
        if self._state["done"]:
            self.done = True
            self.complete = True
        if self._tool_calls:
            self.result["choices"][0]["message"]["tool_calls"] = [
                self._tool_calls[i] for i in sorted(self._tool_calls)]
        message = self.result["choices"][0]["message"]
        if not message.get("reasoning_content"):
            message.pop("reasoning_content", None)

    def close(self):
        if not self._closed:
            self._closed = True
            self._response.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class RebarClient:
    """A small, synchronous client for one Rebar server and conversation.

    Args:
        base_url: Server root (``http://127.0.0.1:8791``) or an OpenAI-style
            ``.../v1`` URL; both are accepted.
        api_key: Bearer token. When omitted, the server's anonymous mode (if
            enabled) is the only way requests succeed.
        timeout: Socket timeout in seconds for every request.
        session_id: Stable conversation id sent as ``X-Session-Id``. A random
            one is created per client by default so pending confirmations flow
            from one chat call to the next; pass ``""`` to send no header.

    The client is a context manager and holds no persistent socket: ``close``
    only prevents further calls.
    """

    def __init__(self, base_url, api_key=None, timeout=60.0, session_id=None):
        base = str(base_url or "").rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if base.endswith("/v1"):
            self._origin = base[:-3]
            self._api = base
        else:
            self._origin = base
            self._api = base + "/v1"
        self.base_url = base
        self.api_key = api_key
        self.timeout = float(timeout)
        self.session_id = ("rebar-client-" + uuid.uuid4().hex
                           if session_id is None else session_id)
        self._closed = False

    def _ensure_open(self):
        if self._closed:
            raise RebarError("client is closed")

    def _headers(self, extra=None, session_id=None):
        headers = {"Accept": "application/json",
                   "User-Agent": "rebar-stdlib-client/1.0"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        sid = self.session_id if session_id is None else session_id
        if sid:
            headers["X-Session-Id"] = sid
        headers.update(extra or {})
        return headers

    def _open(self, method, path, body=None, extra_headers=None,
              session_id=None, accept="application/json"):
        """Send one request and return the open HTTP response."""
        self._ensure_open()
        url = path if path.startswith(("http://", "https://")) else (
            self._origin + path)
        data = None
        if body is not None:
            if isinstance(body, bytes):
                data = body
            elif isinstance(body, str):
                data = body.encode("utf-8")
            else:
                data = json.dumps(body).encode("utf-8")
        headers = self._headers(extra_headers, session_id=session_id)
        headers["Accept"] = accept
        if data is not None:
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(url, data=data, headers=headers,
                                         method=method)
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            payload = _decode_body(raw)
            raise _error_from_response(exc.code, payload, exc.reason) from None
        except urllib.error.URLError as exc:
            raise RebarAPIError(
                "could not reach Rebar at %s: %s" % (self._origin, exc.reason)
            ) from exc

    @staticmethod
    def _read_json(response):
        with response:
            raw = response.read()
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise RebarProtocolError(
                "response was not JSON: %s" % exc) from exc

    def request(self, method, path, body=None, headers=None, session_id=None):
        """Call an arbitrary documented route and return decoded JSON."""
        response = self._open(method.upper(), path, body, headers,
                              session_id=session_id)
        return self._read_json(response)

    def health(self):
        """GET /healthz: the unauthenticated liveness document."""
        return self._read_json(self._open("GET", "/healthz"))

    def models(self):
        """GET /v1/models: the OpenAI-compatible model list document."""
        return self._read_json(self._open("GET", "/v1/models"))

    def model(self, model_id):
        """GET /v1/models/{id}: one model entry, or RebarAPIError 404.

        The server answers 404 with ``code: "model_not_found"`` and
        ``param: "model"`` for any id it does not serve.
        """
        quoted = urllib.parse.quote(str(model_id), safe="")
        return self._read_json(self._open("GET", "/v1/models/" + quoted))

    def chat(self, messages, stream=False, **params):
        """POST one chat turn.

        Args:
            messages: A list of OpenAI-style message objects, or a string
                (wrapped as one user message).
            stream: When true, return a :class:`ChatStream` instead of a dict.
            **params: Forwarded request fields. Common ones are ``model``,
                ``tools``, ``stream_options``, ``org`` and ``temperature``.
                Client-only keys: ``session_id`` overrides the conversation id,
                ``idempotency_key`` sets ``Idempotency-Key``, and ``headers``
                merges extra request headers.

        Returns:
            The parsed non-streaming completion, or a :class:`ChatStream`.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = dict(params)
        session_id = body.pop("session_id", None)
        idempotency_key = body.pop("idempotency_key", None)
        extra_headers = dict(body.pop("headers", None) or {})
        if idempotency_key:
            extra_headers["Idempotency-Key"] = str(idempotency_key)
        body["messages"] = messages
        if stream:
            body["stream"] = True
            response = self._open(
                "POST", "/v1/chat/completions", body, extra_headers,
                session_id=session_id, accept="text/event-stream")
            return ChatStream(response)
        return self.request("POST", "/v1/chat/completions", body,
                            extra_headers, session_id=session_id)

    def confirm(self, messages=None, **params):
        """Answer a pending confirmation with the next user message ``confirm``.

        The client's stable session id is what lets the server match this to
        the pending write. Pass the prior message list if you want the full
        conversation sent as well; otherwise only the confirm message is sent.
        """
        msgs = list(messages or [])
        msgs.append({"role": "user", "content": "confirm"})
        return self.chat(msgs, **params)

    def decline(self, messages=None, **params):
        """Answer a pending confirmation with ``decline``.

        Same session and message rules as :meth:`confirm`.
        """
        msgs = list(messages or [])
        msgs.append({"role": "user", "content": "decline"})
        return self.chat(msgs, **params)

    def close(self):
        """Prevent further requests. There is no persistent socket to close."""
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
