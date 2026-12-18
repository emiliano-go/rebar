#!/usr/bin/env python3
"""rebar over plain HTTP with no SDK: urllib plus a small SSE reader.

    REBAR_API_KEY=choose-something python integrations/stdlib_client_example.py

The server is the OpenAI-compatible rebar API (default http://127.0.0.1:8791).
No third-party package is imported.
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("REBAR_BASE_URL", "http://127.0.0.1:8791")
API_KEY = os.environ.get("REBAR_API_KEY", "")
MODEL = os.environ.get("REBAR_MODEL", "rebar")


def request(path, body=None, session=None, stream=False):
    """A JSON request; returns the decoded body or raises for an HTTP error."""
    url = BASE_URL + path
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST" if body else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if API_KEY:
        req.add_header("Authorization", "Bearer " + API_KEY)
    if session:
        # Keeps pending confirmations and referents on one conversation.
        req.add_header("X-Session-Id", session)
    try:
        resp = urllib.request.urlopen(req, timeout=120)
        if stream:
            # Returned open: the caller consumes it and closes it at EOF.
            return resp
        with resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError("HTTP %s: %s" % (exc.code, detail)) from None


def chat(message, session=None):
    """One non-streaming turn; returns the answer text."""
    out = request("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": message}],
    }, session=session)
    return out["choices"][0]["message"]["content"]


def chat_stream(message, session=None):
    """One streaming turn; prints reasoning, returns the answer text."""
    resp = request("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": message}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }, session=session, stream=True)
    parts = []
    for raw in resp:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if not line.startswith("data: "):
            continue  # blank separator line
        payload = line[6:]
        if payload == "[DONE]":
            break  # the sentinel ends the stream
        frame = json.loads(payload)
        choices = frame.get("choices") or []
        if not choices:
            continue  # usage frame
        delta = choices[0].get("delta") or {}
        if delta.get("reasoning_content"):
            sys.stderr.write(delta["reasoning_content"])
        if delta.get("content"):
            parts.append(delta["content"])
    # The server ends the stream with `data: [DONE]`, handled above.
    return "".join(parts)


def main():
    session = "stdlib-example"
    print("non-stream:", chat("hello", session))
    print("stream:", chat_stream("hello", session))
    try:
        request("/v1/does-not-exist")  # 404, raised as RuntimeError
    except RuntimeError as exc:
        print("error:", exc, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
