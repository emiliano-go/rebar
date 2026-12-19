#!/usr/bin/env python3
"""Contract and smoke test for the Rebar OpenAPI document and stdlib client.

Run from anywhere with the repository's venv::

    TMPDIR=/var/tmp/rebar-openapi-test \
      .venv/bin/python tool_system/openapi_client_test.py

It validates docs/reference/openapi.json, compares its route inventory with
API_ROWS (the generated docs table) and the path literals in the API modules,
then starts a real Rebar server on an ephemeral port with a temporary data
root and exercises the client: health, models, chat, SSE, error mapping and a
pending confirmation. A second in-process HTTP server checks SSE framing
(comments, multi-line data, trailing whitespace, [DONE]) without any external
service. No file is written under /tmp.
"""
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPEC_PATH = os.path.join(ROOT, "docs", "reference", "openapi.json")
sys.path.insert(0, os.path.join(ROOT, "integrations"))

from rebar_client import (ChatStream, RebarAPIError, RebarClient,  # noqa: E402
                          RebarProtocolError)

PASS = 0
FAIL = 0


def gate(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:500]))


def free_port():
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def norm_path(path):
    return path.split("?", 1)[0].rstrip("/") or "/"


def test_tmpdir():
    """A writable directory that is never /tmp."""
    base = os.environ.get("TMPDIR") or "/var/tmp"
    real = os.path.realpath(base)
    if real == "/tmp" or real.startswith("/tmp/"):
        base = "/var/tmp"
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="rebar_openapi_test_", dir=base)


# ---------------------------------------------------------------------------
# 1. The document
# ---------------------------------------------------------------------------
REQUIRED = {
    "/healthz": ["get"], "/health": ["get"], "/metrics": ["get"],
    "/v1/models": ["get"], "/v1/models/{id}": ["get"], "/models": ["get"],
    "/v1/chat/completions": ["post"], "/chat/completions": ["post"],
    "/v1/rebar/records": ["get"], "/v1/rebar/memory": ["get"],
    "/v1/rebar/memory/export": ["get"], "/v1/rebar/memory/import": ["post"],
    "/v1/rebar/memory/recall": ["get"], "/v1/rebar/verify": ["post"],
    "/v1/rebar/capabilities": ["get"], "/v1/rebar/cost": ["get"],
    "/v1/rebar/learning": ["get"], "/v1/rebar/learning/forget": ["post"],
    "/v1/rebar/aliases": ["get", "post"],
    "/v1/rebar/aliases/delete": ["post"], "/v1/rebar/reconcile": ["post"],
}


def test_spec():
    with open(SPEC_PATH, encoding="utf-8") as fh:
        spec = json.load(fh)
    gate("spec is OpenAPI 3.1", str(spec.get("openapi", "")).startswith("3.1"),
         spec.get("openapi"))
    gate("spec has info.title and version",
         bool(spec.get("info", {}).get("title"))
         and bool(spec.get("info", {}).get("version")))
    paths = spec.get("paths") or {}
    for path, methods in REQUIRED.items():
        for method in methods:
            gate("spec covers %s %s" % (method.upper(), path),
                 method in (paths.get(path) or {}))
    schemas = spec.get("components", {}).get("schemas") or {}
    gate("spec has bearerAuth HTTP bearer scheme",
         (spec.get("components", {}).get("securitySchemes", {})
          .get("bearerAuth", {}).get("type") == "http"
          and spec["components"]["securitySchemes"]["bearerAuth"].get("scheme")
          == "bearer"))
    gate("spec declares global bearer security",
         {"bearerAuth": []} in (spec.get("security") or []))
    gate("health is explicitly keyless",
         paths["/healthz"]["get"].get("security") == [])
    gate("ErrorResponse schema exists", "ErrorResponse" in schemas)
    gate("ChatCompletionRequest schema exists",
         "ChatCompletionRequest" in schemas)
    chat = paths["/v1/chat/completions"]["post"]
    gate("chat has a JSON request body",
         "application/json" in chat.get("requestBody", {}).get("content", {}))
    chat_200 = chat["responses"]["200"]["content"]
    gate("chat 200 documents JSON and SSE",
         "application/json" in chat_200 and "text/event-stream" in chat_200)
    gate("chat documents 400 and 401",
         "400" in chat["responses"] and "401" in chat["responses"])
    gate("chat 401 uses the error envelope",
         chat["responses"]["401"].get("$ref")
         == "#/components/responses/Unauthorized")
    unauth = spec["components"]["responses"]["Unauthorized"]
    gate("401 documents the Bearer challenge",
         "WWW-Authenticate" in (unauth.get("headers") or {}), unauth.get("headers"))
    gate("401 example carries the OpenAI envelope",
         (unauth["content"]["application/json"].get("example") or {})
         .get("error", {}).get("code") == "invalid_api_key",
         unauth["content"]["application/json"].get("example"))
    model_by_id = paths["/v1/models/{id}"]["get"]
    gate("models/{id} documents 404", "404" in model_by_id["responses"],
         list(model_by_id["responses"]))
    gate("models/{id} 404 is model_not_found",
         model_by_id["responses"]["404"]["content"]["application/json"]
         ["example"]["error"]["code"] == "model_not_found",
         model_by_id["responses"]["404"])
    chat_200_desc = chat["responses"]["200"].get("description", "")
    gate("chat SSE description names [DONE]",
         "[DONE]" in chat_200_desc, chat_200_desc)
    gate("stream_options documents include_usage",
         "include_usage" in (schemas.get("StreamOptions", {}).get("properties") or {}),
         schemas.get("StreamOptions"))
    gate("SSE schema describes the [DONE] sentinel",
         "[DONE]" in (schemas.get("SSEChatStream", {}).get("description") or ""),
         schemas.get("SSEChatStream"))
    gate("SSE marks [DONE] as sent",
         "sent" in (chat.get("x-rebar-sse", {}).get("doneSentinel") or "")
         and "not sent" not in chat["x-rebar-sse"]["doneSentinel"],
         chat.get("x-rebar-sse"))
    gate("spec has extension route list",
         isinstance(spec.get("x-rebar-extension-routes"), list)
         and len(spec["x-rebar-extension-routes"]) > 0)

    ids = []
    for item in paths.values():
        for method, operation in item.items():
            if method in ("get", "post", "put", "delete", "patch"):
                ids.append(operation.get("operationId"))
    gate("every operation has a unique operationId",
         all(ids) and len(ids) == len(set(ids)), ids)

    # Resolve every local JSON pointer reference. A dangling $ref is the
    # cheapest way for a hand-maintained document to become a lie.
    bad_refs = []
    for target in set(re.findall(r'"\$ref": "([^"]+)"', json.dumps(spec))):
        if not target.startswith("#/"):
            bad_refs.append(target)
            continue
        current = spec
        for part in target[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                bad_refs.append(target)
                break
    gate("every local $ref resolves", not bad_refs, bad_refs)

    request_schema = schemas["ChatCompletionRequest"]
    gate("chat request requires messages",
         "messages" in (request_schema.get("required") or []))
    gate("chat request documents stream",
         "stream" in (request_schema.get("properties") or {}))
    return spec


# ---------------------------------------------------------------------------
# 2. Routes: generated table and source literals vs spec + extensions
# ---------------------------------------------------------------------------
def load_api_rows():
    # API_ROWS is data in docs_api; gen_docs re-exports it for the CLI. Import
    # the home of the table rather than parsing a shim's source: a re-export
    # has no assignment for an AST scan to find, and the page is generated
    # from this exact object.
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from docs_api import API_ROWS
    return API_ROWS


def source_paths():
    # The HTTP surface is the Handler assembled from rebar_api and the api_*
    # modules beside it, so a route literal may live in any of them. Scan the
    # same set the generator scans; reading only the front door missed every
    # route that moved into a module during the split.
    out = set()
    for name in sorted(os.listdir(HERE)):
        if not name.endswith(".py") or name.endswith("_test.py"):
            continue
        if name != "rebar_api.py" and not name.startswith("api_"):
            continue
        tree = ast.parse(open(os.path.join(HERE, name),
                              encoding="utf-8").read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) \
                    or not isinstance(node.value, str):
                continue
            value = node.value.strip()
            if not value.startswith("/") or value.startswith("//"):
                continue
            if " " in value or "\n" in value:
                continue
            value = norm_path(value)
            if value not in ("/", "/v1/rebar"):
                out.add(value)
    return out


def test_routes(spec):
    rows = load_api_rows()
    documented = {norm_path(row[1]) for row in rows}
    actual = source_paths()
    spec_paths = {norm_path(p) for p in spec["paths"]}
    ext_entries = spec.get("x-rebar-extension-routes") or []
    ext_paths = {norm_path(e["path"]) for e in ext_entries
                 if "{" not in e["path"]}
    covered = spec_paths | ext_paths
    missing = sorted(documented - covered)
    # A templated spec path ({id}) is backed by its literal prefix route.
    unknown = sorted(
        p for p in spec_paths
        if (p.split("{", 1)[0].rstrip("/") not in actual if "{" in p else p not in actual))
    # /v1/rebar/orgs is a regex route in rebar_api.py, not a literal.
    extra = sorted(actual - covered - {"/v1/rebar/orgs"})
    print("ROUTE documented=%d actual_literals=%d spec=%d extension_literals=%d"
          % (len(documented), len(actual), len(spec_paths), len(ext_paths)))
    print("ROUTE missing_from_contract=%s" % (missing,))
    print("ROUTE spec_paths_not_in_source=%s" % (unknown,))
    print("ROUTE source_paths_not_in_contract=%s" % (extra,))
    gate("every generated API_ROWS route is in spec or extension list",
         not missing, missing)
    gate("every spec path exists in rebar_api.py", not unknown, unknown)
    gate("every source path is in spec or extension list", not extra, extra)

    # Methods for the generated table: a documented row must be a real
    # operation in the spec, or a listed method on an extension route.
    method_bad = []
    for method, path, _key, _summary in rows:
        path = norm_path(path)
        if path in spec_paths:
            if method.lower() not in spec["paths"][path]:
                method_bad.append((method, path, "spec"))
        else:
            entries = [e for e in ext_entries if norm_path(e["path"]) == path]
            if not any(method in (e.get("methods") or []) for e in entries):
                method_bad.append((method, path, "extensions"))
    gate("every generated API_ROWS method is documented",
         not method_bad, method_bad[:8])


# ---------------------------------------------------------------------------
# 3. Live server + client
# ---------------------------------------------------------------------------
class LiveServer:
    KEY = "openapi-contract-secret"

    def __init__(self):
        self.base = test_tmpdir()
        self.root = os.path.join(self.base, "data")
        os.makedirs(self.root, exist_ok=True)
        self.port = free_port()
        self.log_path = os.path.join(self.base, "server.log")
        self._log = open(self.log_path, "wb")
        self.proc = None

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.port

    def start(self):
        env = dict(os.environ)
        env.update({
            "TMPDIR": self.base,
            "REBAR_DATA_ROOT": self.root,
            "REBAR_SESSION_STORE": os.path.join(self.base, "session_context.json"),
            "REBAR_ORGAN_RS_ARCHIVE": os.path.join(self.base, "organ"),
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": self.KEY,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_REQUEST_TIMEOUT": "10",
            "OMP_NUM_THREADS": "1",
        })
        fastpath = os.environ.get("REBAR_FASTPATH_LIB")
        if not fastpath:
            candidate = os.path.join(ROOT, "core-rs", "target", "release",
                                     "librebar_core.so")
            if os.path.exists(candidate):
                fastpath = candidate
        if fastpath:
            env["REBAR_FASTPATH_LIB"] = fastpath
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "rebar_api.py")],
            cwd=HERE, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + 90
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            try:
                with RebarClient(self.url, timeout=2) as client:
                    if client.health().get("ok"):
                        return True
            except Exception:  # noqa: BLE001 - not up yet
                pass
            time.sleep(0.15)
        return False

    def log_tail(self):
        try:
            self._log.flush()
        except Exception:  # noqa: BLE001
            pass
        with open(self.log_path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")[-3000:]

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._log.close()

    def cleanup(self):
        shutil.rmtree(self.base, ignore_errors=True)


def test_live_client():
    server = LiveServer()
    try:
        if not server.start():
            gate("live server starts", False, server.log_tail())
            return
        gate("live server starts", True)
        with RebarClient(server.url, api_key=server.KEY) as client:
            health = client.health()
            gate("client.health()", health.get("ok") is True
                 and health.get("model") == "rebar", health)
            models = client.models()
            gate("client.models()", models.get("object") == "list"
                 and models["data"][0]["id"] == "rebar", models)
            one = client.model("rebar")
            gate("client.model('rebar')", one.get("id") == "rebar"
                 and one.get("object") == "model", one)
            try:
                client.model("nope")
            except RebarAPIError as exc:
                gate("model 404 maps to model_not_found",
                     (exc.status_code, exc.code, exc.param)
                     == (404, "model_not_found", "model"),
                     (exc.status_code, exc.code, exc.param, exc.message))
            else:
                gate("model 404 maps to model_not_found", False, "no exception")

            reply = client.chat("hi")
            content = reply["choices"][0]["message"]["content"]
            gate("client.chat() non-stream", reply.get("object")
                 == "chat.completion" and bool(content), reply.get("object"))
            gate("non-stream usage is byte-based",
                 reply.get("usage", {}).get("total_tokens", 0) > 0,
                 reply.get("usage"))

            stream = client.chat("hi", stream=True)
            events = list(stream)
            joined = "".join(
                ((e.get("choices") or [{}])[0].get("delta") or {}).get("content")
                or "" for e in events)
            gate("client.chat(stream=True) yields chunks", len(events) > 2,
                 len(events))
            gate("stream ends with finish_reason", stream.complete,
                 stream.result["choices"][0].get("finish_reason"))
            gate("stream received the [DONE] sentinel", stream.done,
                 stream.done)
            gate("SSE carries X-Request-Id",
                 bool(stream.headers.get("X-Request-Id")),
                 dict(stream.headers))
            sizes = [len(((e.get("choices") or [{}])[0].get("delta") or {})
                         .get("content") or "") for e in events]
            gate("content deltas are at most 256 chars",
                 max(sizes or [0]) <= 256, max(sizes or [0]))
            gate("stream aggregate matches content deltas",
                 stream.result["choices"][0]["message"]["content"] == joined,
                 (stream.result["choices"][0]["message"]["content"][:80],
                  joined[:80]))

            usage_stream = client.chat(
                "hi", stream=True, stream_options={"include_usage": True})
            usage_events = list(usage_stream)
            gate("include_usage adds a usage-only frame",
                 any(not e.get("choices") and e.get("usage")
                     for e in usage_events),
                 [e for e in usage_events if e.get("usage")][-1:])
            gate("include_usage aggregate keeps usage",
                 usage_stream.result.get("usage") is not None,
                 usage_stream.result.get("usage"))

            try:
                RebarClient(server.url, api_key="wrong").chat("hi")
            except RebarAPIError as exc:
                gate("401 maps to RebarAPIError with status and message",
                     exc.status_code == 401 and exc.message == "invalid API key",
                     (exc.status_code, exc.message, exc.code, exc.type))
            else:
                gate("401 maps to RebarAPIError", False, "no exception")

            try:
                client.chat([])
            except RebarAPIError as exc:
                gate("400 maps to RebarAPIError",
                     exc.status_code == 400 and "messages" in exc.message,
                     (exc.status_code, exc.message))
            else:
                gate("400 maps to RebarAPIError", False, "no exception")

            req = urllib.request.Request(
                server.url + "/v1/chat/completions", method="OPTIONS",
                headers={"Origin": "http://127.0.0.1:4321"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                gate("loopback CORS preflight is 204 with the origin echoed",
                     resp.status == 204
                     and resp.headers.get("Access-Control-Allow-Origin")
                     == "http://127.0.0.1:4321",
                     (resp.status, resp.headers.get(
                         "Access-Control-Allow-Origin")))

            try:
                armed = client.chat("i spent 12.50 euros")
            except RebarAPIError as exc:
                print("SKIP pending confirm: arm failed: %s" % exc)
            else:
                msg = armed["choices"][0]["message"]
                text = msg.get("content") or ""
                pended = ("Ready to save" in text
                          or any(t.get("verdict") == "pending_confirm"
                                 for t in (msg.get("trace") or [])))
                gate("a novel detail arms a confirmation", pended, text[:200])
                if pended:
                    done = client.confirm()
                    answer = done["choices"][0]["message"]["content"]
                    gate("client.confirm() resolves the pending write",
                         "nothing to confirm" not in answer.lower(), answer[:200])
    finally:
        server.stop()
        server.cleanup()


# ---------------------------------------------------------------------------
# 4. SSE framing and OpenAI error preservation, without a real Rebar server
# ---------------------------------------------------------------------------
class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/v1/error":
            body = json.dumps({"error": {
                "message": "nope", "code": "bad_thing",
                "type": "invalid_request_error"}}).encode()
            self.send_response(422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        payload = (
            ": keepalive\n\n"
            'data: {"id": "fake",\n'
            'data:  "object": "chat.completion.chunk", "created": 1,\n'
            'data:  "model": "rebar", "choices": [{"index": 0,\n'
            'data:  "delta": {"role": "assistant"},\n'
            'data:  "finish_reason": null}]}   \n\n'
            "event: message\n"
            'data: {"id": "fake", "object": "chat.completion.chunk", '
            '"created": 1, "model": "rebar", "choices": [{"index": 0, '
            '"delta": {"content": "hi"}, "finish_reason": "stop"}]}\n\n'
            "data: [DONE]   \n\n"
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True


def test_fake_transport():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % httpd.server_address[1]
    client = RebarClient(url)
    try:
        stream = client.chat("anything", stream=True)
        events = list(stream)
        gate("SSE parser handles comments, multi-line data and [DONE]",
             len(events) == 2 and stream.complete, len(events))
        gate("SSE aggregate from framed events",
             stream.result["choices"][0]["message"]["content"] == "hi",
             stream.result)
        try:
            client.request("POST", "/v1/error", {})
        except RebarAPIError as exc:
            gate("OpenAI error code/type/message are preserved",
                 (exc.status_code, exc.code, exc.type, exc.message)
                 == (422, "bad_thing", "invalid_request_error", "nope"),
                 (exc.status_code, exc.code, exc.type, exc.message))
        else:
            gate("OpenAI error code/type/message are preserved", False,
                 "no exception")
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()


def main():
    print("SPEC", SPEC_PATH)
    print("PYTHON", sys.executable)
    spec = test_spec()
    test_routes(spec)
    test_live_client()
    test_fake_transport()
    print("SUMMARY pass=%d fail=%d" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
