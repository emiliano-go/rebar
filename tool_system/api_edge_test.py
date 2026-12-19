"""API edge suite: request/response shapes, auth, streaming and concurrency.

Every gate here was a real probe against a real rebar-api process on a
throwaway data root, because these are the properties only a process and a
socket can have: what a malformed body does, whether a chunked request is
read, whether a retry is scoped to the caller, whether two turns running at
once can put each other's trace in a response.

The regressions this pins (all measured, all fixed in rebar_api.py unless
the gate says otherwise):

  * a literal JSON `null` body sent no HTTP response at all, because None is
    also the "already answered" sentinel of the body reader;
  * a non-object body, a non-list `messages`, a non-object message and a
    non-string `content` each reached the engine and came back as a 500;
  * a non-ASCII Authorization header made hmac.compare_digest raise, so a
    bad key was a 500 instead of a 401;
  * a chunked request body was never read: the server answered an empty
    turn and parsed the chunks as a bogus next request;
  * `stream_options` of the wrong type crashed after the SSE headers, so
    the chunked body was never terminated; `"stream": "false"` streamed;
  * an Idempotency-Key was global, so one user's retry replayed another
    user's answer (and skipped the second user's write);
  * the response trace was read from a process-global LAST_TRACE after the
    turn, so two concurrent turns could swap traces (and user text);
  * concurrent record_turn calls lost rows (read-modify-write with only the
    open/save halves locked).

Run: python3 tool_system/api_edge_test.py
"""
import http.client as http_client
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KEY = "edge-secret"
TOK_A = "tok-a"
TOK_B = "tok-b"
TMP = tempfile.mkdtemp(prefix="rebar_api_edge_")

PASS = 0
FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:400]))


def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def http(port, method, path, body=None, headers=None, timeout=120):
    """(code, body bytes, headers). Never raises: an error is code 0.

    A body that is not bytes is JSON-encoded; bytes go as sent, so a caller
    can send exactly the malformed document it wants to test.
    """
    conn = http_client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        conn.request(method, path, body=data, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read(), dict(resp.getheaders())
    except Exception as e:  # noqa: BLE001 - a dead socket is a result here
        return 0, ("%s: %s" % (type(e).__name__, e)).encode(), {}
    finally:
        conn.close()


def auth(token=KEY):
    return {"Authorization": "Bearer %s" % token}


def chat(text, **extra):
    body = {"model": "rebar",
            "messages": [{"role": "user", "content": text}]}
    body.update(extra)
    return body


def trace_text(payload):
    try:
        return payload["choices"][0]["message"]["trace"][0]["text"]
    except Exception:  # noqa: BLE001 - a malformed answer is the failure
        return None


def sse_events(raw):
    """Every JSON `data:` payload of an SSE body; [] on a broken frame.

    `data: [DONE]` is the OpenAI end-of-stream sentinel, not a payload: it
    is skipped rather than parsed (the stream tests below still require the
    frames they read to be JSON).
    """
    out = []
    for line in raw.decode("utf-8", "replace").split("\n"):
        if not line.startswith("data: "):
            continue
        if line[6:].strip() == "[DONE]":
            continue
        try:
            out.append(json.loads(line[6:]))
        except ValueError:
            return []
    return out


def raw_exchange(port, payload, timeout=10):
    """Send raw bytes, read until the server closes. For requests a client
    library refuses to construct (bad Content-Length, bad chunk framing)."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(payload)
        out = b""
        try:
            while True:
                part = s.recv(4096)
                if not part:
                    return out
                out += part
        except socket.timeout:
            # a server that never answers is a failed gate, not a crashed suite
            return out + b"<timeout>"
    finally:
        s.close()


class Server:
    """A real rebar-api process with its own data root and port."""

    def __init__(self, **env_extra):
        self.port = free_port()
        self.root = os.path.join(TMP, "root")
        os.makedirs(self.root, exist_ok=True)
        self.log_path = os.path.join(TMP, "server.log")
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": KEY,
            "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob"}),
            # The workspace owner is the operator here, named explicitly:
            # CHAT_USER is no longer an admin just by being the default.
            "REBAR_ADMIN_USERS": "default",
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_MAX_BODY": "65536",
            "REBAR_REQUEST_TIMEOUT": "3",
            "REBAR_PROXY_TOKEN": "proxy-secret",
        })
        env.update({k: str(v) for k, v in env_extra.items()})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._log, stderr=subprocess.STDOUT, cwd=HERE)

    def wait_ready(self, seconds=60):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _body, _h = http(self.port, "GET", "/healthz", timeout=2)
            if code == 200:
                return True
            time.sleep(0.1)
        return False

    def exports(self):
        return os.path.join(self.root, "users", "default", "exports")

    def log_text(self):
        try:
            self._log.flush()
        except Exception:  # noqa: BLE001
            pass
        with open(self.log_path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._log.close()


srv = Server()
if not srv.wait_ready():
    print("FAIL server did not start")
    print(srv.log_text()[-2000:])
    sys.exit(1)
PORT = srv.port


def _a_shapes():
    # ---------------------------------------------------------------- A. shapes
    code, body, _ = http(PORT, "POST", "/v1/chat/completions", b"{not json", auth())
    gate("A1 malformed JSON is 400", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", b"null", auth())
    gate("A2 JSON null gets a 400 response (was: no response)", code == 400,
         (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", b"[]", auth())
    gate("A3 a JSON list body is 400 (was 500)", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": "hi"}, auth())
    gate("A4 messages as a string is 400 (was 500)", code == 400,
         (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": [42]}, auth())
    gate("A5 a non-object message is 400 (was 500)", code == 400,
         (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": [{"role": "user", "content": 123}]}, auth())
    gate("A6 numeric content is 400 (was 500)", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": [{"role": "user",
                                        "content": {"a": 1}}]}, auth())
    gate("A7 object content is 400 (was 500)", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"model": "rebar"}, auth())
    gate("A8 missing messages is 400", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": []}, auth())
    gate("A9 empty messages is 400", code == 400, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": [
                             {"role": "user",
                              "content": [{"type": "text",
                                           "text": "hello there"}]}]}, auth())
    gate("A10 multimodal content list is accepted", code == 200, (code, body[:160]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         {"messages": [
                             {"role": "user", "content": "first"},
                             {"role": "assistant", "content": "ok"},
                             {"role": "user", "content": "second"}]}, auth())
    got = json.loads(body) if code == 200 else {}
    gate("A11 the last user message is the turn",
         code == 200 and trace_text(got) == "second", (code, trace_text(got)))

    # ------------------------------------------------------- B. size / transfer
    raw = raw_exchange(PORT,
                       b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                       b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                       b"Content-Length: 999999\r\n\r\n")
    gate("B1 an oversize Content-Length is 413 before reading",
         b"413" in raw.split(b"\r\n")[0], raw[:120])
    return body, code, got, raw


def _b_size_transfer(code, body, got, raw):

    conn = http_client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    chunk_body = json.dumps(chat("hello chunked")).encode()
    try:
        conn.putrequest("POST", "/v1/chat/completions")
        for k, v in auth().items():
            conn.putheader(k, v)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(b"%x\r\n" % len(chunk_body) + chunk_body + b"\r\n0\r\n\r\n")
        resp = conn.getresponse()
        code, body = resp.status, resp.read()
    finally:
        conn.close()
    got = json.loads(body) if code == 200 else {}
    gate("B2 a chunked body is decoded, not ignored",
         code == 200 and trace_text(got) == "hello chunked",
         (code, trace_text(got)))

    big = json.dumps(chat("x" * (65536 + 1024))).encode()
    raw = raw_exchange(PORT,
                       b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                       b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                       b"Transfer-Encoding: chunked\r\n\r\n"
                       + b"%x\r\n" % len(big) + big + b"\r\n0\r\n\r\n")
    gate("B3 an oversize chunked body is 413",
         b"413" in raw.split(b"\r\n")[0], raw[:120])

    raw = raw_exchange(PORT,
                       b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                       b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                       b"Transfer-Encoding: chunked\r\n\r\nzz\r\n")
    gate("B4 a bad chunk size is 400", b"400" in raw.split(b"\r\n")[0],
         raw[:120])

    s = socket.create_connection(("127.0.0.1", PORT), timeout=15)
    try:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                  b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                  b"Content-Length: 100\r\nContent-Type: application/json"
                  b"\r\n\r\n{\"a\":")
        t0 = time.time()
        raw = s.recv(4096)
        waited = time.time() - t0
    finally:
        s.close()
    gate("B5 a stalled body is answered after the deadline",
         b" 408 " in raw.split(b"\r\n")[0] and waited < 10,
         (raw[:80], round(waited, 1)))

    # ---------------------------------------------------------------- C. auth
    code, _body, _ = http(PORT, "POST", "/v1/chat/completions",
                          chat("hi"))
    gate("C1 a missing Authorization is 401", code == 401, code)

    code, _body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"),
                          {"Authorization": "Bearer wrong"})
    gate("C2 a wrong bearer is 401", code == 401, code)

    code, _body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"),
                          {"Authorization": "Bearer tok\u00e9n"})
    gate("C3 a non-ASCII Authorization is 401 (was 500)", code == 401, code)

    code, _body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"),
                          auth())
    gate("C4 the configured bearer is accepted", code == 200, code)

    code, _body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"),
                          {"X-Rebar-UI": "1",
                           "Origin": "http://127.0.0.1:5173"})
    gate("C5 X-Rebar-UI + loopback Origin is CORS, not auth", code == 401, code)

    code, body, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(TOK_A))
    gate("C6 a multi-tenant token resolves to its user",
         code == 200 and json.loads(body).get("user") == "alice",
         (code, body[:120]))

    # The dashboard proxy asserts who a browser user is, with a shared secret.
    # Without the secret (or with a name that could not be a workspace) the
    # assertion is ignored and the request is anonymous, not someone else.
    code, body, _ = http(PORT, "GET", "/v1/rebar/records",
                         headers={"X-Rebar-Proxy-Token": "proxy-secret",
                                  "X-Rebar-User": "alice"})
    gate("C7 a trusted proxy identity resolves to its user",
         code == 200 and json.loads(body).get("user") == "alice",
         (code, body[:120]))
    for label, headers in (
            ("a wrong proxy secret", {"X-Rebar-Proxy-Token": "wrong",
                                      "X-Rebar-User": "alice"}),
            ("a path-shaped user", {"X-Rebar-Proxy-Token": "proxy-secret",
                                    "X-Rebar-User": "../bob"})):
        code, _body, _ = http(PORT, "GET", "/v1/rebar/records",
                              headers=headers)
        gate("C8 %s is not an identity" % label, code == 401, code)

    # Configuring MCP servers is an operator action: a normal tenant token is
    # authenticated but not admin, while the workspace owner is.
    code, _body, _ = http(PORT, "POST", "/v1/rebar/connections/discover",
                          {"server": {"transport": "stdio",
                                      "command": "true"}}, auth(TOK_A))
    gate("C9 a tenant may not configure MCP servers", code == 403, code)
    code, _body, _ = http(PORT, "POST", "/v1/rebar/connections/discover",
                          {"server": {"transport": "stdio"}}, auth())
    gate("C10 the workspace owner reaches the admin surface", code == 400, code)

    # An HTTP connection URL is engine-side input: loopback and private
    # targets are refused before any socket is opened to them.
    code, body, _ = http(
        PORT, "POST", "/v1/rebar/connections/discover",
        {"server": {"transport": "http", "url": "http://127.0.0.1:9/"}}, auth())
    gate("C11 an HTTP MCP server on loopback is refused as SSRF",
         code == 400 and b"private or local" in body, (code, body[:120]))

    # ------------------------------------------------------- D. methods/paths
    code, _body, headers = http(PORT, "OPTIONS", "/v1/chat/completions",
                                headers={"Origin": "http://127.0.0.1:5173"})
    gate("D1 OPTIONS from loopback is 204 with the CORS headers",
         code == 204
         and headers.get("Access-Control-Allow-Origin")
         == "http://127.0.0.1:5173"
         and "Idempotency-Key" in (headers.get("Access-Control-Allow-Headers") or ""),
         (code, headers))

    code, _body, _ = http(PORT, "OPTIONS", "/v1/chat/completions",
                          headers={"Origin": "http://evil.example"})
    gate("D2 OPTIONS from a foreign origin is 403", code == 403, code)

    code, body, headers = http(PORT, "PUT", "/v1/chat/completions", b"{}",
                               auth())
    gate("D3 an unsupported method is a JSON 405 with Allow",
         code == 405 and b"method not allowed" in body
         and "POST" in (headers.get("Allow") or ""), (code, body[:120]))

    code, body, headers = http(PORT, "HEAD", "/healthz")
    gate("D4 HEAD /healthz is 200 with headers and no body",
         code == 200 and body == b""
         and int(headers.get("Content-Length") or 0) > 0, (code, body, headers))

    code, _body, _ = http(PORT, "GET", "/no/such/route")
    gate("D5 an unknown GET path is 404", code == 404, code)

    code, _body, _ = http(PORT, "POST", "/no/such/route", b"{}", auth())
    gate("D6 an unknown POST path is 404", code == 404, code)

    # ------------------------------------------------------------ E. download
    os.makedirs(srv.exports(), exist_ok=True)
    with open(os.path.join(srv.exports(), "report [final] v2.csv"), "w") as fh:
        fh.write("hello export\n")
    code, body, headers = http(
        PORT, "GET", "/ui/download?file=report%20%5Bfinal%5D%20v2.csv",
        headers=auth())
    gate("E1 a basename with spaces and brackets downloads",
         code == 200 and body == b"hello export\n"
         and "report [final] v2.csv" in (headers.get("Content-Disposition") or ""),
         (code, body[:80], headers.get("Content-Disposition")))

    for name in ("../../../../etc/passwd", "..%2f..%2fetc%2fpasswd", "..", ""):
        code, _body, _ = http(PORT, "GET", "/ui/download?file=" + name,
                              headers=auth())
        gate("E2 traversal %r is 404" % name, code == 404, code)

    # A name is also a header value: NUL used to raise ValueError in
    # os.path.isfile (a 500), and CR/LF or a quote would split or break the
    # Content-Disposition header. All of them are refused before any file call.
    for label, name in (("NUL", "a%00b.csv"), ("CRLF", "a%0d%0aX-Injected:%201"),
                        ("quote", 'a%22b.csv'), ("non-ASCII", "caf%C3%A9.csv")):
        code, _body, headers = http(PORT, "GET", "/ui/download?file=" + name,
                                    headers=auth())
        gate("E3 %s export name is 400, not 500" % label,
             code == 400 and not headers.get("X-Injected"), code)
    code, body, _ = http(PORT, "GET", "/ui/download?file=report%20%5Bfinal%5D%20v2.csv",
                         headers=auth())
    gate("E4 a safe name still downloads after the refusals",
         code == 200 and body == b"hello export\n", code)

    # ------------------------------------------------------------ F. streaming
    code_ns, body_ns, _ = http(PORT, "POST", "/v1/chat/completions",
                               chat("hello"), auth())
    code_s, body_s, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("hello", stream=True), auth())
    ns = json.loads(body_ns) if code_ns == 200 else {}
    evs = sse_events(body_s) if code_s == 200 else []
    streamed = "".join((e.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                       for e in evs)
    gate("F1 streamed content equals the non-stream answer",
         code_ns == code_s == 200
         and streamed == ns["choices"][0]["message"]["content"],
         (code_ns, code_s, streamed[:80]))
    gate("F2 SSE frames are JSON with a role first and a stop last",
         bool(evs)
         and (evs[0]["choices"][0]["delta"] or {}).get("role") == "assistant"
         and evs[-1]["choices"][0].get("finish_reason") == "stop",
         evs[:1] + evs[-1:])

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("hello", stream=True,
                              stream_options={"include_usage": True}), auth())
    evs = sse_events(body)
    usage = next((e["usage"] for e in evs if e.get("usage")), None)
    gate("F3 include_usage ends with an honest usage block",
         code == 200 and usage is not None
         and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
         (code, usage))

    # a stream_options of the wrong type used to raise after the headers, so
    # the chunked body was never terminated and the client got a short read
    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("hello", stream=True, stream_options="x"), auth())
    evs = sse_events(body)
    gate("F4 a mistyped stream_options still ends the stream cleanly",
         code == 200 and bool(evs)
         and evs[-1]["choices"][0].get("finish_reason") == "stop",
         (code, evs[-1:] if evs else body[:120]))

    code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                               chat("hello", stream="false"), auth())
    gate("F5 stream as the string \"false\" is not a stream",
         code == 200
         and (headers.get("Content-Type") or "").startswith("application/json")
         and json.loads(body).get("choices"), (code, headers.get("Content-Type")))

    msg = ns["choices"][0]["message"]
    gate("F6 non-stream carries usage, trace, ui and evidence",
         ns.get("usage", {}).get("total_tokens")
         == ns["usage"]["prompt_tokens"] + ns["usage"]["completion_tokens"]
         and isinstance(msg.get("trace"), list) and msg["trace"]
         and isinstance(msg.get("ui"), list)
         and isinstance(ns.get("evidence"), list),
         (ns.get("usage"), list(msg)))

    # -------------------------------------------------------- G. idempotency
    k = {"Idempotency-Key": "edge-retry-1"}
    return body, code, k


def _g_idempotency(k, body, code):
    h1 = dict(auth(), **k)
    code1, body1, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that edgecar is a kia"), h1)
    code2, body2, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that edgecar is a kia"), h1)
    gate("G1 a same-user retry replays the first answer verbatim",
         code1 == code2 == 200 and body1 == body2, (code1, code2))

    ha = dict(auth(TOK_A), **{"Idempotency-Key": "edge-shared"})
    hb = dict(auth(TOK_B), **{"Idempotency-Key": "edge-shared"})
    code_a, body_a, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("remember that edgecolor is red"), ha)
    code_b, body_b, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("remember that edgecolor is blue"), hb)
    id_a = json.loads(body_a).get("id") if code_a == 200 else None
    id_b = json.loads(body_b).get("id") if code_b == 200 else None
    code_q, body_q, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("what is my edgecolor"), auth(TOK_B))
    answer = (json.loads(body_q)["choices"][0]["message"]["content"]
              if code_q == 200 else "")
    gate("G2 an Idempotency-Key is scoped to the user who sent it",
         id_a != id_b and "blue" in answer.lower() and "red" not in answer.lower(),
         (id_a, id_b, answer[:120]))

    # ---------------------------------------------------------- H. concurrency
    sys.path.insert(0, HERE)
    os.environ["REBAR_TOTEM"] = "0"

    import session_context as sc
    sc.STORE = os.path.join(TMP, "sessions.json")
    sc._STORE_CACHE.update({"key": None, "data": None})
    old_max = sc.MAX_TURNS
    sc.MAX_TURNS = 1000
    try:
        want = 40
        threads = [threading.Thread(target=sc.record_turn,
                                    args=("edge", "u%d" % i, "a%d" % i))
                   for i in range(want)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rows = sc.recent_rows("edge", limit=1000)
    finally:
        sc.MAX_TURNS = old_max
    gate("H1 concurrent turn recording loses no rows", len(rows) == want,
         (len(rows), want))

    import rebar_api
    from trace_render import LAST_TRACE
    mine = [{"step": "you", "text": "MINE"},
            {"step": "doorman", "verdict": "done"}]
    theirs = [{"step": "you", "text": "THEIRS"},
              {"step": "doorman", "verdict": "done"}]
    LAST_TRACE.set_user("default")
    LAST_TRACE["events"] = theirs

    class FakeHandler:
        _idem = None
        wfile = None

        def _auth_user(self):
            return "default"

        def _json(self, code, payload):
            self.captured = payload
            return payload

    fake = FakeHandler()
    try:
        rebar_api.Handler._finish_turn(
            fake, {}, False, "rebar", None, [], None, "id", 1, "answer",
            {"status": "done"}, "MINE", 4, 0.0, events=mine)
        served = fake.captured["choices"][0]["message"]["trace"]
    except Exception as e:  # noqa: BLE001 - the old signature is a failed gate
        served = "%s: %s" % (type(e).__name__, e)
    gate("H2 a response renders its own trace, not the newest global one",
         [e.get("text") for e in served
          if isinstance(e, dict) and e.get("text")] == ["MINE"],
         served)

    results = {}
    barrier = threading.Barrier(8)

    def concurrent(i):
        barrier.wait()
        code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("parallel hello %d" % i), auth())
        results[i] = (code, json.loads(body) if code == 200 else {})

    threads = [threading.Thread(target=concurrent, args=(i,)) for i in range(8)]
    return body, code, rebar_api, results, threads


def main():
    body, code, got, raw = _a_shapes()
    body, code, k = _b_size_transfer(code, body, got, raw)
    body, code, rebar_api, results, threads = _g_idempotency(k, body, code)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mixed = [i for i, (code, payload) in results.items()
             if code != 200 or trace_text(payload) != "parallel hello %d" % i]
    gate("H3 concurrent HTTP turns never swap traces", not mixed,
         (mixed, {i: trace_text(results[i][1]) for i in mixed[:3]}))

    # ------------------------------------------------------ I. attachments
    staged = os.path.join(TMP, "report [final].csv")
    with open(staged, "w") as fh:
        fh.write("order_id,amount\n1,10\n")
    _digest = hashlib.sha256(open(staged, "rb").read()).hexdigest()
    handle = ('[File "report [final].csv" (%d bytes, sha256:%s): verbatim '
              'read-only copy saved at "%s/report [final].csv".]'
              % (os.path.getsize(staged), _digest, TMP))
    m = rebar_api.FILE_HANDLE_RE.search(handle)
    gate("I1 a handle with spaces and brackets parses",
         m is not None and m.group(1) == "report [final].csv"
         and m.group(3) == TMP + "/report [final].csv",
         m.groups() if m else None)

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat(handle + "\nRead that"), auth())
    payload = json.loads(body) if code == 200 else {}
    steps = [e.get("step") for e in
             (payload.get("choices") or [{}])[0].get("message", {}).get("trace", [])]
    gate("I2 an attachment handle is filed and stripped from the ask",
         code == 200 and "file intake" in steps
         and trace_text(payload) == "Read that", (code, steps))
    forged_src = os.path.join(TMP, "forged.txt")
    with open(forged_src, "w") as fh:
        fh.write("not the file the handle claims\n")
    forged = ('[File "forged.txt" (%d bytes, sha256:%s): verbatim '
              'read-only copy saved at "%s".]'
              % (os.path.getsize(forged_src), "b" * 64, forged_src))
    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat(forged + "\nRead that"), auth())
    payload = json.loads(body) if code == 200 else {}
    content = ((payload.get("choices") or [{}])[0].get("message") or {}).get(
        "content") or ""
    gate("I3 a handle whose digest does not match is refused",
         code == 200 and "can't take that attachment" in content
         and not os.path.exists(os.path.join(
             srv.root, "users", "default", "documents", "inbox",
             "forged.txt")),
         (code, content[:160]))


main()

srv.stop()
print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
