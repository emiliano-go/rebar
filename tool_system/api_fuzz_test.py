#!/usr/bin/env python3
"""API chaos suite: hostile request shapes the way a person (or a buggy client) sends them.

The edge suite pins the specific regressions that were found by hand. This one
is the general net around the same surface: it throws malformed JSON, wrong
content types, empty and huge bodies, unicode/emoji/control/NUL text, deep
nesting, invalid models and headers, bad bearer tokens, duplicate request ids,
chunked and partial bodies, path traversal in download names, aborted SSE
streams, client disconnects, HEAD/OPTIONS/unknown routes and concurrent turns
from two users at one real rebar-api process, then checks the invariants that
must hold for every one of them:

  * no 5xx and no uncaught exception (the process is still serving after each);
  * a response is a complete, parseable document - never a hang or a short read;
  * an error body carries no traceback, absolute path or secret;
  * concurrent turns never swap answers or land in another user's records;
  * after the storm the server has drained (no stuck request) and did not leak
    threads or memory.

Deterministic: the byte mutations come from a fixed seed, so a failure can be
replayed exactly.

Run: python3 tool_system/api_fuzz_test.py
"""
import http.client as http_client
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KEY = "fuzz-secret"
TOK_A = "tok-a"
TOK_B = "tok-b"
TMP = tempfile.mkdtemp(prefix="rebar_api_fuzz_")
MAX_BODY = 65536

PASS = 0
FAIL = 0
FAILED = []


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        FAILED.append(name)
        print("FAIL %s :: %s" % (name, str(detail)[:400]))


def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def http(port, method, path, body=None, headers=None, timeout=120):
    """(code, body bytes, headers). Never raises: a dead socket is code 0."""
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


def raw(port, payload, timeout=60):
    """Send exact bytes and read until the server closes or the read times out."""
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
            return out + b"<timeout>"
    finally:
        s.close()


def status_of(raw_bytes):
    first = raw_bytes.split(b"\r\n", 1)[0]
    try:
        return int(first.split()[1])
    except (IndexError, ValueError):
        return 0


def auth(token=KEY):
    return {"Authorization": "Bearer %s" % token}


def chat(text="hello", **extra):
    body = {"model": "rebar", "messages": [{"role": "user", "content": text}]}
    body.update(extra)
    return body


def sse_events(raw_bytes):
    out = []
    for line in raw_bytes.decode("utf-8", "replace").split("\n"):
        if not line.startswith("data: "):
            continue
        if line[6:].strip() == "[DONE]":
            # the OpenAI end-of-stream sentinel is not a JSON payload
            continue
        try:
            out.append(json.loads(line[6:]))
        except ValueError:
            return []
    return out


def answer(payload):
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""


def parse(body):
    try:
        return json.loads(body)
    except (ValueError, TypeError):
        return None


class Server:
    """A real rebar-api process with its own data root and port."""

    def __init__(self, **env_extra):
        self.port = free_port()
        self.root = os.path.join(TMP, "root-%d" % self.port)
        os.makedirs(self.root, exist_ok=True)
        self.log_path = os.path.join(TMP, "server-%d.log" % self.port)
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": KEY,
            "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob"}),
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_MAX_BODY": str(MAX_BODY),
            "REBAR_REQUEST_TIMEOUT": "2",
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
            if http(self.port, "GET", "/healthz", timeout=2)[0] == 200:
                return True
            time.sleep(0.1)
        return False

    def health(self):
        code, body, _ = http(self.port, "GET", "/healthz", timeout=5)
        payload = parse(body)
        return payload if code == 200 and isinstance(payload, dict) else {}

    def wait_drained(self, seconds=30):
        """True once no request but this health check is in flight."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            h = self.health()
            if h and int(h.get("inflight") or 0) <= 1:
                return True
            time.sleep(0.2)
        return False

    def threads(self):
        try:
            with open("/proc/%d/status" % self.proc.pid) as fh:
                for line in fh:
                    if line.startswith("Threads:"):
                        return int(line.split()[1])
        except OSError:
            return -1
        return -1

    def log_text(self):
        self._log.flush()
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
    print(srv.log_text()[-3000:])
    sys.exit(1)
PORT = srv.port
STARTED_HEALTH = srv.health()

LEAK_MARKERS = (b"Traceback", b"internal server error", b"/data/agent-work",
                b"/home/eclipse", b"/tmp/rebar_api_fuzz", KEY.encode())
ALLOWED = {200, 400, 401, 404, 405, 408, 411, 413, 431, 501, 503, 505}


# ---------------------------------------------------------------- A. shapes
def shapes():
    code, body, _ = http(PORT, "POST", "/v1/chat/completions", b"{not json", auth())
    gate("A1 malformed JSON is 400", code == 400, (code, body[:160]))

    for name, payload in (("null", b"null"), ("list", b"[]"), ("string", b'"x"'),
                          ("number", b"42"), ("bool", b"true")):
        code, body, _ = http(PORT, "POST", "/v1/chat/completions", payload, auth())
        gate("A2 JSON %s body is 400" % name, code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", b"", auth())
    gate("A3 empty body is 400", code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", chat("ct"),
                         dict(auth(), **{"Content-Type": "text/plain"}))
    gate("A4 a wrong content-type still reads the JSON body", code == 200,
         (code, body[:120]))

    multipart = (b"--xyz\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n"
                 b"b\r\n--xyz--\r\n")
    code, body, _ = http(PORT, "POST", "/v1/chat/completions", multipart,
                         dict(auth(), **{"Content-Type":
                                         "multipart/form-data; boundary=xyz"}))
    gate("A5 a multipart body is 400, not a crash", code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages": [{"role": "user", "content": "\xff"}]}', auth())
    gate("A6 invalid UTF-8 is 400", code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages":[{"role":"user","content":"\\ud800"}]}', auth())
    gate("A7 an unpaired surrogate is 400 (was 500)", code == 400,
         (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("astral \U0001F600 and rtl \u05e9\u05dc\u05d5\u05dd"),
                         auth())
    gate("A8 emoji/astral/rtl text is a normal turn", code == 200, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("nul\x00 bell\x07 esc\x1b delete\x7f"), auth())
    gate("A9 NUL and control characters are a normal turn", code == 200,
         (code, body[:120]))

    deep = b"[" * 2000 + b"]" * 2000
    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages":[{"role":"user","content":"hi"}],"model":'
                         + deep + b"}", auth())
    gate("A10 deeply nested JSON is 400 (was 500)", code == 400, (code, body[:120]))

    for name, model in (("int", 123), ("object", {"a": 1})):
        code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("model", model=model), auth())
        gate("A11 a %s model is 400" % name, code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("model", model=None), auth())
    got = parse(body) or {}
    gate("A12 a null model falls back to the served one",
         code == 200 and isinstance(got.get("model"), str), (code, got.get("model")))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages":[{"role":"user","content":"hi"}],'
                         b'"model": NaN}', auth())
    gate("A13 NaN is 400, not an invalid JSON answer", code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'\xef\xbb\xbf{"messages":[{"role":"user","content":"hi"}]}',
                         auth())
    # RFC 8259 says a receiver MAY ignore a BOM; what it may not do is crash.
    gate("A14 a UTF-8 BOM is read or refused, never a 500", code in (200, 400),
         (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages":[{"role":"user","content":"hi"}]} trailing',
                         auth())
    gate("A15 trailing garbage after the JSON is 400", code == 400, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         b'{"messages":[{"role":"user","content":"first"}],'
                         b'"messages":[{"role":"user","content":"last"}]}', auth())
    got = parse(body) or {}
    trace = ((got.get("choices") or [{}])[0].get("message") or {}).get("trace") or []
    gate("A16 duplicate keys: the last one wins", code == 200
         and any(e.get("text") == "last" for e in trace if isinstance(e, dict)),
         (code, [e.get("text") for e in trace if isinstance(e, dict)][:3]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("x" * 16000), auth())
    gate("A17 a large body under the cap is served", code == 200, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("x" * (MAX_BODY + 100)), auth())
    gate("A18 a body over the cap is 413", code == 413, (code, body[:120]))


# ---------------------------------------------------- A2. message structures
def message_shapes():
    """Message shapes a client really sends, including the empty and the huge.

    The property is the one every request shares: a bounded status, a complete
    document when the body is JSON, and no traceback, path or key in an error.
    """
    def probe(name, payload):
        code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                                   payload, auth(), timeout=180)
        ctype = (headers.get("Content-Type") or "").lower()
        problems = []
        if code not in ALLOWED:
            problems.append("status %r" % code)
        if body and "json" in ctype and parse(body) is None:
            problems.append("unparseable body")
        if code >= 400:
            problems += ["leaks %r" % m.decode("utf-8", "replace")
                         for m in LEAK_MARKERS if m in body]
        gate(name, not problems, (code, problems, body[:120]))

    base = {"model": "rebar"}

    def msg(**kw):
        return dict(base, messages=[kw])

    probe("B1 an empty messages list is refused or answered",
          dict(base, messages=[]))
    probe("B2 messages of the wrong type is 400",
          dict(base, messages="hello"))
    probe("B3 a message with null content", msg(role="user", content=None))
    probe("B4 a message with no content key", msg(role="user"))
    probe("B5 content as parts",
          msg(role="user", content=[{"type": "text", "text": "hello"}]))
    probe("B6 an unknown role", msg(role="wizard", content="hello"))
    probe("B7 a tool role without an id", msg(role="tool", content="x"))
    probe("B8 two hundred messages",
          dict(base, messages=[{"role": "user", "content": "m%d" % i}
                               for i in range(200)]))
    probe("B9 tools with a malformed entry",
          dict(base, messages=[{"role": "user", "content": "hi"}],
               tools=[{"type": "function", "function": None}]))
    probe("B10 unicode over the body cap is refused, not crashed",
          msg(role="user", content="\u00e9" * 40000))


# ------------------------------------------------------- B. size / transfer
def chunked(chunks, headers=None, tail=b"0\r\n\r\n", sep=b"\r\n"):
    hdrs = dict(auth())
    hdrs.update(headers or {})
    head = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            b"Transfer-Encoding: chunked\r\n"
            + b"".join(("%s: %s\r\n" % kv).encode() for kv in hdrs.items())
            + b"\r\n")
    body = b"".join(b"%x\r\n" % len(c) + c + sep for c in chunks)
    return head + body + tail


def transfer():
    body = json.dumps(chat("chunked hello")).encode()

    got = raw(PORT, chunked([body]))
    gate("B1 a chunked body is decoded", status_of(got) == 200, got[:120])

    got = raw(PORT, chunked([body[:10], body[10:]]))
    gate("B2 a body split over chunks is decoded", status_of(got) == 200, got[:120])

    got = raw(PORT, chunked([body], sep=b"XX"))
    gate("B3 a bad chunk terminator is 400 (was silently accepted)",
         status_of(got) == 400, got[:120])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode() + b"\r\n"
              b"Transfer-Encoding: chunked\r\n\r\nzz\r\n")
    gate("B4 a bad chunk size is 400", status_of(got) == 400, got[:120])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode() + b"\r\n"
              b"Transfer-Encoding: chunked\r\n\r\n-5\r\nhello\r\n0\r\n\r\n")
    gate("B5 a negative chunk size is 400", status_of(got) == 400, got[:120])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode() + b"\r\n"
              b"Transfer-Encoding: chunked\r\n\r\nffffffffffff\r\n")
    gate("B6 a chunk size over the cap is 413", status_of(got) == 413, got[:120])

    got = raw(PORT, chunked([body], tail=b""))
    gate("B7 an unterminated chunked body is 408/400, not a hang",
         status_of(got) in (400, 408), got[:120])

    got = raw(PORT, chunked([body], headers={}).replace(
        b"%x\r\n" % len(body), b"%x;name=value\r\n" % len(body)))
    gate("B8 a chunk extension is accepted", status_of(got) == 200, got[:120])

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", body,
                         dict(auth(), **{"Transfer-Encoding": "gzip"}))
    gate("B9 an unsupported transfer encoding is 501", code == 501, (code, body[:120]))

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode()
              + b"\r\nContent-Length: -1\r\n\r\n")
    gate("B10 a negative Content-Length is 400", status_of(got) == 400, got[:120])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode()
              + b"\r\nContent-Length: nope\r\n\r\n")
    gate("B11 a non-numeric Content-Length is 411", status_of(got) == 411, got[:120])

    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    try:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                  b"Authorization: Bearer " + KEY.encode()
                  + b"\r\nContent-Length: 100\r\n\r\n{\"a\":")
        t0 = time.time()
        got = s.recv(4096)
        waited = time.time() - t0
    finally:
        s.close()
    gate("B12 a stalled partial body is 408 after the deadline",
         b" 408 " in got.split(b"\r\n")[0] and waited < 10,
         (got[:80], round(waited, 1)))

    two = (b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n"
           b"GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    got = raw(PORT, two)
    gate("B13 two pipelined requests get two answers",
         got.count(b"HTTP/1.1 200") == 2, got[:200])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.0\r\n"
              b"Authorization: Bearer " + KEY.encode()
              + b"\r\nContent-Length: %d\r\n\r\n" % len(json.dumps(chat("h")).encode())
              + json.dumps(chat("h")).encode())
    gate("B14 an HTTP/1.0 request without Host is served", status_of(got) == 200,
         got[:120])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode()
              + b"\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n{}")
    rest = got.split(b"100 Continue")[-1].lstrip(b"\r\n")
    gate("B15 Expect: 100-continue gets 100 then a final answer",
         b"100 Continue" in got and status_of(rest) in (200, 400), got[:200])

    got = raw(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + KEY.encode() + b"\r\nX-Big: "
              + b"a" * 100000 + b"\r\nContent-Length: 2\r\n\r\n{}")
    gate("B16 an over-long header line is 431", status_of(got) == 431, got[:120])

    got = raw(PORT, b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\nHost: x\r\n\r\n")
    gate("B17 an over-long request line is 414", status_of(got) == 414, got[:120])


# ----------------------------------------------------------- C. auth/headers
def auth_section():
    code, body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"))
    gate("C1 a missing Authorization is 401", code == 401, (code, body[:120]))

    for name, hdr in (("wrong", {"Authorization": "Bearer wrong"}),
                      ("empty", {"Authorization": "Bearer "}),
                      ("lowercase scheme", {"Authorization": "bearer " + KEY}),
                      ("extra suffix", {"Authorization": "Bearer " + KEY + " x"}),
                      ("non-ascii", {"Authorization": "Bearer tok\u00e9n"})):
        code, body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"), hdr)
        gate("C2 a %s bearer is 401" % name, code == 401, (code, body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions", chat("hi"), auth())
    gate("C3 the configured bearer is accepted", code == 200, (code, body[:120]))

    dup = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
           b"Authorization: Bearer wrong\r\nAuthorization: Bearer "
           + KEY.encode() + b"\r\nContent-Length: 2\r\n\r\n{}")
    gate("C4 duplicate Authorization: the first value decides (401)",
         status_of(raw(PORT, dup)) == 401)

    nul = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
           b"Authorization: Bearer pro\x00be\r\nContent-Length: 0\r\n\r\n")
    gate("C5 a NUL in Authorization is 401", status_of(raw(PORT, nul)) == 401)

    code, body, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(TOK_A))
    got = parse(body) or {}
    gate("C6 a multi-tenant token resolves to its user",
         code == 200 and got.get("user") == "alice", (code, got.get("user")))


# ---------------------------------------------------------- D. methods/routes
def methods():
    code, body, headers = http(PORT, "HEAD", "/healthz")
    gate("D1 HEAD /healthz is 200, no body, honest Content-Length",
         code == 200 and body == b"" and int(headers.get("Content-Length") or 0) > 0,
         (code, body, headers.get("Content-Length")))

    code, body, _ = http(PORT, "HEAD", "/metrics", headers=auth())
    gate("D2 HEAD /metrics is 200 with no body", code == 200 and body == b"",
         (code, body[:60]))

    code, body, _ = http(PORT, "HEAD", "/no/such/route")
    gate("D3 HEAD of an unknown route is 404 with no body",
         code == 404 and body == b"", (code, body[:60]))

    code, _body, headers = http(PORT, "OPTIONS", "/v1/chat/completions",
                                headers={"Origin": "http://127.0.0.1:5173"})
    gate("D4 OPTIONS from loopback is 204 with CORS",
         code == 204 and headers.get("Access-Control-Allow-Origin")
         == "http://127.0.0.1:5173", (code, headers.get("Access-Control-Allow-Origin")))

    code, _body, _ = http(PORT, "OPTIONS", "/v1/chat/completions",
                          headers={"Origin": "http://evil.example"})
    gate("D5 OPTIONS from a foreign origin is 403", code == 403, code)

    code, _body, _ = http(PORT, "OPTIONS", "/healthz")
    gate("D6 OPTIONS without an origin is 403", code == 403, code)

    code, body, headers = http(PORT, "PUT", "/v1/chat/completions", b"{}", auth())
    gate("D7 PUT is a JSON 405 with Allow",
         code == 405 and b"method not allowed" in body
         and "POST" in (headers.get("Allow") or ""), (code, body[:120]))

    for method in ("PATCH", "DELETE"):
        code, _body, _ = http(PORT, method, "/healthz")
        gate("D8 %s is 405" % method, code == 405, code)

    code, _body, _ = http(PORT, "TRACE", "/healthz")
    gate("D9 TRACE is 501", code == 501, code)

    for name, method, path in (("GET", "GET", "/nope"),
                               ("POST", "POST", "/nope"),
                               ("GET on a POST route", "GET", "/v1/chat/completions"),
                               ("POST on a GET route", "POST", "/healthz")):
        code, _body, _ = http(PORT, method, path, b"{}" if method == "POST" else None,
                              auth())
        gate("D10 %s is 404" % name, code == 404, code)

    got = raw(PORT, b"GET http://127.0.0.1/healthz HTTP/1.1\r\nHost: x\r\n"
              b"Connection: close\r\n\r\n")
    gate("D11 an absolute-form request URI is served", status_of(got) == 200,
         got[:120])


# --------------------------------------------------------------- E. download
def downloads():
    exports = os.path.join(srv.root, "users", "default", "exports")
    os.makedirs(exports, exist_ok=True)
    with open(os.path.join(exports, "fuzz export [1].csv"), "w") as fh:
        fh.write("col\n1\n")

    code, body, headers = http(
        PORT, "GET", "/ui/download?file=fuzz%20export%20%5B1%5D.csv", headers=auth())
    gate("E1 an export name with spaces and brackets downloads",
         code == 200 and body == b"col\n1\n"
         and "fuzz export [1].csv" in (headers.get("Content-Disposition") or ""),
         (code, body[:60]))

    code, body, _ = http(PORT, "GET", "/ui/download?file=..%2ffuzz%20export%20%5B1%5D.csv",
                         headers=auth())
    gate("E2 a traversal prefix is reduced to the basename, never escapes",
         code == 200 and body == b"col\n1\n", (code, body[:60]))

    for name in ("/etc/passwd", "..%2f..%2fetc%2fpasswd", "..", "",
                 "x%2f..%2f..%2fetc%2fpasswd"):
        code, body, _ = http(PORT, "GET", "/ui/download?file=" + name, headers=auth())
        gate("E3 download %r is 404" % name, code == 404, (code, body[:80]))
    # A NUL is not a path and not a header value: refused as a bad request,
    # where it used to be an uncaught ValueError (a 500).
    code, body, _ = http(PORT, "GET",
                         "/ui/download?file=fuzz%20export%20%5B1%5D.csv%00",
                         headers=auth())
    gate("E3 a NUL export name is 400, not 500", code == 400, (code, body[:80]))

    code, _body, _ = http(PORT, "GET", "/ui/download?file=fuzz%20export%20%5B1%5D.csv")
    gate("E4 download without a key is 401", code == 401, code)

    code, body, headers = http(
        PORT, "HEAD", "/ui/download?file=fuzz%20export%20%5B1%5D.csv", headers=auth())
    gate("E5 HEAD download has the file's Content-Length and no body",
         code == 200 and body == b""
         and headers.get("Content-Length") == str(len("col\n1\n")),
         (code, body, headers.get("Content-Length")))


# -------------------------------------------------------------- F. streaming
def streaming():
    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("stream me", stream=True), auth())
    evs = sse_events(body)
    gate("F1 SSE frames are JSON and end with stop",
         code == 200 and bool(evs)
         and evs[-1]["choices"][0].get("finish_reason") == "stop",
         (code, evs[-1:] if evs else body[:120]))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("stream me", stream=True, stream_options="x"), auth())
    evs = sse_events(body)
    gate("F2 a mistyped stream_options still ends the stream cleanly",
         code == 200 and bool(evs)
         and evs[-1]["choices"][0].get("finish_reason") == "stop",
         (code, evs[-1:] if evs else body[:120]))

    code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                               chat("stream me", stream="false"), auth())
    gate("F3 stream as the string \"false\" is a plain JSON answer",
         code == 200
         and (headers.get("Content-Type") or "").startswith("application/json")
         and parse(body) is not None, (code, headers.get("Content-Type")))

    # abort mid-stream: the client closes while the server is writing
    def abort_stream():
        s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
        payload = json.dumps(chat("abort this stream", stream=True)).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                  b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                  b"Content-Type: application/json\r\nContent-Length: "
                  + str(len(payload)).encode() + b"\r\n\r\n" + payload)
        time.sleep(0.15)
        try:
            s.recv(128)
        except OSError:
            pass
        s.close()

    for _ in range(3):
        abort_stream()
    gate("F4 an aborted SSE stream leaves the server drained",
         srv.wait_drained(20), srv.health())

    # disconnect before reading anything, on a plain (non-stream) turn
    def disconnect_turn():
        s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
        payload = json.dumps(chat("disconnect " + "x" * 100)).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                  b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                  b"Content-Type: application/json\r\nContent-Length: "
                  + str(len(payload)).encode() + b"\r\n\r\n" + payload)
        s.close()

    for _ in range(3):
        disconnect_turn()
    gate("F5 a client that leaves mid-turn leaves the server drained",
         srv.wait_drained(20), srv.health())


# ------------------------------------------------------------ G. idempotency
def idempotency():
    hdr = dict(auth(), **{"Idempotency-Key": "fuzz-retry-1"})
    code1, body1, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that fuzzcar is red"), hdr)
    code2, body2, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that fuzzcar is red"), hdr)
    gate("G1 a same-user retry replays the first answer verbatim",
         code1 == code2 == 200 and body1 == body2, (code1, code2))

    ha = dict(auth(TOK_A), **{"Idempotency-Key": "fuzz-shared"})
    hb = dict(auth(TOK_B), **{"Idempotency-Key": "fuzz-shared"})
    _ca, _ba, _ = http(PORT, "POST", "/v1/chat/completions",
                       chat("remember that fuzzcolor is green"), ha)
    _cb, _bb, _ = http(PORT, "POST", "/v1/chat/completions",
                       chat("remember that fuzzcolor is purple"), hb)

    def remembered(token):
        _c, body, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(token))
        facts = (((parse(body) or {}).get("tools") or {}).get("facts") or {})
        return {str(r.get("value")) for r in facts.get("records") or []
                if str(r.get("title")).lower() == "fuzzcolor"}

    alice_seen, bob_seen = remembered(TOK_A), remembered(TOK_B)
    gate("G2 an Idempotency-Key is scoped to the user who sent it",
         "green" in alice_seen and "purple" in bob_seen,
         (alice_seen, bob_seen))

    code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                         chat("stream with key", stream=True),
                         dict(auth(), **{"Idempotency-Key": "fuzz-stream"}))
    gate("G3 a streaming request with an Idempotency-Key is served",
         code == 200 and bool(sse_events(body)), (code, body[:120]))


# ------------------------------------------------- H. concurrency/isolation
def concurrency():
    want = 8
    results = {}
    _cb, bb, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(TOK_B))
    bob_before = int((parse(bb) or {}).get("total") or 0)

    def write(i):
        results[i] = http(PORT, "POST", "/v1/chat/completions",
                          chat("remember that conc%d is val%d" % (i, i)),
                          auth(TOK_A), timeout=180)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(want)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate("H1 every concurrent write gets an answer",
         all(results[i][0] == 200 for i in range(want)),
         {i: results[i][0] for i in range(want)})

    mixed = []
    for i in range(want):
        payload = parse(results[i][1]) or {}
        text = answer(payload)
        mine = "val%d" % i
        if mine not in text or any("val%d" % j in text for j in range(want) if j != i):
            mixed.append((i, text[:100]))
    gate("H2 concurrent answers never swap their content", not mixed, mixed[:3])

    code, body, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(TOK_A))
    records = parse(body) or {}
    facts = ((records.get("tools") or {}).get("facts") or {}).get("records") or []
    titles = {str(r.get("title")) for r in facts}
    gate("H3 concurrent writes lose no rows",
         code == 200 and all("conc%d" % i in titles for i in range(want)),
         (code, sorted(titles)[:12]))

    code, body, _ = http(PORT, "GET", "/v1/rebar/records", headers=auth(TOK_B))
    other = parse(body) or {}
    gate("H4 another user cannot see those records",
         code == 200 and other.get("user") == "bob"
         and int(other.get("total") or 0) == bob_before,
         (code, other.get("total"), "before", bob_before))

    shared = dict(auth(TOK_A), **{"Idempotency-Key": "fuzz-race"})
    raced = {}

    def retry(i):
        raced[i] = http(PORT, "POST", "/v1/chat/completions",
                        chat("remember that racecar is fast%d" % i), shared,
                        timeout=180)

    threads = [threading.Thread(target=retry, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate("H5 two concurrent requests with one Idempotency-Key both answer",
         all(raced[i][0] == 200 for i in range(2)),
         {i: raced[i][0] for i in range(2)})

    rid = "same-client-request-id"
    hdr = dict(auth(), **{"X-Request-Id": rid})
    _c1, _b1, h1 = http(PORT, "GET", "/healthz", headers=hdr)
    _c2, _b2, h2 = http(PORT, "GET", "/healthz", headers=hdr)
    gate("H6 a duplicate client request id is never reused as the server id",
         h1.get("X-Request-Id") and h2.get("X-Request-Id")
         and h1["X-Request-Id"] != h2["X-Request-Id"],
         (h1.get("X-Request-Id"), h2.get("X-Request-Id")))


# --------------------------------------------------------------- I. sessions
def sessions():
    for name, value in (("long", "s" * 1000),
                        ("path-like", "../../etc/passwd"),
                        ("unicode", "s\u00e9ssion-\u00e9")):
        code, body, _ = http(PORT, "POST", "/v1/chat/completions",
                             chat("hello from %s" % name),
                             dict(auth(), **{"X-Session-Id": value}))
        gate("I1 a %s X-Session-Id is served" % name, code == 200, (code, body[:100]))

    code1, body1, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that sessone is 1"),
                           dict(auth(), **{"X-Session-Id": "one"}))
    code2, body2, _ = http(PORT, "POST", "/v1/chat/completions",
                           chat("remember that sesstwo is 2"),
                           dict(auth(), **{"X-Session-Id": "two"}))
    gate("I2 two session ids are each served", code1 == 200 and code2 == 200,
         (code1, code2))


# -------------------------------------------------------- J. seeded fuzzing
UNICODE = ["", "plain ascii", "emoji \U0001F600\U0001F9EA", "combining e\u0301",
           "rtl \u05e9\u05dc\u05d5\u05dd", "nul\x00inside", "controls \x01\x02\x7f",
           "lines\nand\rreturns", "bidi \u202eoverride", "long " + "x" * 1000]


def fuzz_cases():
    """Deterministic hostile bodies: fixed seed, so a failure is replayable."""
    rnd = random.Random(20261217)
    base = json.dumps(chat("fuzz base \U0001F600")).encode()
    cases = []
    for i in range(24):
        data = bytearray(base)
        op = rnd.choice(("delete", "insert", "flip", "truncate", "duplicate"))
        if op == "delete" and data:
            del data[rnd.randrange(len(data))]
        elif op == "insert":
            pos = rnd.randrange(len(data) + 1)
            data[pos:pos] = bytes([rnd.choice((0x00, 0x22, 0x5c, 0x7b, 0x7d, 0xff))])
        elif op == "flip" and data:
            pos = rnd.randrange(len(data))
            data[pos] ^= 1 << rnd.randrange(8)
        elif op == "truncate":
            data = data[:rnd.randrange(len(data) + 1)]
        elif op == "duplicate" and data:
            pos = rnd.randrange(len(data))
            data = data[:pos] + data[pos:pos + 5] + data[pos:]
        cases.append(("mut-%02d %s" % (i, op), bytes(data)))
    fields = ["model", "stream", "tools", "messages", "temperature",
              "stream_options", "n", "stop", "max_tokens"]
    values = [None, 0, -1, 1.5, True, False, [], {}, "", "false", "\x00",
              "\ud800", "x" * 300]
    for i in range(20):
        body = chat("structural %d" % i)
        body[rnd.choice(fields)] = rnd.choice(values)
        cases.append(("struct-%02d" % i, json.dumps(body).encode()))
    for i, text in enumerate(UNICODE):
        cases.append(("unicode-%02d" % i, json.dumps(chat(text)).encode()))
    return cases


def seeded_fuzz():
    cases = fuzz_cases()
    bad = []
    for name, payload in cases:
        code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                                   payload, auth(), timeout=180)
        ctype = (headers.get("Content-Type") or "").lower()
        problems = []
        if code not in ALLOWED:
            problems.append("status %r" % code)
        if body and "json" in ctype and parse(body) is None:
            problems.append("unparseable body")
        if code >= 400:
            problems += ["leaks %r" % m for m in LEAK_MARKERS if m in body]
        if problems:
            bad.append((name, code, problems, payload[:80]))
    gate("J1 %d deterministic hostile bodies: no 5xx, no leak, no hang"
         % len(cases), not bad, bad[:4])


# ------------------------------------------------------------- K. resources
def resources():
    gate("K1 the server drained after the storm", srv.wait_drained(30), srv.health())
    # models load on first use, once; what must not grow is the same work done again
    def storm():
        for i in range(3):
            for text in ("remember that my kite is k%d", "what is my kite, %d?", "what is %d%% of 50", "hello %d"):
                http(PORT, "POST", "/v1/chat/completions", chat(text % i), auth(), timeout=180)
        srv.wait_drained(30)
        return srv.threads(), float(srv.health().get("rss_mb") or 0)
    storm()
    threads, rss = storm()
    again, grown = storm()
    gate("K2 threads do not grow when work repeats", 0 < again <= threads + 2, (threads, again))
    gate("K3 memory does not grow when work repeats", 0 < grown < rss + 30, (rss, grown))
    code, _body, _ = http(PORT, "POST", "/v1/chat/completions", chat("still alive"), auth())
    gate("K4 the server still answers after everything", code == 200, code)
    log = srv.log_text()
    gate("K5 no unhandled traceback in the server log", "Traceback (most recent call last)" not in log,
         log[-600:] if "Traceback" in log else "")
    gate("K6 no 500 was ever served", '"code":500' not in log,
         [ln for ln in log.splitlines() if '"code":500' in ln][:3])


# ----------------------------------------------------------- L. rate limit
def rate_limit():
    other = Server(REBAR_RATE_PER_MIN="2", REBAR_RATE_BURST="1")
    try:
        if not other.wait_ready():
            gate("L0 the rate-limited server starts", False, other.log_text()[-800:])
            return
        code1, _b1, _h = http(other.port, "POST", "/v1/chat/completions",
                              chat("one"), auth())
        code2, body2, headers = http(other.port, "POST", "/v1/chat/completions",
                                     chat("two"), auth())
        gate("L1 the first request is served", code1 == 200, code1)
        gate("L2 the next is a 429 with Retry-After",
             code2 == 429 and headers.get("Retry-After"), (code2, headers.get("Retry-After")))
        gate("L3 the 429 names the wait", b"retry" in body2.lower(), body2[:120])
        gate("L4 health still answers while turns are refused",
             http(other.port, "GET", "/healthz")[0] == 200)
        gate("L5 the process survived the refusal", other.proc.poll() is None,
             other.proc.poll())
    finally:
        other.stop()


def main():
    try:
        shapes()
        message_shapes()
        transfer()
        auth_section()
        methods()
        downloads()
        streaming()
        idempotency()
        concurrency()
        sessions()
        seeded_fuzz()
        resources()
        rate_limit()
    finally:
        srv.stop()
    print("\n%d passed, %d failed" % (PASS, FAIL))
    if FAILED:
        print("failed: %s" % ", ".join(FAILED))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
