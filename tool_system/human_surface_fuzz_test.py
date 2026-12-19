#!/usr/bin/env python3
"""Human-surface fuzz: the HTTP/OpenAI and MCP wires a real client touches.

The edge suite pins regressions found by hand and api_fuzz_test throws hostile
request shapes at the chat endpoint. This suite is the wider net around the
whole human surface, the way a person (or a buggy SDK) arrives:

  * HTTP framing on keep-alive connections: a GET/HEAD/OPTIONS that carries a
    body, pipelined requests, a chunked GET body - the next request must still
    be parsed as a request, never as leftover bytes;
  * every method against every route family (/v1/models, /v1/rebar/*,
    /orgs/*, /v1/chat/completions, /healthz, /ui): always an HTTP response,
    never a dropped socket, never a 5xx for a client mistake;
  * seeded structural mutations of chat and organisation bodies (fixed seed,
    so a failure is replayable), including unicode/NUL/surrogates, non-finite
    numbers, deep nesting, wrong types and huge strings;
  * auth, proxy and Cloudflare-shaped headers: an identity is accepted only
    from a key or from the proxy that proved itself;
  * wrong content types, the body cap (declared and chunked), attachment
    handles (verified by digest, never echoed back as a path) and connections
    cancelled before the answer;
  * rate limiting: the 429 shape, Retry-After, per-user buckets and refill;
  * model ids, long histories, multimodal parts, tool-call history and file
    attachment handles;
  * sessions reused across users (no leak), idempotency replay and scoping;
  * concurrent turns and reads (no swapped answers, bounded threads);
  * MCP stdio: malformed/oversized/non-UTF-8/deep JSON-RPC frames, bad params,
    bad tool arguments and registry calls - the server must answer valid JSON
    and stay alive.

Invariants checked for every case: a complete parseable answer, no 5xx from
hostile input, no traceback or absolute path in an error, no hang, and the
process still serving afterwards.

Run: python3 tool_system/human_surface_fuzz_test.py
Hermetic: throwaway data root, registry, session store and memory under TMPDIR;
REBAR_TOTEM off; the core-rs fastpath library is found from the checkout's
target dir or REBAR_FASTPATH_LIB.
"""
import copy
import hashlib
import http.client as http_client
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
KEY = "human-secret"
PROXY = "proxy-secret"
TOK_A = "tok-a"
TOK_B = "tok-b"

TMP = tempfile.mkdtemp(prefix="rebar_human_fuzz_",
                      dir=os.environ.get("TMPDIR") or None)
DATA = os.path.join(TMP, "root")
MEM = os.path.join(TMP, "mem")
REG = os.path.join(TMP, "tools_registry.json")
SESSION_STORE = os.path.join(TMP, "session_context.json")
IMPRINT = os.path.join(TMP, "imprint")
for _d in (DATA, MEM, IMPRINT):
    os.makedirs(_d, exist_ok=True)

sys.path.insert(0, HERE)

# The served engine needs the Rust fastpath library. A checkout that built
# core-rs in place has it under target/release; otherwise the caller names it
# with REBAR_FASTPATH_LIB (as the other API suites require).
_FASTPATH = os.path.join(ROOT, "core-rs", "target", "release",
                         "librebar_core.so")
if not os.environ.get("REBAR_FASTPATH_LIB") and os.path.isfile(_FASTPATH):
    os.environ["REBAR_FASTPATH_LIB"] = _FASTPATH


def _seed_registry():
    """Copy the shipped registry so registration tests never touch the repo's."""
    try:
        import rebartools  # noqa: F401 - puts the repo root on sys.path
        import core_py.paths as _paths
        if os.path.isfile(_paths.BUNDLED):
            shutil.copy(_paths.BUNDLED, REG)
    except Exception as exc:  # a missing registry is reported by the server
        print("note: registry not seeded: %s" % exc)


_seed_registry()

PASS = 0
FAIL = 0
FAILED = []
TIMINGS = []


def gate(name, cond, detail=""):
    global PASS, FAIL
    shown = str(detail).encode("utf-8", "backslashreplace").decode("utf-8")
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        FAILED.append(name)
        print("FAIL %s :: %s" % (name, shown[:400]))


def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def http(port, method, path, body=None, headers=None, timeout=60):
    """(code, body bytes, headers dict). Never raises: a dead socket is 0."""
    t0 = time.time()
    conn = http_client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    if isinstance(body, (bytes, type(None))):
        data = body
    else:
        text = json.dumps(body, ensure_ascii=False)
        try:
            data = text.encode()
        except UnicodeEncodeError:
            # an unpaired surrogate cannot be UTF-8 on the wire; the escaped
            # form is what a client sends and what the server's body check
            # is meant to refuse
            data = json.dumps(body).encode()
    try:
        conn.request(method, path, body=data, headers=headers or {})
        resp = conn.getresponse()
        out = resp.read()
        return resp.status, out, dict(resp.getheaders())
    except Exception as e:  # noqa: BLE001 - a dead socket is a result here
        return 0, ("%s: %s" % (type(e).__name__, e)).encode(), {}
    finally:
        TIMINGS.append((time.time() - t0) * 1000.0)
        conn.close()


def auth(user=KEY):
    return {"Authorization": "Bearer %s" % user}


def parse(body):
    try:
        return json.loads(body)
    except (ValueError, TypeError):
        return None


def raw_exchange(port, payload, idle=1.0):
    """Send raw bytes, read until the peer is quiet. Returns the bytes."""
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        s.sendall(payload)
        chunks = []
        end = time.time() + idle
        while time.time() < end:
            s.settimeout(max(0.05, end - time.time()))
            try:
                part = s.recv(65536)
            except socket.timeout:
                break
            if not part:
                break
            chunks.append(part)
            end = time.time() + idle
        return b"".join(chunks)
    finally:
        s.close()


def sse_frames(body):
    """(frames, bad): data payloads of one SSE answer, [DONE] excluded."""
    frames, bad = [], []
    text = body.decode("utf-8", "replace")
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                continue
            try:
                frames.append(json.loads(payload))
            except ValueError:
                bad.append(payload[:120])
    return frames, bad


class Server:
    """A real rebar-api process with its own data root, registry and port."""

    def __init__(self, extra=None):
        self.port = free_port()
        self.log_path = os.path.join(TMP, "server-%d.log" % self.port)
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": DATA,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": KEY,
            "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob"}),
            "REBAR_PROXY_TOKEN": PROXY,
            "REBAR_TOTEM": "0",
            "REBAR_TOTEM_PROJECT": MEM,
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_MAX_BODY": "262144",
            "REBAR_REQUEST_TIMEOUT": "3",
            "REBAR_REGISTRY_FILE": REG,
            "REBAR_SESSION_STORE": SESSION_STORE,
            "REBAR_IMPRINT_STORE": IMPRINT,
        })
        env.update(extra or {})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._log, stderr=subprocess.STDOUT, cwd=HERE)

    def wait_ready(self, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            if http(self.port, "GET", "/healthz", timeout=2)[0] == 200:
                return True
            time.sleep(0.1)
        return False

    def health(self):
        code, body, _ = http(self.port, "GET", "/healthz", timeout=5)
        got = parse(body)
        return got if code == 200 and isinstance(got, dict) else {}

    def wait_drained(self, seconds=30):
        end = time.time() + seconds
        while time.time() < end:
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
                self.proc.wait(timeout=20)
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
BASELINE_THREADS = srv.threads()


def chat(body, headers=None, stream=False):
    return http(PORT, "POST", "/v1/chat/completions", body,
                headers or auth())


def ok_json(code, body):
    return code == 200 and isinstance(parse(body), dict)


# ---------------------------------------------------------------------------
# A. keep-alive framing: a body on a bodyless method must not poison the next
# ---------------------------------------------------------------------------
def framing_gates():
    second = b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n"
    cases = [
        ("A1 a GET body is drained before the next request",
         b"GET /healthz HTTP/1.1\r\nHost: x\r\nContent-Length: 18\r\n\r\n"
         b'{"junk": "abcdef"}'),
        ("A2 a HEAD body is drained before the next request",
         b"HEAD /healthz HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\n"
         b"hello"),
        ("A3 an OPTIONS body is drained before the next request",
         b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
         b"Origin: http://127.0.0.1:5173\r\nContent-Length: 5\r\n\r\nhello"),
        ("A4 a chunked GET body is drained before the next request",
         b"GET /healthz HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
         b"6\r\nabcdef\r\n0\r\n\r\n"),
    ]
    for name, first in cases:
        got = raw_exchange(PORT, first + second)
        heads = got.count(b"HTTP/1.1 ")
        gate(name, heads >= 2 and b"Bad request syntax" not in got,
             got[:500])
    got = raw_exchange(PORT, b"GET /healthz HTTP/1.1\r\nHost: x\r\n"
                            b"Content-Length: 999999\r\n\r\n" + second)
    gate("A5 an over-cap GET body is never parsed as the next request",
         got.count(b"HTTP/1.1 ") == 1
         and b"Bad request syntax" not in got, got[:300])
    got = raw_exchange(PORT, b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n"
                            b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
    gate("A6 two pipelined GETs get two answers",
         got.count(b"HTTP/1.1 200") == 2, got[:300])
    got = raw_exchange(PORT, b"GET /healthz HTTP/1.1\r\nHost: x\r\n"
                            b"Connection: close\r\nContent-Length: 3\r\n\r\nabc")
    gate("A7 a GET body on a closing connection is still answered",
         got.count(b"HTTP/1.1 200") == 1, got[:300])


# ---------------------------------------------------------------------------
# B. method x path matrix
# ---------------------------------------------------------------------------
def matrix_gates():
    paths = ["/healthz", "/v1/models", "/v1/models/rebar", "/v1/rebar/me",
             "/v1/rebar/records", "/v1/rebar/orgs", "/v1/rebar/learning",
             "/v1/chat/completions", "/ui", "/metrics"]
    methods = ["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"]
    bad = []
    for path in paths:
        for method in methods:
            body = {} if method in ("POST", "PUT", "DELETE", "PATCH") else None
            code, out, headers = http(PORT, method, path, body, auth())
            if code == 0 or code >= 500:
                bad.append((method, path, code, out[:80]))
            if method == "HEAD" and out:
                bad.append((method, path, "HEAD returned a body"))
            if method != "HEAD" and code not in (204,) and out:
                ctype = headers.get("Content-Type") or ""
                # /ui and /metrics are deliberately not JSON
                if path not in ("/ui", "/metrics") \
                        and "application/json" not in ctype:
                    bad.append((method, path, code, ctype))
    gate("B1 every method x route answers a JSON 2xx/4xx, never a 5xx/drop",
         not bad, bad[:8])
    code, out, headers = http(PORT, "OPTIONS", "/v1/chat/completions",
                              headers={"Origin": "http://127.0.0.1:5173"})
    gate("B2 OPTIONS from a loopback page is 204 with CORS",
         code == 204 and "Access-Control-Allow-Origin" in headers,
         (code, headers))
    code, _out, _h = http(PORT, "OPTIONS", "*",
                         headers={"Origin": "http://127.0.0.1:5173"})
    gate("B3 OPTIONS * is answered, not dropped", code != 0, code)


# ---------------------------------------------------------------------------
# C. seeded structural mutations
# ---------------------------------------------------------------------------
HOSTILE = [
    None, True, False, 0, -1, 7, 1e999, [], {}, "",
    "\x00", "\u0000hi", "héllo 🚀 שלום", "\ud800", "x" * 5000,
    [None, 1, "x", {"a": []}], {"k": [1, {"n": None}]},
]


def _nodes(value, out, depth=0):
    if depth > 4:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            out.append((value, k))
            _nodes(v, out, depth + 1)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.append((value, i))
            _nodes(v, out, depth + 1)


def mutate(base, rnd):
    doc = copy.deepcopy(base)
    nodes = []
    _nodes(doc, nodes)
    if not nodes:
        return doc
    container, key = rnd.choice(nodes)
    op = rnd.random()
    if op < 0.7:
        container[key] = copy.deepcopy(rnd.choice(HOSTILE))
    elif op < 0.85:
        try:
            del container[key]
        except (KeyError, IndexError):
            pass
    else:
        if isinstance(container, dict):
            container["fuzz_%d" % rnd.randrange(99)] = rnd.choice(HOSTILE)
        else:
            container.append(rnd.choice(HOSTILE))
    return doc


def _leaks(body):
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    bad = []
    if re.search(r"Traceback \(most recent call last\)", text):
        bad.append("traceback")
    for marker in ("/data/agent-work", "/home/eclipse", "human-secret",
                   "proxy-secret"):
        if marker in text:
            bad.append(marker)
    return bad


def fuzz_gates():
    rnd = random.Random(20261218)
    base_chat = {"model": "rebar",
                 "messages": [{"role": "user", "content": "hello there"}],
                 "stream": False}
    failures = []
    for i in range(80):
        body = mutate(base_chat, rnd)
        code, out, _h = chat(body)
        if code == 0 or code >= 500:
            failures.append((i, code, out[:120]))
            continue
        if code == 200:
            if body.get("stream") is True:
                frames, bad = sse_frames(out)
                if bad or not out.rstrip().endswith(b"[DONE]"):
                    failures.append((i, "bad sse", out[:120]))
            elif parse(out) is None:
                failures.append((i, "unparseable 200", out[:120]))
        else:
            got = parse(out)
            if not isinstance(got, dict) or "error" not in got:
                failures.append((i, code, out[:120]))
            if _leaks(out):
                failures.append((i, "leak", _leaks(out)))
    gate("C1 80 seeded chat-body mutations: no 5xx, no drop, valid answer",
         not failures, failures[:6])

    base_org = {"name": "Fuzz Org"}
    failures = []
    for i in range(40):
        body = mutate(base_org, rnd)
        code, out, _h = http(PORT, "POST", "/v1/rebar/orgs", body, auth())
        if code == 0 or code >= 500:
            failures.append((i, code, out[:120]))
        elif parse(out) is None:
            failures.append((i, "unparseable", out[:120]))
        elif _leaks(out):
            failures.append((i, "leak", _leaks(out)))
    gate("C2 40 seeded org-body mutations: no 5xx, no drop, valid JSON",
         not failures, failures[:6])

    huge = {"model": "rebar",
            "messages": [{"role": "user", "content": "é" * 100000}]}
    code, out, _h = chat(huge)
    gate("C3 a 200KB unicode body under the cap is served", code == 200,
         (code, out[:120]))


# ---------------------------------------------------------------------------
# D. auth, proxy and Cloudflare-shaped headers
# ---------------------------------------------------------------------------
def auth_gates():
    code, _b, _h = http(PORT, "GET", "/v1/rebar/me")
    gate("D1 no key is 401", code == 401, code)
    code, _b, _h = http(PORT, "GET", "/v1/rebar/me",
                       headers=auth("wrong"))
    gate("D2 a wrong key is 401", code == 401, code)
    code, _b, _h = http(PORT, "GET", "/v1/rebar/me",
                       headers={"Authorization": "Bearer tök-ü"})
    gate("D3 a non-ASCII bearer is 401, not a crash", code == 401, code)
    code, body, _h = http(PORT, "GET", "/v1/rebar/me",
                         headers=auth(TOK_A))
    got = parse(body) or {}
    gate("D4 a tenant key names its own user",
         code == 200 and got.get("user") == "alice", (code, got.get("user")))

    spoof = {"X-Rebar-User": "alice"}
    code, body, _h = http(PORT, "GET", "/v1/rebar/me",
                         headers=dict(auth(TOK_B), **spoof))
    got = parse(body) or {}
    gate("D5 X-Rebar-User without the proxy secret is ignored",
         code == 200 and got.get("user") == "bob", (code, got.get("user")))
    code, body, _h = http(PORT, "GET", "/v1/rebar/me",
                         headers=dict(auth(TOK_B), **spoof,
                                      **{"X-Rebar-Proxy-Token": "nope"}))
    got = parse(body) or {}
    gate("D6 a wrong proxy secret is ignored",
         code == 200 and got.get("user") == "bob", (code, got.get("user")))
    code, body, _h = http(PORT, "GET", "/v1/rebar/me",
                         headers=dict(spoof,
                                      **{"X-Rebar-Proxy-Token": PROXY}))
    got = parse(body) or {}
    gate("D7 the proved proxy may assert a user, with no bearer",
         code == 200 and got.get("user") == "alice", (code, got.get("user")))
    code, body, _h = http(PORT, "GET", "/v1/rebar/me",
                         headers=dict(auth(TOK_B),
                                      **{"CF-Access-Jwt-Assertion": "fake",
                                         "X-Forwarded-For": "1.2.3.4",
                                         "X-Real-IP": "1.2.3.4"}))
    got = parse(body) or {}
    gate("D8 CF/forwarded headers alone change no identity",
         code == 200 and got.get("user") == "bob", (code, got.get("user")))
    code, _b, _h = http(PORT, "GET", "/v1/rebar/me",
                       headers={"CF-Access-Jwt-Assertion": "fake"})
    gate("D9 a bare CF assertion is not an identity", code == 401, code)


# ---------------------------------------------------------------------------
# N. content types, body caps, attachments, cancelled connections
# ---------------------------------------------------------------------------
def limits_gates():
    base = {"model": "rebar",
            "messages": [{"role": "user", "content": "hello"}]}
    text = json.dumps(base).encode()
    failures = []
    for ctype, body in [
            ("text/plain", text),
            ("application/x-www-form-urlencoded", text),
            ("multipart/form-data; boundary=x", text),
            ("application/json; charset=utf-16", text),
            ("application/json", json.dumps(base).encode("utf-16")),
            ("application/json", b"\xef\xbb\xbf" + text),
            (None, text)]:
        headers = auth()
        if ctype:
            headers["Content-Type"] = ctype
        code, out, _h = http(PORT, "POST", "/v1/chat/completions", body,
                            headers)
        if code == 0 or code >= 500 or parse(out) is None:
            failures.append((ctype, code, out[:80]))
    gate("N1 odd content types are answered as JSON, never 5xx", not failures,
         failures)

    code, out, _h = http(PORT, "POST", "/v1/chat/completions",
                         b"x" * 300000, auth())
    gate("N2 a 300KB body over the 256KB cap is 413",
         code == 413 and parse(out) is not None, (code, out[:100]))
    chunk = b"10000\r\n" + b"y" * 65536 + b"\r\n"
    got = raw_exchange(PORT, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                            b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                            b"Transfer-Encoding: chunked\r\n\r\n"
                            + chunk * 5 + b"0\r\n\r\n")
    gate("N3 a chunked body over the cap is 413", b"413" in got, got[:200])

    good = os.path.join(TMP, "attachment-good.txt")
    with open(good, "wb") as fh:
        fh.write(b"hello attachment\n")
    gsize = os.path.getsize(good)
    gdig = hashlib.sha256(open(good, "rb").read()).hexdigest()
    handles = [
        ("valid", '[File "g.txt" (%d bytes, sha256:%s): verbatim read-only '
                  'copy saved at "%s".]' % (gsize, gdig, good)),
        ("wrong sha", '[File "w.txt" (%d bytes, sha256:%s): verbatim '
                      'read-only copy saved at "%s".]' % (gsize, "b" * 64, good)),
        ("missing path", '[File "m.txt" (%d bytes, sha256:%s): verbatim '
                         'read-only copy saved at "/nope/m.txt".]' % (gsize, gdig)),
        ("size differs", '[File "s.txt" (999999999 bytes, sha256:%s): '
                         'verbatim read-only copy saved at "%s".]' % (gdig, good)),
        ("directory", '[File "d.txt" (%d bytes, sha256:%s): verbatim '
                      'read-only copy saved at "/tmp".]' % (gsize, gdig)),
        ("nul path", '[File "n.txt" (%d bytes, sha256:%s): verbatim '
                     'read-only copy saved at "/tmp/a\\x00b".]' % (gsize, gdig)),
    ]
    failures = []
    for name, handle in handles:
        code, out, _h = chat({"model": "rebar", "messages": [
            {"role": "user", "content": "summarize " + handle}]})
        msg = json.dumps(parse(out) or {})
        if code != 200 or not ("attachment" in msg.lower()
                               or "file" in msg.lower()):
            failures.append((name, code, msg[:100]))
        for marker in (good, "/etc/passwd"):
            if marker in msg:
                failures.append((name, "path echoed", marker))
    gate("N4 attachment handles are verified, never a 5xx or a path echo",
         not failures, failures[:6])

    for _ in range(10):
        sock = socket.create_connection(("127.0.0.1", PORT), timeout=5)
        try:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                b"Authorization: Bearer " + KEY.encode() + b"\r\n"
                b"Content-Type: application/json\r\nContent-Length: 62\r\n\r\n"
                b'{"model": "rebar", "messages": [{"role": "user", '
                b'"content": "x"}]}  ')
        finally:
            sock.close()
    gate("N5 ten connections closed before the answer leave the server drained",
         srv.wait_drained(), srv.health())
    code, _out, _h = http(PORT, "GET", "/healthz")
    gate("N6 the server still answers after the aborted turns", code == 200,
         code)

    # these two shapes used to raise out of the route: a list tool name is an
    # unhashable dict/set key, a dict notification id is unhashable too
    code, out, _h = http(PORT, "POST", "/v1/rebar/pipelines/preview",
                         {"steps": [{"id": "a", "tool": []}]}, auth())
    gate("N7 a pipeline step with a list tool is 400, not a 500",
         code == 400 and parse(out) is not None, (code, out[:120]))
    for path in ("/v1/rebar/proactive/notifications/read",
                 "/v1/rebar/proactive/notifications/ack"):
        code, out, _h = http(PORT, "POST", path, {"ids": [{}]}, auth())
        gate("N8 %s with a dict id answers" % path.rsplit("/", 1)[-1],
             code == 200 and parse(out) is not None, (code, out[:120]))


# ---------------------------------------------------------------------------
# E. the models surface
# ---------------------------------------------------------------------------
def models_gates():
    code, body, _h = http(PORT, "GET", "/v1/models", headers=auth())
    got = parse(body) or {}
    gate("E1 GET /v1/models lists the served model",
         code == 200 and got.get("object") == "list"
         and (got.get("data") or [{}])[0].get("id") == "rebar", body[:200])
    code, body, _h = http(PORT, "GET", "/models", headers=auth())
    gate("E2 the /models alias is the same list",
         code == 200 and (parse(body) or {}).get("object") == "list", code)
    for name, path, want in [
            ("E3 the model by id", "/v1/models/rebar", 200),
            ("E4 a trailing slash", "/v1/models/rebar/", 200),
            ("E5 an unknown id", "/v1/models/nope", 404),
            ("E6 a percent-NUL id", "/v1/models/%00", 404),
            ("E7 a 4000-character id", "/v1/models/" + "x" * 4000, 404),
            ("E8 a non-UTF-8 percent id", "/v1/models/%ff", 404)]:
        code, body, _h = http(PORT, "GET", path, headers=auth())
        gate("%s answers %d" % (name, want), code == want
             and parse(body) is not None, (code, body[:100]))
    code, body, _h = http(PORT, "GET", "/v1/models")
    gate("E9 models without a key is 401", code == 401
         and (parse(body) or {}).get("error") is not None, code)


# ---------------------------------------------------------------------------
# F. the organisation surface
# ---------------------------------------------------------------------------
ORG_SUBS = ["members", "invites", "settings", "audit", "audit_verify",
            "activity", "quota", "learning", "secrets", "budget", "sync",
            "spaces"]


def org_gates():
    code, body, _h = http(PORT, "POST", "/v1/rebar/orgs",
                          {"name": "Human Fuzz Org"}, auth())
    got = parse(body) or {}
    org = (got.get("org") or {}).get("id")
    gate("F1 an org is created", code == 200 and bool(org), body[:200])
    if not org:
        return
    failures = []
    for sub in ORG_SUBS:
        code, body, _h = http(PORT, "GET", "/v1/rebar/orgs/%s/%s" % (org, sub),
                             headers=auth())
        if code == 0 or code >= 500 or parse(body) is None:
            failures.append((sub, code, body[:80]))
    gate("F2 every org sub-resource reads without a 5xx/drop",
         not failures, failures[:6])
    code, body, _h = http(PORT, "GET", "/v1/rebar/orgs/%s/nope" % org,
                         headers=auth())
    gate("F3 an unknown org sub-resource is 404",
         code == 404 and parse(body) is not None, code)
    failures = []
    for bad in ("..", "%00", "x" * 5000, "h%C3%A9llo"):
        code, body, _h = http(PORT, "GET", "/v1/rebar/orgs/%s" % bad,
                             headers=auth())
        if code == 0 or code >= 500 or parse(body) is None:
            failures.append((bad[:20], code))
    gate("F4 hostile org ids are 4xx JSON, never 5xx/drop",
         not failures, failures)

    # every spaces action with every field mistyped: the shape that used to
    # reach str.startswith and sqlite as a 500
    bad_types = [{}, [], 7, True]
    fields = {
        "get": ["space"], "member_add": ["space", "user", "role"],
        "member_remove": ["space", "user"], "delete": ["space"],
        "set_space": ["space"], "relations": ["object"],
        "relation_add": ["object", "relation", "subject"],
        "relation_remove": ["object", "relation", "subject"],
        "check": ["principal", "object", "relation"],
        "record": ["tool", "record"], "share": ["tool", "record",
                                               "principal", "role"],
        "unshare": ["tool", "record", "principal"],
    }
    failures = []
    path = "/v1/rebar/orgs/%s/spaces" % org
    for action, names in fields.items():
        for field in names:
            for value in bad_types:
                body = {"action": action, field: value}
                code, out, _h = http(PORT, "POST", path, body, auth())
                if code == 0 or code >= 500 or parse(out) is None:
                    failures.append((action, field, value, code))
    gate("F5 every spaces action refuses mistyped ids with 4xx JSON",
         not failures, failures[:8])

    code, body, _h = http(PORT, "POST", "/v1/rebar/orgs/%s/spaces" % org,
                         {"action": "relation_add", "object": "org:%s" % org,
                          "relation": "admin", "subject": "user:alice"}, auth())
    gate("F6 a well-formed relation is accepted or refused cleanly",
         code in (200, 403) and parse(body) is not None, (code, body[:120]))
    # this route used to drop the socket: api_views called a controller method
    # the strict tool server refuses, and do_GET had no exception guard
    code, body, _h = http(PORT, "GET", "/v1/rebar/learning", headers=auth())
    got = parse(body) or {}
    gate("F7 the learning panel answers instead of dropping the connection",
         code == 200 and "lessons" in got and "store" in got,
         (code, body[:150]))


# ---------------------------------------------------------------------------
# G/H. chat shapes, history, multimodal, streaming
# ---------------------------------------------------------------------------
def chat_gates():
    cases = [
        ("G1 a plain turn", {"model": "rebar",
                             "messages": [{"role": "user", "content": "hello"}]}),
        ("G2 a 300-message history",
         {"model": "rebar", "messages":
          [{"role": "user" if i % 2 else "assistant", "content": "m%d" % i}
           for i in range(300)] + [{"role": "user", "content": "last"}]}),
        ("G3 a 100KB turn",
         {"model": "rebar",
          "messages": [{"role": "user", "content": "x" * 100000}]}),
        ("G4 multimodal parts",
         {"model": "rebar", "messages": [{"role": "user", "content": [
             {"type": "text", "text": "look"},
             {"type": "image_url",
              "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}),
        ("G5 an audio part",
         {"model": "rebar", "messages": [{"role": "user", "content": [
             {"type": "input_audio", "input_audio": {"data": "AAAA",
                                                    "format": "wav"}}]}]}),
        ("G6 null content", {"model": "rebar", "messages": [
            {"role": "user", "content": None}]}),
        ("G7 no content key", {"model": "rebar", "messages": [
            {"role": "user"}]}),
        ("G8 a tool-call history", {"model": "rebar", "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "user", "content": "thanks"}]}),
        ("G9 many system messages", {"model": "rebar", "messages": [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "user", "content": "hello"}]}),
        ("G10 unicode, astral, RTL, NUL",
         {"model": "rebar", "messages": [{"role": "user",
          "content": "héllo 😀 שלום \u202e \x00 combining é"}]}),
        ("G11 a null model", {"model": None, "messages": [
            {"role": "user", "content": "hello"}]}),
        ("G12 an unknown model string", {"model": "not-rebar", "messages": [
            {"role": "user", "content": "hello"}]}),
    ]
    failures = []
    for name, body in cases:
        code, out, _h = chat(body)
        if code != 200:
            failures.append((name, code, out[:100]))
        else:
            got = parse(out) or {}
            if not str(got.get("id") or "").startswith("chatcmpl-") \
                    or not isinstance(got.get("choices"), list):
                failures.append((name, "bad body", out[:100]))
    gate("G13 every chat shape answers a well-formed completion",
         not failures, failures[:6])
    for name, body, want in [
            ("G14 empty messages", {"model": "rebar", "messages": []}, 400),
            ("G15 messages not a list", {"model": "rebar",
                                         "messages": "hi"}, 400),
            ("G16 a numeric model", {"model": 7, "messages": [
                {"role": "user", "content": "hi"}]}, 400)]:
        code, out, _h = chat(body)
        gate("%s is %d" % (name, want), code == want
             and (parse(out) or {}).get("error") is not None, (code, out[:100]))

    # streaming: valid SSE, a stop marker, [DONE], then the server still works
    code, out, headers = chat({"model": "rebar", "stream": True,
                               "messages": [{"role": "user",
                                             "content": "hello"}]})
    frames, bad = sse_frames(out)
    finishes = [f for f in frames
                if (f.get("choices") or [{}])[0].get("finish_reason") == "stop"]
    gate("H1 a stream is valid SSE frames ending in stop and [DONE]",
         code == 200 and not bad and frames and finishes
         and out.rstrip().endswith(b"[DONE]"), (code, bad[:2]))
    gate("H2 the stream Content-Type is text/event-stream",
         "text/event-stream" in (headers.get("Content-Type") or ""),
         headers.get("Content-Type"))
    code, out, _h = chat({"model": "rebar", "stream": True,
                          "stream_options": {"include_usage": True},
                          "messages": [{"role": "user", "content": "hello"}]})
    frames, _bad = sse_frames(out)
    gate("H3 include_usage ends with a usage frame",
         code == 200 and any(isinstance(f.get("usage"), dict)
                             for f in frames), code)
    # abort after the first bytes: the server must drain and keep serving
    conn = http_client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    conn.request("POST", "/v1/chat/completions",
                 body=json.dumps({"model": "rebar", "stream": True,
                                  "messages": [{"role": "user",
                                                "content": "hello"}]}),
                 headers=auth())
    resp = conn.getresponse()
    resp.read(64)
    conn.close()
    gate("H4 an aborted stream leaves the server drained",
         srv.wait_drained(), srv.health())
    code, out, _h = chat({"model": "rebar", "messages": [
        {"role": "user", "content": "still alive"}]})
    gate("H5 a turn after the abort is served", code == 200, code)


# ---------------------------------------------------------------------------
# I/J. sessions and idempotency
# ---------------------------------------------------------------------------
def session_gates():
    nonce = "ZX9-nonce-4711"
    code, _out, _h = chat({"model": "rebar", "messages": [
        {"role": "user", "content": "remember that the code is %s" % nonce}]},
        headers=dict(auth(TOK_A), **{"X-Session-Id": "shared-session"}))
    code2, out, _h = chat({"model": "rebar", "messages": [
        {"role": "user", "content": "what is the code?"}]},
        headers=dict(auth(TOK_B), **{"X-Session-Id": "shared-session"}))
    gate("I1 another user's session id reads none of their turns",
         code == 200 and code2 == 200 and nonce.encode() not in out,
         (code, code2, out[:150]))
    failures = []
    for sid in ("s" * 5000, "../../etc/passwd", "séance", "id\twith\ttabs"):
        code, out, _h = chat({"model": "rebar", "messages": [
            {"role": "user", "content": "hi"}]},
            headers=dict(auth(), **{"X-Session-Id": sid}))
        if code != 200 or parse(out) is None:
            failures.append((sid[:16], code))
    gate("I2 hostile session ids are served, never 5xx", not failures,
         failures)

    body = {"model": "rebar",
            "messages": [{"role": "user", "content": "idem turn"}]}
    key = {"Idempotency-Key": "retry-1"}
    code1, out1, _h = chat(body, headers=dict(auth(), **key))
    code2, out2, _h = chat(body, headers=dict(auth(), **key))
    gate("J1 a same-user retry replays the first answer verbatim",
         code1 == 200 and code2 == 200 and out1 == out2, (code1, code2))
    other = {"model": "rebar",
             "messages": [{"role": "user", "content": "other turn"}]}
    code3, out3, _h = chat(other, headers=dict(auth(TOK_A), **key))
    gate("J2 an idempotency key is scoped to its user",
         code3 == 200 and out3 != out1, (code3,))
    for bad in ("k" * 500, "kéy-with-ünicode"):
        code, out, _h = chat(body, headers=dict(auth(), **{"Idempotency-Key": bad}))
        gate("J3 a %d-character idempotency key is served"
             % len(bad), code == 200 and parse(out) is not None, code)


# ---------------------------------------------------------------------------
# K. concurrency
# ---------------------------------------------------------------------------
def concurrency_gates():
    results = {}
    errors = []

    def turn(i):
        nonce = "CONC-%02d-NONCE" % i
        body = {"model": "rebar",
                "messages": [{"role": "user",
                              "content": "hello %s" % nonce}]}
        code, out, _h = chat(body)
        results[i] = (code, out)

    t0 = time.time()
    threads = [threading.Thread(target=turn, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    elapsed = time.time() - t0
    bad = []
    for i, (code, out) in results.items():
        got = parse(out) or {}
        trace = json.dumps(got.get("choices", [{}])[0].get("message", {})
                           .get("trace") or [])
        mine = "CONC-%02d-NONCE" % i
        if code != 200:
            bad.append((i, code))
        elif mine not in trace:
            bad.append((i, "own text missing"))
        elif any("CONC-%02d-NONCE" % j in trace
                 for j in range(12) if j != i):
            bad.append((i, "another turn's text"))
    gate("K1 12 concurrent turns each answer their own text",
         not bad, bad[:6])
    gate("K2 the server drained after the turns", srv.wait_drained(),
         srv.health())
    gate("K3 thread count stays bounded",
         srv.threads() <= BASELINE_THREADS + 16,
         (srv.threads(), BASELINE_THREADS))
    code, _out, _h = http(PORT, "GET", "/v1/rebar/records", headers=auth())
    gate("K4 a management read after the storm is 200", code == 200, code)
    print("METRIC concurrent-turns 12 in %.2fs (%.1f turns/s)"
          % (elapsed, 12.0 / elapsed))


# ---------------------------------------------------------------------------
# P. two processes, one data root: the store's file lock is the invariant
# ---------------------------------------------------------------------------
def multiprocess_gates():
    second = Server()
    if not second.wait_ready():
        gate("P1 a second process on the same data root starts", False)
        return
    gate("P1 a second process on the same data root starts", True)
    ports = [PORT, second.port]
    results = []

    def turn(i):
        port = ports[i % 2]
        code, out, _h = http(port, "POST", "/v1/chat/completions",
                            {"model": "rebar", "messages": [
                                {"role": "user",
                                 "content": "cross process %d" % i}]},
                            headers=dict(auth(),
                                         **{"X-Session-Id": "shared-multi"}))
        results.append((i, code, parse(out) is not None))

    threads = [threading.Thread(target=turn, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    bad = [(i, c) for i, c, ok in results if c != 200 or not ok]
    gate("P2 12 turns split across two processes -> all 200 JSON",
         not bad, bad[:6])
    shard_dir = os.path.join(os.path.dirname(SESSION_STORE), "session_context")
    unreadable = []
    try:
        names = sorted(os.listdir(shard_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            json.load(open(os.path.join(shard_dir, name)))
        except (OSError, ValueError) as exc:
            unreadable.append((name, str(exc)[:80]))
    gate("P3 every shared session-store shard is still valid JSON",
         names and not unreadable, (names, unreadable))
    codes = [http(port, "GET", "/healthz")[0] for port in ports]
    gate("P4 both processes still answer", codes == [200, 200], codes)
    log = second.log_text()
    second.stop()
    gate("P5 the second process logged no traceback",
         "Traceback (most recent call last)" not in log, log[-300:])


# ---------------------------------------------------------------------------
# O. rate limits
# ---------------------------------------------------------------------------
def rate_gates():
    limited = Server({"REBAR_RATE_PER_MIN": "6", "REBAR_RATE_BURST": "3"})
    if not limited.wait_ready():
        gate("O0 the rate-limited server starts", False)
        return
    body = {"model": "rebar",
            "messages": [{"role": "user", "content": "hi"}]}
    codes, answers, headers = [], [], []
    for _ in range(5):
        code, out, hdrs = http(limited.port, "POST", "/v1/chat/completions",
                              body, auth(TOK_A))
        codes.append(code)
        answers.append(parse(out) or {})
        headers.append(hdrs)
    gate("O1 a burst over the bucket is 429 somewhere", 429 in codes, codes)
    if 429 in codes:
        i = codes.index(429)
        err = answers[i].get("error") or {}
        gate("O2 the 429 is the OpenAI shape with Retry-After",
             err.get("code") == "rate_limit_exceeded"
             and err.get("type") == "rate_limit_error"
             and headers[i].get("Retry-After") is not None,
             (err, headers[i]))
    code, _out, _h = http(limited.port, "POST", "/v1/chat/completions",
                          body, auth(TOK_B))
    gate("O3 another user has their own bucket", code == 200, code)
    time.sleep(11)
    code, _out, _h = http(limited.port, "POST", "/v1/chat/completions",
                          body, auth(TOK_A))
    gate("O4 the bucket refills", code == 200, code)
    log = limited.log_text()
    limited.stop()
    gate("O5 the rate-limited server logged no traceback",
         "Traceback (most recent call last)" not in log, log[-300:])


# ---------------------------------------------------------------------------
# L. MCP stdio
# ---------------------------------------------------------------------------
class Mcp:
    def __init__(self):
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": DATA,
            "REBAR_TOTEM": "0",
            "REBAR_TOTEM_PROJECT": MEM,
            "REBAR_REGISTRY_FILE": REG,
            "REBAR_SESSION_STORE": SESSION_STORE,
            "REBAR_MCP_MAX_LINE": "4096",
        })
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_mcp.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, cwd=HERE, bufsize=0)
        self.buf = b""

    def send(self, payload):
        if isinstance(payload, (dict, list)):
            payload = json.dumps(payload).encode()
        elif isinstance(payload, str):
            payload = payload.encode()
        self.proc.stdin.write(payload + b"\n")
        self.proc.stdin.flush()

    def send_raw(self, payload):
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def readline(self, timeout=60):
        import select
        end = time.time() + timeout
        while b"\n" not in self.buf:
            left = end - time.time()
            if left <= 0:
                return None
            r, _w, _x = select.select([self.proc.stdout], [], [], left)
            if not r:
                return None
            part = os.read(self.proc.stdout.fileno(), 65536)
            if not part:
                return None
            self.buf += part
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    def call(self, payload, timeout=60):
        self.send(payload)
        line = self.readline(timeout)
        if line is None:
            return None
        try:
            return json.loads(line)
        except ValueError:
            return {"_invalid": line[:200]}

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        return self.proc.returncode


def mcp_gates():
    m = Mcp()
    code = m.call({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2025-06-18",
                              "capabilities": {}}}) or {}
    gate("L1 MCP initialize names the rebar server",
         code.get("id") == 1
         and (code.get("result") or {}).get("serverInfo", {}).get("name")
         == "rebar", code)
    m.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    listed = m.call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) or {}
    tools = [t.get("name") for t in (listed.get("result") or {}).get("tools") or []]
    gate("L2 MCP tools/list lists the tool surface",
         len(tools) >= 7 and "rebar_handle" in tools, tools)
    status = m.call({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "rebar_status",
                                "arguments": {}}}) or {}
    gate("L3 MCP tools/call rebar_status answers",
         (status.get("result") or {}).get("isError") is False, status)
    handle = m.call({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                     "params": {"name": "rebar_handle",
                                "arguments": {"text": "hello"}}}) or {}
    gate("L4 MCP tools/call rebar_handle answers a turn",
         (handle.get("result") or {}).get("isError") is False, handle)
    empty = m.call({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": "rebar_handle",
                               "arguments": {"text": ""}}}) or {}
    gate("L5 MCP rebar_handle refuses empty text",
         (empty.get("result") or {}).get("isError") is True, empty)
    unknown = m.call({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                      "params": {"name": "nope", "arguments": {}}}) or {}
    gate("L6 MCP an unknown tool is an error result, not a crash",
         (unknown.get("result") or {}).get("isError") is True, unknown)
    badargs = m.call({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                      "params": {"name": "rebar_handle",
                                 "arguments": [1, 2]}}) or {}
    gate("L7 MCP non-object arguments are refused",
         (badargs.get("result") or {}).get("isError") is True, badargs)
    badparams = m.call({"jsonrpc": "2.0", "id": 8, "method": "tools/call",
                        "params": []}) or {}
    gate("L8 MCP non-object params are refused",
         (badparams.get("result") or {}).get("isError") is True, badparams)
    nomethod = m.call({"jsonrpc": "2.0", "id": 9, "method": "x/y"}) or {}
    gate("L9 MCP an unknown method is -32601",
         (nomethod.get("error") or {}).get("code") == -32601, nomethod)

    # malformed frames: each must get a valid JSON answer and leave the
    # server able to answer the next good request
    frames = [
        ("L10 truncated JSON", b'{"jsonrpc": "2.0", "id": 10'),
        ("L11 NaN id", b'{"jsonrpc": "2.0", "id": NaN, "method": "tools/list"}'),
        ("L12 Infinity id",
         b'{"jsonrpc": "2.0", "id": Infinity, "method": "tools/list"}'),
        ("L13 1e999 id", b'{"jsonrpc": "2.0", "id": 1e999, "method": "tools/list"}'),
        ("L14 invalid UTF-8", b'{"jsonrpc": "2.0", "id": 14}\xff\xfe'),
        ("L15 NUL inside the frame",
         b'{"jsonrpc": "2.0", "id": 15, "method": "tools/list"}\x00'),
        ("L16 a non-object frame", b'[1, 2, 3]'),
        ("L17 an object id", b'{"jsonrpc": "2.0", "id": {"a": 1}, "method": "tools/list"}'),
        ("L18 a boolean id", b'{"jsonrpc": "2.0", "id": true, "method": "tools/list"}'),
    ]
    for name, frame in frames:
        m.send_raw(frame + b"\n")
        line = m.readline(30)
        got = None
        try:
            got = json.loads(line) if line else None
        except ValueError:
            got = None
        gate("%s is a valid JSON-RPC error" % name,
             isinstance(got, dict) and got.get("jsonrpc") == "2.0"
             and "error" in got, line[:200])

    # deep nesting is a RecursionError in the parser, not a dead server
    deep = b"[" * 8000 + b"]" * 8000
    m.send_raw(deep + b"\n")
    line = m.readline(30)
    got = None
    try:
        got = json.loads(line) if line else None
    except ValueError:
        got = None
    gate("L19 a 8000-deep frame is a JSON-RPC error, not a crash",
         isinstance(got, dict) and "error" in got, line[:200])

    # over the configured line cap (4096): refused, then the stream recovers
    m.send_raw(b'{"jsonrpc": "2.0", "id": 20, "method": "tools/list", '
               b'"params": {"pad": "' + b"x" * 5000 + b'"}}\n')
    line = m.readline(30)
    got = None
    try:
        got = json.loads(line) if line else None
    except ValueError:
        got = None
    gate("L20 an over-cap frame is refused, not buffered forever",
         isinstance(got, dict) and "error" in got, line[:200])
    m.send_raw(b"\n\n\n")
    alive = m.call({"jsonrpc": "2.0", "id": 21, "method": "tools/list"}) or {}
    gate("L21 the server still answers after every malformed frame",
         (alive.get("result") or {}).get("tools") is not None, alive)

    # tool arguments that are wrong on purpose
    specs = [
        ("L22 an empty spec is refused",
         {"jsonrpc": "2.0", "id": 22, "method": "tools/call",
          "params": {"name": "rebar_register_tool", "arguments": {"spec": {}}}}),
        ("L23 a list-valued spec name is refused",
         {"jsonrpc": "2.0", "id": 23, "method": "tools/call",
          "params": {"name": "rebar_register_tool",
                     "arguments": {"spec": {"name": [], "keywords": "x"}}}}),
        ("L24 a pipeline operation of the wrong type is refused",
         {"jsonrpc": "2.0", "id": 24, "method": "tools/call",
          "params": {"name": "rebar_pipeline",
                     "arguments": {"operation": ["bad"], "steps": "x"}}}),
        ("L25 a traversal user id is refused",
         {"jsonrpc": "2.0", "id": 25, "method": "tools/call",
          "params": {"name": "rebar_handle",
                     "arguments": {"text": "hi", "user": "../../etc"}}}),
    ]
    for name, frame in specs:
        got = m.call(frame, timeout=120) or {}
        gate(name, (got.get("result") or {}).get("isError") is True, got)

    # a burst: every id comes back, in order
    ids = []
    for i in range(20):
        m.send({"jsonrpc": "2.0", "id": 100 + i, "method": "tools/list"})
    for _ in range(20):
        line = m.readline(60)
        try:
            ids.append(json.loads(line).get("id") if line else None)
        except ValueError:
            ids.append("invalid")
    gate("L26 20 queued calls answer in order",
         ids == list(range(100, 120)), ids[:8])
    rc = m.close()
    gate("L27 EOF ends the MCP server cleanly", rc == 0, rc)
    err = m.proc.stderr.read().decode("utf-8", "replace")
    gate("L28 the MCP server logged no traceback",
         "Traceback" not in err, err[-300:])


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
try:
    framing_gates()
    matrix_gates()
    fuzz_gates()
    auth_gates()
    models_gates()
    org_gates()
    chat_gates()
    limits_gates()
    session_gates()
    concurrency_gates()
    multiprocess_gates()
    rate_gates()
    mcp_gates()
finally:
    log = srv.log_text()
    srv.stop()

for line in log.splitlines():
    if '"code":500' in line or '"code": 500' in line:
        gate("Z1 no request was answered 500: %s" % line[:160], False, line[:300])
gate("Z2 the server log has no unhandled traceback",
     "Traceback (most recent call last)" not in log, log[-400:])

ms = sorted(TIMINGS) or [0.0]
p = lambda q: ms[min(len(ms) - 1, int(len(ms) * q))]  # noqa: E731
print("\n%d passed, %d failed" % (PASS, FAIL))
print("METRIC http-requests=%d p50=%.1fms p95=%.1fms p99=%.1fms pass-rate=%.1f%%"
      % (len(ms), p(0.50), p(0.95), p(0.99),
         100.0 * PASS / max(1, PASS + FAIL)))
if FAILED:
    print("failed: " + ", ".join(FAILED[:40]))
print("HUMAN-FUZZ-DONE")
sys.exit(1 if FAIL else 0)
