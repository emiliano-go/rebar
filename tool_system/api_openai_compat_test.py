"""OpenAI-compatibility suite for the rebar HTTP API.

Black box on purpose: one real rebar-api process on an ephemeral loopback
port with a throwaway data root, driven with http.client only. The gates
pin the wire contract a stock OpenAI SDK or harness relies on:

  * GET /v1/models and /v1/models/{id}: the documented list shape, the same
    entry by id, 404 (with model_not_found) for an unknown id, and the same
    key requirement as the list;
  * POST /v1/chat/completions, non-stream: id/object/created/model/choices
    (index, message, finish_reason) and usage with the three counters;
  * POST /v1/chat/completions, stream: SSE framing, a role delta first, a
    stop chunk last, every answer chunk present, and `data: [DONE]`;
    stream_options.include_usage adds one usage-only chunk before [DONE];
  * errors: the OpenAI envelope {message, type, param, code} with 400 for a
    malformed/missing body, 401 auth, 404 route/model, 405 method, 413 body,
    429 rate;
  * CORS/OPTIONS for loopback origins only, and none for a foreign origin;
  * request tolerance: fields SDKs send (temperature, top_p, max_tokens,
    max_completion_tokens, n, stop, user, penalties, response_format,
    tools: []) are accepted, and n>1 still yields one honest choice;
  * connection reuse after a request whose body was never read (405/404);
  * pending confirms ride the next message when the engine's fastpath
    library is available; that gate is SKIPped, not failed, without it.

Run: .venv/bin/python tool_system/api_openai_compat_test.py
"""
import http.client as http_client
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
KEY = "compat-secret"
TMP = tempfile.mkdtemp(prefix="rebar_api_compat_")
MAX_BODY = 4096

PASS = 0
FAIL = 0
SKIP = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:400]))


def skip(name, why):
    global SKIP
    SKIP += 1
    print("SKIP %s :: %s" % (name, why))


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


def raw_exchange(port, payload, timeout=10):
    """Send raw bytes and read until the server closes (for ignored bodies)."""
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


def auth(token=KEY):
    return {"Authorization": "Bearer %s" % token}


def chat(text="hello", **extra):
    body = {"model": "rebar", "messages": [{"role": "user", "content": text}]}
    body.update(extra)
    return body


def error_of(body):
    try:
        return json.loads(body).get("error") or {}
    except Exception:  # noqa: BLE001 - a non-JSON error is the failure
        return {}


def sse_frames(raw):
    """(parsed JSON frames, saw_done, raw data lines) of an SSE body."""
    frames, lines, done = [], [], False
    for line in raw.decode("utf-8", "replace").split("\n"):
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        lines.append(payload)
        if payload.strip() == "[DONE]":
            done = True
            continue
        try:
            frames.append(json.loads(payload))
        except ValueError:
            pass
    return frames, done, lines


def _fastpath_lib():
    """The engine's core-rs library, when this checkout has a built one.

    Pending-confirm gates need a working router. Without the library the
    suite still checks the whole transport surface, so this returns "" and
    those gates are skipped rather than failed.
    """
    given = os.environ.get("REBAR_FASTPATH_LIB", "").strip()
    if given and os.path.exists(given):
        return given
    roots = [os.path.dirname(HERE)]
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"], cwd=HERE,
            capture_output=True, text=True, timeout=5).stdout.strip()
        if common:
            # a worktree's common dir is the main checkout's .git
            roots.append(os.path.dirname(os.path.realpath(
                os.path.join(HERE, common))))
    except Exception:  # noqa: BLE001 - no git is not a test failure
        pass
    for root in roots:
        cand = os.path.join(root, "core-rs", "target", "release",
                            "librebar_core.so")
        if os.path.exists(cand):
            return cand
    return ""


FASTPATH = _fastpath_lib()


class Server:
    """A real rebar-api process with its own data root and port."""

    def __init__(self, **env_extra):
        self.port = free_port()
        self.root = tempfile.mkdtemp(prefix="compat_root_", dir=TMP)
        self.log_path = os.path.join(self.root, "server.log")
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": KEY,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_MAX_BODY": str(MAX_BODY),
            "REBAR_REQUEST_TIMEOUT": "10",
        })
        if FASTPATH:
            env["REBAR_FASTPATH_LIB"] = FASTPATH
        env.update({k: str(v) for k, v in env_extra.items()})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._log, stderr=subprocess.STDOUT, cwd=HERE)

    def wait_ready(self, seconds=90):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _body, _h = http(self.port, "GET", "/healthz", timeout=2)
            if code == 200:
                return True
            time.sleep(0.1)
        return False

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


def _a_models():
    # ------------------------------------------------------------ A. models
    code, body, headers = http(PORT, "GET", "/v1/models", headers=auth())
    models = json.loads(body) if code == 200 else {}
    entry = (models.get("data") or [{}])[0]
    gate("A1 /v1/models is a one-entry OpenAI model list",
         code == 200 and models.get("object") == "list"
         and entry.get("id") == "rebar" and entry.get("object") == "model"
         and isinstance(entry.get("created"), int)
         and entry.get("owned_by") == "rebar", (code, models))

    code2, body2, _h = http(PORT, "GET", "/models", headers=auth())
    gate("A2 /models is the same list",
         code2 == 200 and json.loads(body2).get("data") == models.get("data"),
         (code2, body2[:120]))

    code, body, _h = http(PORT, "GET", "/v1/models/rebar", headers=auth())
    gate("A3 /v1/models/rebar returns the same entry",
         code == 200 and json.loads(body) == entry, (code, body[:160]))

    code, body, _h = http(PORT, "GET", "/v1/models/nope", headers=auth())
    err = error_of(body)
    gate("A4 an unknown model id is 404 model_not_found",
         code == 404 and err.get("code") == "model_not_found"
         and err.get("param") == "model"
         and err.get("type") == "invalid_request_error", (code, err))

    code, body, headers = http(PORT, "GET", "/v1/models")
    err = error_of(body)
    gate("A5 /v1/models without the key is 401 with the OpenAI envelope",
         code == 401 and err.get("type") == "authentication_error"
         and err.get("code") == "invalid_api_key"
         and bool(headers.get("WWW-Authenticate")), (code, err, headers))

    # ------------------------------------------------------ B. non-stream
    code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                               chat("hello"), auth())
    payload = json.loads(body) if code == 200 else {}
    choice = (payload.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = payload.get("usage") or {}
    gate("B1 non-stream completion has the OpenAI shape",
         code == 200
         and (headers.get("Content-Type") or "").startswith("application/json")
         and str(payload.get("id", "")).startswith("chatcmpl-")
         and payload.get("object") == "chat.completion"
         and isinstance(payload.get("created"), int)
         and payload.get("model") == "rebar"
         and choice.get("index") == 0
         and msg.get("role") == "assistant"
         and isinstance(msg.get("content"), str) and msg.get("content")
         and choice.get("finish_reason") == "stop",
         (code, list(payload), choice.get("finish_reason")))
    gate("B2 usage carries prompt/completion/total, total is the sum",
         isinstance(usage.get("prompt_tokens"), int)
         and isinstance(usage.get("completion_tokens"), int)
         and usage.get("total_tokens") == usage.get("prompt_tokens")
         + usage.get("completion_tokens"), usage)
    rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    reasoning_bytes = len((msg.get("reasoning_content") or "").encode("utf-8"))
    answer_bytes = len((msg.get("content") or "").encode("utf-8"))
    gate("B3 completion includes reasoning: reasoning_tokens is the reasoning "
         "bytes and completion is answer plus reasoning",
         isinstance(rtok, int) and rtok == reasoning_bytes
         and usage.get("completion_tokens") == answer_bytes + reasoning_bytes,
         (rtok, reasoning_bytes, answer_bytes, usage))
    answer = msg.get("content")

    code, body, _h = http(PORT, "POST", "/v1/chat/completions",
                          chat("hello", model="some-other-model"), auth())
    echoed = json.loads(body).get("model") if code == 200 else None
    gate("B3 an unknown chat model value is echoed, as documented",
         code == 200 and echoed == "some-other-model", (code, echoed))
    return answer, body, code, err, headers


def _b_non_stream(code, body, headers, answer):

    tolerated = chat(
        "hello", temperature=0.2, top_p=0.9, max_tokens=5,
        max_completion_tokens=5, n=2, stop=["\n"], user="u-1", seed=7,
        presence_penalty=0, frequency_penalty=0, logprobs=False,
        response_format={"type": "text"}, tool_choice="auto", tools=[],
        metadata={"client": "compat-test"})
    code, body, _h = http(PORT, "POST", "/v1/chat/completions",
                          tolerated, auth())
    choices = json.loads(body).get("choices") if code == 200 else None
    gate("B4 SDK fields are accepted; n>1 still returns one honest choice",
         code == 200 and isinstance(choices, list) and len(choices) == 1,
         (code, body[:200]))

    parts = {"model": "rebar", "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "developer", "content": "still be brief"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}]}
    code, body, _h = http(PORT, "POST", "/v1/chat/completions", parts, auth())
    gate("B5 system/developer/assistant roles and content parts are accepted",
         code == 200 and json.loads(body)["choices"][0]["finish_reason"]
         == "stop", (code, body[:200]))

    bad_part = {"model": "rebar", "messages": [
        {"role": "user",
         "content": [{"type": "text", "text": 42}]}]}
    code, body, _h = http(PORT, "POST", "/v1/chat/completions", bad_part, auth())
    gate("B6 a non-string content part text is 400, not 500",
         code == 400 and error_of(body).get("type") == "invalid_request_error",
         (code, body[:200]))

    # ---------------------------------------------------------- C. stream
    code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                               chat("hello", stream=True), auth())
    frames, done, _lines = sse_frames(body)
    content = "".join(
        ((f.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
        for f in frames)
    first_delta = (frames[0].get("choices") or [{}])[0].get("delta") or {} if frames else {}
    last = (frames[-1].get("choices") or [{}])[0] if frames else {}
    gate("C1 the stream is SSE, role first, stop last, and ends with [DONE]",
         code == 200
         and (headers.get("Content-Type") or "").startswith("text/event-stream")
         and first_delta.get("role") == "assistant"
         and last.get("finish_reason") == "stop" and done,
         (code, headers.get("Content-Type"), first_delta,
          last.get("finish_reason"), done))
    gate("C2 streamed answer content equals the non-stream answer",
         bool(content) and content == answer, (content[:80], (answer or "")[:80]))
    ids = {f.get("id") for f in frames}
    gate("C3 every chunk is a chat.completion.chunk with one id",
         len(ids) == 1 and all(f.get("object") == "chat.completion.chunk"
                              for f in frames), ids)
    return body, code, done, frames, headers, ids


def _c_stream(body, frames, code, done, headers, err):

    code, body, _h = http(PORT, "POST", "/v1/chat/completions",
                          chat("hello", stream=True,
                               stream_options={"include_usage": True}), auth())
    frames, done, lines = sse_frames(body)
    usage_frames = [f for f in frames if f.get("usage")]
    gate("C4 include_usage adds one usage-only chunk before [DONE]",
         code == 200 and done and len(usage_frames) == 1
         and usage_frames[0].get("choices") == []
         and usage_frames[0]["usage"]["total_tokens"]
         == usage_frames[0]["usage"]["prompt_tokens"]
         + usage_frames[0]["usage"]["completion_tokens"]
         and lines[-1].strip() == "[DONE]",
         (code, done, usage_frames[-1:] if usage_frames else []))
    # the streamed reasoning deltas are what the usage counts as reasoning
    s_reason = "".join(
        ((f.get("choices") or [{}])[0].get("delta") or {}).get("reasoning_content") or ""
        for f in frames).encode("utf-8")
    s_answer = "".join(
        ((f.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
        for f in frames).encode("utf-8")
    s_usage = usage_frames[0]["usage"] if usage_frames else {}
    gate("C4b streamed usage counts the reasoning deltas it sent",
         s_usage.get("completion_tokens_details", {}).get("reasoning_tokens")
         == len(s_reason)
         and s_usage.get("completion_tokens") == len(s_answer) + len(s_reason),
         (len(s_reason), len(s_answer), s_usage))

    code, body, _h = http(PORT, "POST", "/v1/chat/completions",
                          chat("hello", stream=True, stream_options="x"), auth())
    frames, done, _lines = sse_frames(body)
    gate("C5 a mistyped stream_options still ends with a stop chunk and [DONE]",
         code == 200 and done
         and (frames[-1].get("choices") or [{}])[0].get("finish_reason") == "stop",
         (code, done, frames[-1:] if frames else body[:120]))

    code, body, headers = http(PORT, "POST", "/v1/chat/completions",
                               chat("hello", stream="false"), auth())
    gate("C6 the string \"false\" is not a stream",
         code == 200
         and (headers.get("Content-Type") or "").startswith("application/json")
         and json.loads(body).get("choices"), (code, headers.get("Content-Type")))

    # ---------------------------------------------------------- D. errors
    cases = [
        ("D1 malformed JSON is 400", b"{not json", 400, None),
        ("D2 missing messages is 400", {"model": "rebar"}, 400, None),
        ("D3 empty messages is 400", {"model": "rebar", "messages": []}, 400, None),
        ("D4 a non-list messages is 400",
         {"model": "rebar", "messages": "hello"}, 400, None),
        ("D5 a non-object message is 400",
         {"model": "rebar", "messages": ["hello"]}, 400, None),
    ]
    for name, payload, want, _code in cases:
        code, body, _h = http(PORT, "POST", "/v1/chat/completions", payload, auth())
        err = error_of(body)
        gate(name, code == want and err.get("type") == "invalid_request_error"
             and "message" in err and "param" in err and "code" in err,
             (code, err))

    code, body, _h = http(PORT, "POST", "/v1/chat/completions", chat(),
                          {"Authorization": "Bearer wrong"})
    err = error_of(body)
    gate("D6 a wrong key is 401 authentication_error",
         code == 401 and err.get("type") == "authentication_error"
         and err.get("code") == "invalid_api_key", (code, err))

    for method, path in (("GET", "/v1/nope"), ("POST", "/v1/nope")):
        code, body, _h = http(PORT, method, path,
                             {"x": 1} if method == "POST" else None, auth())
        err = error_of(body)
        gate("D7 %s %s is 404 with the envelope" % (method, path),
             code == 404 and err.get("type") == "not_found_error"
             and err.get("code") == "not_found", (code, err))
    return body, code, err, headers


def _d_errors(body, code, headers, err):

    code, body, headers = http(PORT, "PUT", "/v1/chat/completions",
                               chat(), auth())
    err = error_of(body)
    gate("D8 a wrong method is 405 with Allow and the envelope",
         code == 405 and headers.get("Allow")
         and err.get("type") == "method_not_allowed", (code, headers, err))

    oversized = b'{"model": "rebar", "messages": [], "pad": "' \
        + b"x" * (MAX_BODY + 1024) + b'"}'
    raw = raw_exchange(
        PORT,
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Authorization: Bearer " + KEY.encode() + b"\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(oversized)).encode() + b"\r\n\r\n"
        + oversized)
    code = int(raw.split(b" ")[1]) if raw.startswith(b"HTTP/") else 0
    err = {}
    if b"\r\n\r\n" in raw:
        head, rest = raw.split(b"\r\n\r\n", 1)
        if b"Content-Length" in head or b"chunked" in head.lower():
            try:
                err = json.loads(rest.split(b"\r\n")[0]).get("error") or {}
            except Exception:  # noqa: BLE001
                err = {}
    gate("D9 an oversized body is 413 request_too_large",
         code == 413 and err.get("code") == "request_too_large", (code, err, raw[:80]))

    # ----------------------------------------------------- E. CORS/OPTIONS
    origin = "http://127.0.0.1:5173"
    code, _body, headers = http(PORT, "OPTIONS", "/v1/chat/completions", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST"})
    allow_headers = headers.get("Access-Control-Allow-Headers") or ""
    gate("E1 loopback OPTIONS is 204 with methods and headers",
         code == 204 and headers.get("Access-Control-Allow-Origin") == origin
         and "POST" in (headers.get("Access-Control-Allow-Methods") or "")
         and "HEAD" in (headers.get("Access-Control-Allow-Methods") or "")
         and "Authorization" in allow_headers
         and "X-Rebar-Org" in allow_headers,
         (code, headers))

    code, _body, headers = http(PORT, "OPTIONS", "/v1/chat/completions",
                                headers={"Origin": "https://evil.example"})
    gate("E2 a foreign origin gets no CORS, and OPTIONS is 403",
         code == 403 and not headers.get("Access-Control-Allow-Origin"),
         (code, headers))

    code, _body, headers = http(PORT, "GET", "/v1/models", headers=dict(
        auth(), **{"Origin": origin}))
    gate("E3 a loopback origin is echoed on a normal JSON answer",
         code == 200 and headers.get("Access-Control-Allow-Origin") == origin
         and "Origin" in (headers.get("Vary") or ""), (code, headers))

    code, _body, headers = http(PORT, "POST", "/v1/chat/completions",
                                chat("hello", stream=True),
                                dict(auth(), **{"Origin": origin}))
    gate("E4 a loopback origin is echoed on the SSE answer too",
         code == 200 and headers.get("Access-Control-Allow-Origin") == origin,
         (code, headers))
    return body, code, headers


def _e_cors_options(code, headers, body):

    code, _body, headers = http(PORT, "GET", "/v1/models", headers=dict(
        auth(), **{"Origin": "https://evil.example"}))
    gate("E5 a foreign origin is never echoed",
         code == 200 and not headers.get("Access-Control-Allow-Origin"),
         (code, headers))

    # ------------------------------------------------ F. protocol details
    code, body, headers = http(PORT, "HEAD", "/v1/models", headers=auth())
    gate("F1 HEAD is GET without a body",
         code == 200 and body == b""
         and int(headers.get("Content-Length") or 0) > 0, (code, headers))

    conn = http_client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        conn.request("PUT", "/v1/chat/completions", body=json.dumps(chat()),
                     headers=dict(auth(), **{"Content-Type": "application/json"}))
        first = conn.getresponse()
        first.read()
        conn.request("GET", "/healthz")
        second = conn.getresponse()
        second.read()
        reused_405 = (first.status, second.status)
    except Exception as e:  # noqa: BLE001 - a broken connection is the failure
        reused_405 = (type(e).__name__, str(e))
    finally:
        conn.close()
    gate("F2 a connection stays usable after a 405 with an unread body",
         reused_405 == (405, 200), reused_405)

    conn = http_client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        conn.request("POST", "/v1/nope", body=b'{"a": 1}',
                     headers=dict(auth(), **{"Content-Type": "application/json"}))
        first = conn.getresponse()
        first.read()
        conn.request("GET", "/healthz")
        second = conn.getresponse()
        second.read()
        reused_404 = (first.status, second.status)
    except Exception as e:  # noqa: BLE001
        reused_404 = (type(e).__name__, str(e))
    finally:
        conn.close()
    gate("F3 a connection stays usable after a 404 with an unread body",
         reused_404 == (404, 200), reused_404)

    results = {}

    def one(i):
        stream = i % 2 == 0
        results[i] = http(PORT, "POST", "/v1/chat/completions",
                          chat("hello", stream=stream), auth())
    return one, results


def _f_protocol_details(one, results, ids):

    threads = [threading.Thread(target=one, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = set()
    for code, body, _h in results.values():
        if code == 200 and b"chat.completion" in body:
            try:
                if body.lstrip().startswith(b"data: "):
                    frames, _done, _lines = sse_frames(body)
                    ids.add(frames[0].get("id") if frames else None)
                else:
                    ids.add(json.loads(body).get("id"))
            except Exception:  # noqa: BLE001
                ids.add(None)
    gate("F4 six concurrent stream/non-stream turns all answer with unique ids",
         len(results) == 6 and all(c == 200 for c, _b, _h in results.values())
         and len(ids) == 6 and None not in ids, (sorted(
             c for c, _b, _h in results.values()), ids))


def main():
    answer, body, code, err, headers = _a_models()
    body, code, done, frames, headers, ids = _b_non_stream(code, body, headers, answer)
    body, code, err, headers = _c_stream(body, frames, code, done, headers, err)
    body, code, headers = _d_errors(body, code, headers, err)
    one, results = _e_cors_options(code, headers, body)
    _f_protocol_details(one, results, ids)

    # ------------------------------------------------- G. pending confirms
    if FASTPATH:
        history = []

        def turn(text):
            history.append({"role": "user", "content": text})
            code, body, _h = http(PORT, "POST", "/v1/chat/completions",
                                  {"model": "rebar", "messages": list(history)},
                                  auth())
            if code != 200:
                return code, {}, {}
            data = json.loads(body)
            choice = data["choices"][0]
            history.append({"role": "assistant",
                            "content": choice["message"]["content"]})
            last = (choice["message"].get("trace") or [{}])[-1]
            return code, choice, last

        c1, ch1, last1 = turn("add 2 tea to my shopping list")
        c2, ch2, last2 = turn("remove the tea from my shopping list")
        c3, ch3, last3 = turn("confirm")
        c4, ch4, last4 = turn("what is on my shopping list")
        gate("G1 a pending confirm rides the next message over HTTP",
             c1 == c2 == c3 == c4 == 200
             and last1.get("tool") == "shopping"
             and last2.get("verdict") == "pending_confirm"
             and "Confirm" in ch2["message"]["content"]
             and last3.get("tool") == "shopping"
             and last3.get("action") == "delete"
             and "Removed" in ch3["message"]["content"]
             and "nothing on record" in ch4["message"]["content"].lower(),
             (last1, last2, last3, last4,
              ch3["message"]["content"][:120],
              ch4["message"]["content"][:120]))
    else:
        skip("G1 a pending confirm rides the next message over HTTP",
             "no librebar_core.so in this checkout (set REBAR_FASTPATH_LIB)")

    # ------------------------------------------------------- H. rate limit
    rsrv = Server(REBAR_RATE_PER_MIN="1", REBAR_RATE_BURST="1")
    try:
        if not rsrv.wait_ready():
            gate("H1 the rate limit answers 429 with Retry-After", False,
                 rsrv.log_text()[-800:])
        else:
            first = http(rsrv.port, "POST", "/v1/chat/completions",
                         chat("hello"), auth())
            second = http(rsrv.port, "POST", "/v1/chat/completions",
                          chat("hello"), auth())
            err = error_of(second[1])
            gate("H1 the rate limit answers 429 with Retry-After",
                 first[0] == 200 and second[0] == 429
                 and err.get("type") == "rate_limit_error"
                 and err.get("code") == "rate_limit_exceeded"
                 and bool(second[2].get("Retry-After")),
                 (first[0], second[0], err, second[2].get("Retry-After")))
    finally:
        rsrv.stop()


main()
srv.stop()
print("\n%d passed, %d failed, %d skipped" % (PASS, FAIL, SKIP))
print("data root: %s" % TMP)
sys.exit(1 if FAIL else 0)
