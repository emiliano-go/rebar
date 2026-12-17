"""Warm-up gates: the decoder loads off the request path and says so.

The property under test is the one a cold start is judged by: /healthz must
answer while the warm-up is still paying for torch, a turn must work in that
window, and a warm-up that cannot load must leave the service exactly as
healthy as it was before there was one.

Two levels, because two different things can break. The state machine is
checked in-process with a fake decoder (deterministic: a blocked warm), and
the HTTP answer is checked against a real rebar-api process.

Run with the venv python:
    REBAR_TOTEM=0 python tool_system/decoder_warm_test.py
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_TICK"] = "0"
TMP = tempfile.mkdtemp(prefix="rebar_warm_")
os.environ["REBAR_DATA_ROOT"] = os.path.join(TMP, "unit")
PY = sys.executable
KEY = "warmtestkey"
PROD_CKPT = "/data/ornith-byte/xctx/s2r32k/s2r32k-ptraux.pt"

PASS = 0
FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:300]))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, headers=None, timeout=60):
    """(code, bytes, headers). Never raises: a connection error is code 0."""
    url = "http://127.0.0.1:%d%s" % (port, path)
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers or {})
    except Exception as e:
        return 0, str(e).encode(), {}


def auth():
    return {"Authorization": "Bearer %s" % KEY}


def turn(text):
    return {"model": "rebar", "messages": [{"role": "user", "content": text}]}


class Server:
    """A real rebar-api process with its own data root and port."""

    def __init__(self, name, **env_extra):
        self.port = free_port()
        self.root = os.path.join(TMP, name)
        os.makedirs(self.root, exist_ok=True)
        self.log = os.path.join(TMP, name + ".log")
        self._logfh = open(self.log, "wb")
        env = dict(os.environ)
        env.update({"REBAR_DATA_ROOT": self.root,
                    "REBAR_API_PORT": str(self.port),
                    "REBAR_API_KEY": KEY,
                    "REBAR_TOTEM": "0", "REBAR_TICK": "0"})
        env.update({k: str(v) for k, v in env_extra.items()})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._logfh, stderr=subprocess.STDOUT, cwd=HERE)

    def health(self):
        code, body, _ = http(self.port, "GET", "/healthz", timeout=2)
        try:
            return code, json.loads(body)
        except Exception:
            return code, {}

    def wait_ready(self, seconds=30):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _ = self.health()
            if code == 200:
                return True
            time.sleep(0.05)
        return False

    def wait_decoder(self, want, seconds=30):
        deadline = time.time() + seconds
        while time.time() < deadline:
            _, h = self.health()
            if h.get("decoder") == want:
                return h
            time.sleep(0.02)
        return None

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._logfh.close()


# ------------------------------------------------- state machine, in-process
import rebar_api  # noqa: E402
import api_runtime  # noqa: E402

gate("S1 a decoder that was never warmed reports unavailable",
     rebar_api.decoder_state()["state"] == "unavailable",
     rebar_api.decoder_state())

real = sys.modules.get("intent_decoder")
release = threading.Event()
reached = threading.Event()


class SlowFake:
    def available(self):
        return True

    def warm(self):
        reached.set()
        release.wait(10)
        return 123.4


sys.modules["intent_decoder"] = SlowFake()
try:
    t = threading.Thread(target=api_runtime._warm_decoder, daemon=True)
    t.start()
    gate("S2 a running warm-up is reported as loading",
         reached.wait(5) and rebar_api.decoder_state()["state"] == "loading",
         rebar_api.decoder_state())
    release.set()
    t.join(10)
    st = rebar_api.decoder_state()
    gate("S3 a finished warm-up is reported as warm with its cost",
         st["state"] == "warm" and st["ms"] == 123.4, st)
finally:
    release.set()


class BrokenFake:
    def available(self):
        return True

    def warm(self):
        raise RuntimeError("no weights")


sys.modules["intent_decoder"] = BrokenFake()
api_runtime._warm_decoder()
gate("S4 a warm-up that raises degrades to unavailable",
     rebar_api.decoder_state()["state"] == "unavailable",
     rebar_api.decoder_state())


class MissingFake:
    def available(self):
        return False

    def warm(self):
        raise AssertionError("warm() must not run when the weights are absent")


sys.modules["intent_decoder"] = MissingFake()
api_runtime._warm_decoder()
gate("S5 a missing checkpoint degrades to unavailable without loading",
     rebar_api.decoder_state()["state"] == "unavailable",
     rebar_api.decoder_state())
if real is not None:
    sys.modules["intent_decoder"] = real
else:
    sys.modules.pop("intent_decoder", None)

# ------------------------------------------------------------ HTTP answers
# The warm HTTP gates need a real checkpoint. The unit gates above already
# cover the state machine, so an absent checkpoint skips rather than fails.
if os.path.exists(PROD_CKPT):
    srv = Server("warm", REBAR_DECODER="1", REBAR_INTENT_CKPT=PROD_CKPT)
    try:
        gate("H1 the server answers /healthz at once", srv.wait_ready())
        # The turn is sent in the loading window on purpose: the warm-up must
        # not block a request that does not need the decoder.
        _, h = srv.health()
        code, body, _ = http(srv.port, "POST", "/v1/chat/completions",
                            turn("hello"), auth())
        gate("H2 a turn works while the warm-up is still running",
             h.get("decoder") in ("loading", "warm") and code == 200,
             (h.get("decoder"), code, body[:120]))
        h = srv.wait_decoder("warm")
        gate("H3 /healthz reports warm with the measured cost",
             h is not None and isinstance(h.get("decoder_ms"), (int, float)),
             h)
    finally:
        srv.stop()
else:
    print("SKIP H1-H3 %s is not on this host" % PROD_CKPT)

srv = Server("missing", REBAR_DECODER="1",
             REBAR_INTENT_CKPT=os.path.join(TMP, "nope.pt"))
try:
    gate("H4 a missing checkpoint leaves the API healthy",
         srv.wait_ready() and srv.wait_decoder("unavailable") is not None)
    code, body, _ = http(srv.port, "POST", "/v1/chat/completions",
                        turn("hello"), auth())
    gate("H5 a turn still answers with no decoder", code == 200,
         (code, body[:120]))
finally:
    srv.stop()

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
