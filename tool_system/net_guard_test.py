#!/usr/bin/env python3
"""The outbound URL guard: user-supplied addresses cannot reach the host.

The guard decides before a socket exists, but the check and the connection
must share one resolution: these gates cover the refusal rules, the DNS
answer that changes between check and connect (rebinding), redirects,
IPv4/IPv6 and the TLS name check that pinning must not break.

Run: python3 tool_system/net_guard_test.py
"""
import http.server
import os
import ssl
import sys
import threading
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_guard  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


def refused(url, **kw):
    try:
        net_guard.guard_url(url, **kw)
        return False, "allowed"
    except ValueError as exc:
        return True, str(exc)


# --- 1. the refusal rules --------------------------------------------------
for url in ("http://127.0.0.1:8080/v1",
            "http://localhost:8791/healthz",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:9000/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "ftp://example.com/x",
            "file:///etc/passwd"):
    ok, why = refused(url)
    gate("refused %s" % url, ok, why)

os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "localhost"
try:
    ok, why = refused("http://localhost:8888/search")
    gate("an explicitly allowed private host passes", not ok, why)
finally:
    os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)

os.environ["REBAR_ALLOW_PRIVATE_CONNECTIONS"] = "1"
try:
    ok, why = refused("http://127.0.0.1:8888/")
    gate("the operator switch allows private addresses", not ok, why)
finally:
    os.environ.pop("REBAR_ALLOW_PRIVATE_CONNECTIONS", None)

# --- 2. resolve once, validate every address -------------------------------
real_getaddrinfo = net_guard.socket.getaddrinfo
real_socket_getaddrinfo = net_guard.socket.getaddrinfo


def fake_resolver(answer):
    calls = []

    def resolve(host, port, *a, **kw):
        calls.append((host, port))
        ips = answer[min(len(calls) - 1, len(answer) - 1)]
        return [(net_guard.socket.AF_INET, net_guard.socket.SOCK_STREAM,
                 6, "", (ip, port)) for ip in ips]
    return resolve, calls


try:
    resolve, _calls = fake_resolver([["93.184.216.34", "10.0.0.5"]])
    net_guard.socket.getaddrinfo = resolve
    ok, why = refused("http://mixed.example/")
    gate("a mixed public/private answer is refused", ok, why)
finally:
    net_guard.socket.getaddrinfo = real_getaddrinfo


class _Echo(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_GET(self):  # noqa: N802 - the stdlib name
        _Echo.hits.append(self.path)
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _AuthEcho(_Echo):
    seen_auth = []

    def do_GET(self):  # noqa: N802
        _AuthEcho.seen_auth.append(self.headers.get("Authorization"))
        super().do_GET()


def _serve(handler, family=None):
    if family is None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    else:
        class _Srv(http.server.ThreadingHTTPServer):
            address_family = family
        srv = _Srv(("::1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# --- 3. DNS rebinding: the answer at connect time cannot win --------------
server = _serve(_Echo)
port = server.server_address[1]
try:
    resolve, calls = fake_resolver([["93.184.216.34"], ["127.0.0.1"]])
    net_guard.socket.getaddrinfo = resolve
    try:
        net_guard.open_url(
            urllib.request.Request("http://rebind.test:%d/" % port),
            timeout=5)
        outcome = "connected"
    except ValueError as exc:
        outcome = str(exc)
    except OSError as exc:
        outcome = str(exc)
    gate("a rebound private answer is refused at connect time",
         "127.0.0.1" in outcome and "refusing" in outcome, outcome)
    gate("the rebinding server was never contacted", _Echo.hits == [],
         _Echo.hits)
    gate("the name was resolved for the check and for the pin", len(calls) == 2,
         calls)
finally:
    net_guard.socket.getaddrinfo = real_getaddrinfo
    server.shutdown()

# --- 4. the pin: connect uses the validated address, never the resolver ---
server = _serve(_Echo)
port = server.server_address[1]
os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "localhost"
real_connect = net_guard._connect_validated
recorded = []
try:
    resolve, calls = fake_resolver([["127.0.0.1"]])
    net_guard.socket.getaddrinfo = resolve

    def spy(addresses, timeout, source_address=None):
        recorded.append([sa[0] for _fam, sa in addresses])
        before = len(calls)
        sock = real_connect(addresses, timeout, source_address)
        recorded.append(["resolved-during-connect"] if len(calls) != before
                        else ["no-resolution-during-connect"])
        return sock
    net_guard._connect_validated = spy
    with net_guard.open_url(
            urllib.request.Request("http://localhost:%d/pinned" % port),
            timeout=5) as resp:
        body = resp.read()
    gate("an allowed local server answers over the pinned path", body == b"ok",
         body)
    gate("the connection went to the validated address",
         recorded and recorded[0] == ["127.0.0.1"], recorded)
    gate("no DNS lookup happens while connecting", recorded[1] ==
         ["no-resolution-during-connect"], recorded[1])
finally:
    net_guard._connect_validated = real_connect
    net_guard.socket.getaddrinfo = real_getaddrinfo
    os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)
    server.shutdown()

# --- 5. IPv6 is validated and pinned the same way --------------------------
server6 = _serve(_Echo, family=net_guard.socket.AF_INET6)
port6 = server6.server_address[1]
os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "::1"
try:
    with net_guard.open_url(
            urllib.request.Request("http://[::1]:%d/v6" % port6),
            timeout=5) as resp:
        body6 = resp.read()
    gate("an allowed IPv6 loopback server answers", body6 == b"ok", body6)
finally:
    os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)
    server6.shutdown()
ok, why = refused("http://[::1]:%d/" % port6)
gate("IPv6 loopback with no allow is refused", ok, why)

# --- 6. redirects are revalidated, credentials are not forwarded ----------
class _Redirector(http.server.BaseHTTPRequestHandler):
    target = ""

    def do_GET(self):  # noqa: N802
        self.send_response(302)
        self.send_header("Location", _Redirector.target)
        self.end_headers()

    def log_message(self, *args):
        pass


target = _serve(_AuthEcho)
tport = target.server_address[1]
redirect = _serve(_Redirector)
rport = redirect.server_address[1]
os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "localhost,127.0.0.1"
try:
    _Redirector.target = "http://169.254.169.254/latest/meta-data/"
    _Echo.hits = []
    try:
        net_guard.open_url(
            urllib.request.Request("http://localhost:%d/start" % rport),
            timeout=5)
        outcome = "connected"
    except ValueError as exc:
        outcome = str(exc)
    gate("a redirect to a refused host is refused",
         "refusing 169.254.169.254" in outcome, outcome)
    gate("the refused redirect target was never contacted",
         _Echo.hits == [], _Echo.hits)

    _Redirector.target = "http://127.0.0.1:%d/final" % tport
    _AuthEcho.seen_auth = []
    _Echo.hits = []
    req = urllib.request.Request("http://localhost:%d/start" % rport,
                                 headers={"Authorization": "Bearer secret"})
    with net_guard.open_url(req, timeout=5) as resp:
        resp.read()
    gate("an allowed redirect is followed", _Echo.hits == ["/final"],
         _Echo.hits)
    gate("the Authorization header is dropped across origins",
         _AuthEcho.seen_auth and _AuthEcho.seen_auth[0] is None,
         _AuthEcho.seen_auth)
finally:
    os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)
    redirect.shutdown()
    target.shutdown()

# --- 7. pinning keeps TLS verification on the name ------------------------
tmp = os.path.join(os.environ.get("TMPDIR") or "/tmp", "net_guard_tls")
os.makedirs(tmp, exist_ok=True)
cert, key = os.path.join(tmp, "cert.pem"), os.path.join(tmp, "key.pem")
made = os.system(
    "openssl req -x509 -newkey rsa:2048 -nodes -days 1 "
    "-subj /CN=localhost -addext subjectAltName=DNS:localhost "
    "-keyout %s -out %s >/dev/null 2>&1" % (key, cert)) == 0
if made:
    tls = _serve(_Echo)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
    tport = tls.server_address[1]
    client = ssl.create_default_context(cafile=cert)
    real_default = ssl._create_default_https_context
    ssl._create_default_https_context = lambda: client
    os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "localhost,127.0.0.1"
    try:
        with net_guard.open_url(
                urllib.request.Request("https://localhost:%d/tls" % tport),
                timeout=5) as resp:
            gate("HTTPS verifies the real host name while pinned",
                 resp.read() == b"ok", "")
        try:
            net_guard.open_url(
                urllib.request.Request("https://127.0.0.1:%d/tls" % tport),
                timeout=5)
            mismatch = "connected"
        except Exception as exc:  # noqa: BLE001 - any failure proves the check
            mismatch = "%s: %s" % (type(exc).__name__, exc)
        gate("a certificate for another name is still rejected",
             "CERTIFICATE_VERIFY_FAILED" in mismatch
             or "certificate verify failed" in mismatch.lower(), mismatch)
    finally:
        ssl._create_default_https_context = real_default
        os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)
        tls.shutdown()
else:
    gate("TLS test certificate generated", False, "openssl unavailable")

print("NET-GUARD %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
