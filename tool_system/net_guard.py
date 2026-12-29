"""Outbound URL guard for user-supplied addresses.

A dashboard connection or a Canvas base URL is a URL somebody typed, and the
request is made by this process: without a check, "connect to
http://169.254.169.254/latest/meta-data/" turns the server into a proxy for
whatever the host can reach. The rule is the research loop's: http(s) only,
and no loopback/private/link-local/multicast/reserved address unless the
operator allows that host explicitly.

    REBAR_ALLOWED_PRIVATE_HOSTS=localhost,127.0.0.1,canvas.internal
    REBAR_ALLOW_PRIVATE_CONNECTIONS=1        # allow every private address

The check and the connection share one resolution. `resolve_host` resolves
the name once, validates every address it got, and returns them; the pinned
HTTP(S) connection classes below connect to exactly those sockets and never
ask the resolver again. The Host header, the TLS SNI name and the certificate
check still use the original name, so virtual hosting and TLS verification
are unchanged while a second, attacker-controlled DNS answer cannot move the
connection. Every redirect is re-resolved and re-validated the same way, and
a redirect to another origin drops the request's Authorization/Cookie
headers instead of forwarding the credential.
"""
import http.client
import ipaddress
import os
import socket
import threading
import time
import urllib.parse
import urllib.request


RESOLVE_CACHE_SECONDS = 60.0
_RESOLVE_CACHE_MAX = 512
_RESOLVE_CACHE = {}
_RESOLVE_CACHE_LOCK = threading.Lock()


def allowed_private_hosts():
    raw = os.environ.get("REBAR_ALLOWED_PRIVATE_HOSTS", "")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def _allow_private(allow_private):
    if allow_private is None:
        return os.environ.get("REBAR_ALLOW_PRIVATE_CONNECTIONS", "") == "1"
    return bool(allow_private)


def _refused(ip):
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def _family(ip):
    return socket.AF_INET6 if ip.version == 6 else socket.AF_INET


def resolve_host(host, port, allow_private=None, allow_address=None):
    """Resolve `host` once and return validated ``(family, sockaddr)`` pairs.

    Every address the name resolves to is checked, not only the one that is
    used: a mixed answer (one public, one private) is refused. A host named
    in REBAR_ALLOWED_PRIVATE_HOSTS, the operator switch, or an `allow_address`
    callback for that address is allowed through. Raises ValueError for a
    name that cannot be resolved or an address that is refused.
    """
    allow_private = _allow_private(allow_private)
    host = str(host or "").strip().lower()
    if not host:
        raise ValueError("no host to resolve")
    allowed_name = host in allowed_private_hosts()
    cache_key = None
    if allow_address is None:
        cache_key = (host, port, allow_private, allowed_name)
        now = time.monotonic()
        with _RESOLVE_CACHE_LOCK:
            cached = _RESOLVE_CACHE.get(cache_key)
            if cached is not None:
                expires, addresses = cached
                if expires > now:
                    return list(addresses)
                _RESOLVE_CACHE.pop(cache_key, None)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        infos = [(_family(literal), (str(literal), int(port), 0, 0)
                  if literal.version == 6 else (str(literal), int(port)))]
    else:
        try:
            raw = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError("cannot resolve %s: %s" % (host, exc))
        infos = []
        for family, _type, _proto, _canon, sockaddr in raw:
            if family in (socket.AF_INET, socket.AF_INET6):
                infos.append((family, sockaddr))
    if not infos:
        raise ValueError("cannot resolve %s: no addresses" % host)
    seen, out = set(), []
    for family, sockaddr in infos:
        addr = sockaddr[0]
        if addr in seen:
            continue
        seen.add(addr)
        ip = ipaddress.ip_address(addr)
        if _refused(ip) and not allow_private and not allowed_name:
            if not (allow_address and allow_address(ip, host)):
                raise ValueError(
                    "refusing %s: %s is a private/loopback address (allow it "
                    "with REBAR_ALLOWED_PRIVATE_HOSTS)" % (host, ip))
        out.append((family, sockaddr))
    if cache_key is not None and literal is None:
        now = time.monotonic()
        with _RESOLVE_CACHE_LOCK:
            if len(_RESOLVE_CACHE) >= _RESOLVE_CACHE_MAX:
                for key in [k for k, (exp, _) in _RESOLVE_CACHE.items() if exp <= now]:
                    _RESOLVE_CACHE.pop(key, None)
                if len(_RESOLVE_CACHE) >= _RESOLVE_CACHE_MAX:
                    oldest = min(_RESOLVE_CACHE, key=lambda k: _RESOLVE_CACHE[k][0])
                    _RESOLVE_CACHE.pop(oldest, None)
            _RESOLVE_CACHE[cache_key] = (now + RESOLVE_CACHE_SECONDS, tuple(out))
    return out


def _host_port(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("refusing non-http(s) url %r" % (str(url)[:80],))
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.hostname, port


def guard_url(url, allow_private=None, allow_address=None):
    """Reject a URL that is not http(s) or that points inside the host.

    `allow_private` defaults to the environment switch
    REBAR_ALLOW_PRIVATE_CONNECTIONS=1; a host named in
    REBAR_ALLOWED_PRIVATE_HOSTS is always allowed, and `allow_address(ip,
    host)` can allow one address (the dashboard's host/CIDR allowlist).
    """
    host, port = _host_port(url)
    resolve_host(host, port, allow_private=allow_private,
                 allow_address=allow_address)


def _connect_validated(addresses, timeout, source_address=None):
    """Connect to one of the already-validated addresses, never re-resolve."""
    last = None
    for family, sockaddr in addresses:
        sock = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError as exc:
            last = exc
            if sock is not None:
                sock.close()
    raise last or OSError("no validated address to connect to")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection whose socket goes to a validated address."""

    _pinned_addresses = ()

    def connect(self):
        if self._tunnel_host:
            raise OSError("proxied connections are not supported by the "
                          "guarded fetch")
        self.sock = _connect_validated(self._pinned_addresses, self.timeout,
                                      self.source_address)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to an address but verifying the real name.

    The socket goes to the validated IP; `server_hostname` stays the URL's
    host, so SNI and the certificate check are exactly the unguarded ones.
    """

    _pinned_addresses = ()

    def connect(self):
        if self._tunnel_host:
            raise OSError("proxied connections are not supported by the "
                          "guarded fetch")
        sock = _connect_validated(self._pinned_addresses, self.timeout,
                                  self.source_address)
        self.sock = self._context.wrap_socket(sock,
                                             server_hostname=self.host)


def _pinned_class(base, addresses):
    return type("Pinned" + base.__name__, (base,),
                {"_pinned_addresses": tuple(addresses)})


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, allow_private=None, allow_address=None):
        super().__init__()
        self.allow_private = allow_private
        self.allow_address = allow_address

    def http_open(self, req):
        host, port = _host_port(req.full_url)
        addresses = resolve_host(host, port,
                                 allow_private=self.allow_private,
                                 allow_address=self.allow_address)
        return self.do_open(
            _pinned_class(_PinnedHTTPConnection, addresses), req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, allow_private=None, allow_address=None):
        super().__init__()
        self.allow_private = allow_private
        self.allow_address = allow_address

    def https_open(self, req):
        host, port = _host_port(req.full_url)
        addresses = resolve_host(host, port,
                                 allow_private=self.allow_private,
                                 allow_address=self.allow_address)
        return self.do_open(
            _pinned_class(_PinnedHTTPSConnection, addresses), req,
            context=self._context)


class GuardedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an address the guard would have allowed."""

    max_redirections = 5

    def __init__(self, allow_private=None, allow_address=None):
        self.allow_private = allow_private
        self.allow_address = allow_address

    @staticmethod
    def _origin(url):
        parts = urllib.parse.urlsplit(url)
        return (parts.scheme.lower(), (parts.hostname or "").lower(),
                parts.port or (443 if parts.scheme.lower() == "https"
                               else 80))

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        guard_url(newurl, allow_private=self.allow_private,
                  allow_address=self.allow_address)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and self._origin(req.full_url) != self._origin(
                newurl):
            # a credential for the old origin is not a credential for the
            # new one: never forward it across a redirect
            for name in ("Authorization", "Cookie", "Proxy-Authorization"):
                new.remove_header(name)
        return new


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: a checked URL must not become an unchecked one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_url(req, timeout=30, allow_private=None, allow_address=None,
             follow_redirects=True):
    """urlopen, with the guard applied to the URL and to every redirect.

    The connection is pinned to the addresses validated for the request, so
    there is no window between the check and the socket. Proxies are not
    used: a proxy would resolve the name itself and the pin would be a
    fiction.
    """
    guard_url(req.full_url, allow_private=allow_private,
              allow_address=allow_address)
    redirect = (GuardedRedirect(allow_private, allow_address)
                if follow_redirects else _NoRedirect())
    opener = urllib.request.build_opener(
        _PinnedHTTPHandler(allow_private, allow_address),
        _PinnedHTTPSHandler(allow_private, allow_address),
        redirect,
        urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)
