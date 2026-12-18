"""Outbound URL guard for user-supplied addresses.

A dashboard connection or a Canvas base URL is a URL somebody typed, and the
request is made by this process: without a check, "connect to
http://169.254.169.254/latest/meta-data/" turns the server into a proxy for
whatever the host can reach. The rule is the research loop's: http(s) only,
and no loopback/private/link-local/multicast/reserved address unless the
operator allows that host explicitly.

    REBAR_ALLOWED_PRIVATE_HOSTS=localhost,127.0.0.1,canvas.internal

The host is resolved when the request is made and again for every redirect.
A DNS-rebinding race between that check and urllib's own resolution remains a
documented residual: pinning the address would break TLS verification and
virtual hosting.
"""
import ipaddress
import os
import socket
import urllib.parse
import urllib.request


def allowed_private_hosts():
    raw = os.environ.get("REBAR_ALLOWED_PRIVATE_HOSTS", "")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def guard_url(url, allow_private=None):
    """Reject a URL that is not http(s) or that points inside the host.

    `allow_private` defaults to the environment switch
    REBAR_ALLOW_PRIVATE_CONNECTIONS=1; a host named in
    REBAR_ALLOWED_PRIVATE_HOSTS is always allowed.
    """
    if allow_private is None:
        allow_private = os.environ.get(
            "REBAR_ALLOW_PRIVATE_CONNECTIONS", "") == "1"
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("refusing non-http(s) url %r" % (str(url)[:80],))
    host = parts.hostname.lower()
    if allow_private or host in allowed_private_hosts():
        return
    try:
        ips = [ipaddress.ip_address(host)]
    except ValueError:
        ips = []
        try:
            for _fam, _type, _proto, _canon, addr in socket.getaddrinfo(
                    host, parts.port or (443 if parts.scheme == "https"
                                        else 80), type=socket.SOCK_STREAM):
                ips.append(ipaddress.ip_address(addr[0]))
        except socket.gaierror as exc:
            raise ValueError("cannot resolve %s: %s" % (host, exc))
    for ip in ips:
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            raise ValueError(
                "refusing %s: %s is a private/loopback address (allow it "
                "with REBAR_ALLOWED_PRIVATE_HOSTS)" % (host, ip))


class GuardedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an address the guard would have allowed."""

    max_redirections = 5

    def __init__(self, allow_private=None):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        guard_url(newurl, allow_private=self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(req, timeout=30, allow_private=None):
    """urlopen, with the guard applied to the URL and to every redirect."""
    guard_url(req.full_url, allow_private=allow_private)
    opener = urllib.request.build_opener(GuardedRedirect(allow_private))
    return opener.open(req, timeout=timeout)
