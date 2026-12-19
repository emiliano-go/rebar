"""Dependency-free client for finding and validating a Rebar server.

A person who is handed ``https://rebar.example.com`` has no user session yet.
The first thing a wizard does is read that server's public discovery document
and decide whether it can be used at all: is it a Rebar, does it speak the
schema this client understands, may new people join, and which login flow is
offered? This module is that check, and it is deliberately read-only.

    from rebar_server import probe_server
    found = probe_server("https://rebar.example.com")
    print(found["server"]["name"], found["join"]["policy"])

    python3 integrations/rebar_server.py https://rebar.example.com

Discovery is unauthenticated by design, so probing never sends a credential.
A server URL is validated before it is contacted (http/https, a host, no
userinfo, no path tricks) and the document is checked against the schema,
not trusted because it parsed.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

__all__ = ["ServerDiscoveryError", "normalize_server_url", "probe_server",
           "discovery_url"]

SCHEMA = "rebar.server/1"
DEFAULT_TIMEOUT = 5.0


class ServerDiscoveryError(Exception):
    """The URL is not a usable Rebar server, or its answer is not one."""


def normalize_server_url(url):
    """A base URL without a trailing slash, or ServerDiscoveryError.

    Only http(s) with a host and no credentials: a URL with userinfo would
    put a secret in a log line, and anything else is not a server address.
    """
    value = str(url or "").strip()
    if not value:
        raise ServerDiscoveryError("a server URL is required")
    if "://" not in value:
        value = "https://" + value
    value = value.rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(value)
        parsed.port  # noqa: B018 - raises on a malformed port
    except ValueError as exc:
        raise ServerDiscoveryError("invalid server URL: %s" % exc)
    if parsed.scheme not in ("http", "https"):
        raise ServerDiscoveryError("server URL must be http or https")
    if not parsed.hostname:
        raise ServerDiscoveryError("server URL has no host")
    if parsed.username or parsed.password:
        raise ServerDiscoveryError("server URL must not carry credentials")
    if parsed.query or parsed.fragment:
        raise ServerDiscoveryError("server URL must not carry a query")
    if parsed.path not in ("", "/"):
        raise ServerDiscoveryError(
            "server URL must be an origin, not a path: discovery lives at "
            "/.well-known/rebar on the server root")
    return value


def discovery_url(server_url):
    """The well-known document for a base URL (kept off a base path)."""
    base = normalize_server_url(server_url)
    parsed = urllib.parse.urlsplit(base)
    root = "%s://%s" % (parsed.scheme, parsed.netloc)
    return root + "/.well-known/rebar"


def probe_server(server_url, timeout=DEFAULT_TIMEOUT, opener=None):
    """Fetch and validate a server's discovery document.

    Returns the document. Raises ServerDiscoveryError when the URL is
    unusable, the answer is not JSON, or the document is not a compatible
    Rebar discovery: a client that trusts any JSON would send its invite code
    to whatever answered.
    """
    url = discovery_url(server_url)
    request = urllib.request.Request(
        url, headers={"Accept": "application/json",
                      "User-Agent": "rebar-server-client/1"})
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout) as response:
            raw = response.read(256 * 1024)
    except urllib.error.HTTPError as exc:
        raise ServerDiscoveryError(
            "%s answered HTTP %s" % (url, exc.code))
    except (urllib.error.URLError, OSError) as exc:
        raise ServerDiscoveryError("cannot reach %s: %s" % (url, exc))
    try:
        doc = json.loads(raw)
    except ValueError:
        raise ServerDiscoveryError("%s did not answer JSON" % url)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ServerDiscoveryError(
            "%s is not a Rebar server (schema %r)" % (url, SCHEMA))
    if doc.get("mode") not in ("local", "server"):
        raise ServerDiscoveryError("discovery has no valid mode")
    server = doc.get("server")
    if not isinstance(server, dict) or not server.get("id"):
        raise ServerDiscoveryError("discovery has no server identity")
    join = doc.get("join")
    if not isinstance(join, dict) or join.get("policy") not in (
            "open", "invite", "closed"):
        raise ServerDiscoveryError("discovery has no valid join policy")
    if not isinstance(doc.get("limits"), dict):
        raise ServerDiscoveryError("discovery has no limits")
    return doc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip().split("\n\n")[0])
        print("usage: rebar_server.py <server-url> [--expect-orgs]")
        return 0 if argv else 2
    expect_orgs = "--expect-orgs" in argv
    urls = [part for part in argv if not part.startswith("--")]
    try:
        doc = probe_server(urls[0])
    except ServerDiscoveryError as exc:
        print("not a usable server: %s" % exc, file=sys.stderr)
        return 1
    caps = doc.get("capabilities") or {}
    if expect_orgs and not caps.get("orgs"):
        print("server does not offer organisations", file=sys.stderr)
        return 1
    print(json.dumps({
        "server": doc["server"], "mode": doc["mode"],
        "join": doc["join"], "auth": doc.get("auth"),
        "capabilities": caps, "limits": doc["limits"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
