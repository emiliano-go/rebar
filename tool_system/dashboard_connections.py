"""Generic MCP-backed dashboard connections.

A connection names one standard MCP tool, an argument object, a widget kind
and an optional field map. The organ discovers tools, calls them over stdio or
streamable HTTP, normalises the result into dashboard items and keeps a small
local cache so the dashboard opens instantly.
"""
from core_py.loud import fell_back as _fell_back
import datetime
import ipaddress
import json
import os
import re
import shlex
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import mcp_host
import net_guard

_LOCK = threading.RLock()
_CLIENTS = {}
_REFRESHING = set()
MAX_REPLY = int(os.environ.get("REBAR_MCP_MAX_REPLY",
                              str(8 * 1024 * 1024)))
MAX_TOOL_PAGES = 100
MAX_SERVERS = 32
MAX_CONNECTIONS = 256


def _http_allow():
    """Hosts or CIDRs the operator explicitly allows the dashboard to reach."""
    raw = os.environ.get("REBAR_CONNECTION_HTTP_ALLOW", "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def _allowed_address(addr, host):
    for entry in _http_allow():
        if entry.lower() == host.lower():
            return True
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


def _check_http_url(url):
    """Refuse an HTTP(S) MCP URL that could reach the dashboard's own host.

    A connection URL is typed by a dashboard user and fetched by the engine,
    so without this it is a server-side request forgery: `http://127.0.0.1:
    <engine>/...`, a cloud metadata address or any private host on the engine's
    network. Only http(s) is fetched, every resolved address is checked (not
    only the literal host), and an operator can allow a host or CIDR with
    REBAR_CONNECTION_HTTP_ALLOW when a local MCP server is intended.
    """
    parsed = urllib.parse.urlparse(str(url or ""))
    if parsed.scheme not in ("http", "https"):
        raise ValueError("MCP server URL must be http or https")
    host = parsed.hostname
    if not host:
        raise ValueError("MCP server URL needs a host")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        raise ValueError("MCP server URL has an invalid port")
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError("Could not resolve MCP server host: %s" % exc)
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if addr.is_link_local or addr.is_multicast or addr.is_reserved \
                or addr.is_unspecified:
            raise ValueError(
                "MCP server URL resolves to a refused address (%s)" % addr)
        if (addr.is_private or addr.is_loopback) \
                and not _allowed_address(addr, host):
            raise ValueError(
                "MCP server URL resolves to a private or local address (%s); "
                "set REBAR_CONNECTION_HTTP_ALLOW to allow it" % addr)
    return url

WIDGETS = ("list", "cards", "calendar", "stats")
AUTO_FIELDS = {
    "title": ("title", "name", "summary", "subject", "text", "label", "body", "description"),
    "subtitle": ("description", "body", "notes", "status", "category", "type", "author", "courseName"),
    "date": ("due_at", "dueAt", "due", "date", "start", "start_at", "end", "updated_at", "updatedAt", "created_at"),
    "url": ("url", "html_url", "web_url", "link", "href", "permalink"),
    "amount": ("amount", "value", "points_possible", "points", "count", "score", "total"),
    "id": ("id", "key", "uid", "uuid"),
}


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _paths(data_dir):
    return (os.path.join(data_dir, "connections.json"),
            os.path.join(data_dir, "connections_cache.json"))


def _atomic_write(path, obj, private=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    if private:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, path)


def _load(data_dir):
    path, _ = _paths(data_dir)
    try:
        with open(path) as fh:
            store = json.load(fh)
    except (OSError, ValueError):
        store = {}
    if not isinstance(store, dict):
        store = {}
    servers = store.get("servers") if isinstance(store.get("servers"), list) else []
    connections = store.get("connections") if isinstance(store.get("connections"), list) else []
    return {"servers": [s for s in servers if isinstance(s, dict)],
            "connections": [c for c in connections if isinstance(c, dict)]}


def _save(data_dir, store):
    path, _ = _paths(data_dir)
    _atomic_write(path, store, private=True)


def _load_cache(data_dir):
    _, path = _paths(data_dir)
    try:
        with open(path) as fh:
            cache = json.load(fh)
        return cache if isinstance(cache, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(data_dir, cache):
    _, path = _paths(data_dir)
    _atomic_write(path, cache, private=True)


def _mask_server(server):
    """Return a browser-safe description of a saved server."""
    return {
        "name": server.get("name", ""),
        "transport": server.get("transport", "stdio"),
        # A command line and a URL carry credentials as often as env does
        # (`--token ...`, `?api_key=...`), so the same rule applies to them.
        "command": _redact_text(server.get("command", "")),
        "args": _redact_argv(server.get("args") or []),
        "url": _redact_url(server.get("url", "")),
        "envKeys": sorted((server.get("env") or {}).keys()),
        "headerKeys": sorted((server.get("headers") or {}).keys()),
    }


_SECRET_WORD = ("token", "key", "secret", "password", "passwd", "auth",
                "credential", "cookie", "session")


def _redact_argv(args):
    """Redact an argument list, including the value AFTER a secret flag.

    "--api-key xyz" is two list entries: redacting each on its own hides the
    flag's name but leaves the value beside it in the clear.
    """
    out = []
    hide_next = False
    for arg in args:
        text = str(arg)
        if hide_next:
            out.append("<redacted>")
            hide_next = False
            continue
        red = _redact_text(text)
        out.append(red)
        if ("=" not in text and text.startswith("-")
                and any(w in text.lower() for w in _SECRET_WORD)):
            hide_next = True
    return out


def _redact_text(value):
    """Hide a credential-shaped value while keeping the shape readable."""
    text = str(value or "")
    text = re.sub(
        r"(?i)\b([\w-]*(?:token|key|secret|password|passwd|auth|credential)"
        r"[\w-]*)(\s*[=:]\s*|\s+)([^\s&,;]+)",
        lambda m: m.group(1) + m.group(2) + "<redacted>", text)
    text = re.sub(r"\b(?:sk-|ghp_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{8,}",
                  "<redacted>", text)
    return text


def _redact_url(value):
    """Origin and path only: userinfo and query values are credentials."""
    url = str(value or "")
    if not url:
        return ""
    try:
        parts = urllib.parse.urlsplit(url)
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        safe_q = "&".join("%s=<redacted>" % urllib.parse.quote(k)
                         for k, _v in query)
        netloc = parts.hostname or ""
        if parts.port:
            netloc += ":%d" % parts.port
        return urllib.parse.urlunsplit(
            (parts.scheme, netloc, parts.path, safe_q, ""))
    except ValueError:
        return _redact_text(url)


def _redact_obj(obj):
    """Mask values whose own key names a credential, recursively."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if any(w in str(k).lower() for w in _SECRET_WORD):
                out[str(k)] = "<redacted>"
            else:
                out[str(k)] = _redact_obj(v)
        return out
    if isinstance(obj, list):
        return [_redact_obj(v) for v in obj]
    if isinstance(obj, str):
        return _redact_text(obj)
    return obj


def state(data_dir):
    store = _load(data_dir)
    return {
        "servers": [_mask_server(s) for s in store["servers"]],
        "connections": [{
            "id": c.get("id", ""),
            "name": c.get("name", ""),
            "title": c.get("title", ""),
            "server": c.get("server", ""),
            "tool": c.get("tool", ""),
            "args": _redact_obj(c.get("args")) if isinstance(c.get("args"), dict) else {},
            "widget": c.get("widget", "list"),
            "mapping": c.get("mapping") if isinstance(c.get("mapping"), dict) else {},
            "refreshSeconds": c.get("refreshSeconds", 300),
            "updatedAt": c.get("updatedAt", ""),
        } for c in store["connections"]],
    }


def _server_config(data_dir, incoming=None, name=""):
    store = _load(data_dir)
    cfg = incoming if isinstance(incoming, dict) and incoming else None
    if cfg is None:
        for server in store["servers"]:
            if server.get("name") == name:
                cfg = server
                break
    if cfg is None:
        raise ValueError("choose or define an MCP server first")
    transport = str(cfg.get("transport") or "stdio").lower()
    if transport in ("http", "streamable-http", "streamable_http"):
        transport = "http"
    out = {
        "name": str(cfg.get("name") or name or "mcp").strip()[:64],
        "transport": transport,
    }
    if transport == "stdio":
        command = cfg.get("command")
        if isinstance(command, str):
            if command.strip() == "":
                raise ValueError("MCP server command is required")
        elif isinstance(command, list):
            command = " ".join(str(x) for x in command)
        else:
            raise ValueError("MCP server command is required")
        out["command"] = command
        args = cfg.get("args")
        if isinstance(args, str) and args.strip():
            try:
                args = json.loads(args)
            except ValueError:
                args = shlex.split(args)
        out["args"] = [str(a) for a in args] if isinstance(args, list) else []
        env = cfg.get("env")
        if isinstance(env, str) and env.strip():
            env = _json_object(env, "env")
        out["env"] = env if isinstance(env, dict) else {}
    else:
        url = str(cfg.get("url") or "").strip()
        if not url:
            raise ValueError("MCP server URL is required")
        out["url"] = _check_http_url(url)
        headers = cfg.get("headers")
        if isinstance(headers, str) and headers.strip():
            headers = _json_object(headers, "headers")
        out["headers"] = headers if isinstance(headers, dict) else {}
    return out


def _json_object(value, name):
    try:
        parsed = json.loads(value)
    except ValueError:
        raise ValueError("%s must be a JSON object" % name)
    if not isinstance(parsed, dict):
        raise ValueError("%s must be a JSON object" % name)
    return parsed


class _HttpMcp:
    """Minimal streamable-HTTP MCP client (JSON or SSE responses)."""

    def __init__(self, url, headers=None, timeout=30):
        self.url = url
        self.headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.timeout = timeout
        self.session = ""
        self._id = 0
        self.protocol = "2025-03-26"
        self._post("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "rebar-dashboard", "version": "0.1.0"},
        }, notify=False)
        self._post("notifications/initialized", {}, notify=True)

    def _post(self, method, params, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            self._id += 1
            msg["id"] = self._id
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "rebar-dashboard/1.0",
            **self.headers,
        }
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(
            self.url, data=json.dumps(msg).encode(), headers=headers, method="POST")
        # Re-checked per request: the name was resolved once when the server was
        # configured, and DNS can answer differently later (rebinding).
        _check_http_url(self.url)
        try:
            with net_guard.open_url(
                    req, timeout=self.timeout, allow_private=False,
                    allow_address=_allowed_address,
                    follow_redirects=False) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session = sid
                if notify:
                    return None
                ctype = resp.headers.get("Content-Type", "")
                raw = resp.read(MAX_REPLY + 1)
                if len(raw) > MAX_REPLY:
                    raise ValueError("MCP HTTP reply is larger than %d bytes"
                                     % MAX_REPLY)
                body = raw.decode("utf-8", "replace")
                if "text/event-stream" in ctype:
                    for line in body.splitlines():
                        if line.startswith("data:"):
                            try:
                                data = json.loads(line[5:].strip())
                            except ValueError:
                                continue
                            if isinstance(data, dict) and data.get("id") == msg["id"]:
                                if "error" in data:
                                    raise ValueError(str(data["error"]))
                                return data.get("result")
                    return None
                data = json.loads(body) if body else {}
                if isinstance(data, dict) and "error" in data:
                    raise ValueError(str(data["error"]))
                return data.get("result") if isinstance(data, dict) else data
        except urllib.error.HTTPError as exc:
            detail = ""
            challenge = exc.headers.get("WWW-Authenticate", "") if exc.headers else ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:
                _fell_back()
                pass
            if exc.code == 401 and "oauth" in challenge.lower():
                raise ValueError(
                    "MCP HTTP 401: this server requires OAuth authorization. "
                    "Use a server/token that accepts a static Authorization header, "
                    "or connect the app through the Plugins account flow.")
            if 300 <= exc.code < 400:
                raise ValueError(
                    "MCP HTTP %d: redirects are not followed" % exc.code)
            raise ValueError("MCP HTTP %d%s" % (exc.code, (": " + detail) if detail else ""))
        except urllib.error.URLError as exc:
            raise ValueError("Could not reach MCP server: %s" % exc.reason)

    def tools_list(self):
        tools = []
        cursor = None
        for _page in range(MAX_TOOL_PAGES):
            result = self._post("tools/list", {} if cursor is None else {"cursor": cursor}) or {}
            batch = result.get("tools") or []
            if not isinstance(batch, list):
                raise ValueError("MCP HTTP server returned a non-list tools field")
            tools.extend(batch)
            cursor = result.get("nextCursor")
            if not cursor:
                return tools
        raise ValueError("MCP HTTP server kept paginating tools/list past %d "
                         "pages" % MAX_TOOL_PAGES)

    def call_tool(self, name, arguments):
        return self._post("tools/call", {
            "name": name, "arguments": arguments or {}}) or {}

    def close(self):
        self.session = ""


def _client_for(server):
    key = json.dumps(server, sort_keys=True)
    with _LOCK:
        client = _CLIENTS.get(key)
        if client is not None:
            return client
    if server["transport"] == "stdio":
        command = server["command"]
        if server.get("args"):
            command = [shlex.split(command)[0], *shlex.split(command)[1:], *server["args"]]
        client = mcp_host.StdioClient(
            server.get("name") or "mcp", command, server.get("env"), timeout=30)
        client.connect()
    else:
        client = _HttpMcp(server["url"], server.get("headers"), timeout=30)
    # The check above ran without the lock held, so two callers can both
    # build a client for one server. The second one to publish must close
    # what it built (a child process, for stdio) instead of overwriting the
    # first: the overwritten client would never be reachable, and so never
    # closed.
    old = None
    with _LOCK:
        current = _CLIENTS.get(key)
        if current is not None:
            old = client
            client = current
        else:
            if len(_CLIENTS) >= MAX_SERVERS:
                old_key = next(iter(_CLIENTS))
                old = _CLIENTS.pop(old_key)
            _CLIENTS[key] = client
    if old is not None:
        try:
            old.close()
        except Exception:
            _fell_back()
            pass
    return client


def _drop_client(server):
    key = json.dumps(server, sort_keys=True)
    with _LOCK:
        client = _CLIENTS.pop(key, None)
    if client is not None:
        try:
            client.close()
        except Exception:
            _fell_back()
            pass


def _prune_clients(store):
    """Close MCP clients whose server is no longer saved.

    Each client is a child process (stdio) or a session (HTTP). A dashboard
    that kept one per configuration ever tried would leak a process per edit,
    so a save/delete that drops a server also drops its client.
    """
    active = {json.dumps(s, sort_keys=True) for s in store.get("servers") or []}
    with _LOCK:
        gone = [(k, c) for k, c in _CLIENTS.items() if k not in active]
        for k, _c in gone:
            _CLIENTS.pop(k, None)
    for _k, client in gone:
        try:
            client.close()
        except Exception:
            _fell_back()
            pass


def _list_tools(server):
    client = _client_for(server)
    try:
        return client.tools_list()
    except Exception:
        _drop_client(server)
        raise


def _call_tool(server, tool, args):
    client = _client_for(server)
    try:
        return client.call_tool(tool, args)
    except Exception:
        _drop_client(server)
        raise


def discover(data_dir, server_in):
    server = _server_config(data_dir, server_in)
    tools = _list_tools(server)
    return {
        "server": _mask_server(server),
        "tools": [{
            "name": t.get("name", ""),
            "description": t.get("description", ""),
            "inputSchema": t.get("inputSchema") or {"type": "object", "properties": {}},
            "outputSchema": t.get("outputSchema"),
        } for t in tools if isinstance(t, dict) and t.get("name")],
    }


def _result_payload(result):
    if not isinstance(result, dict):
        return result
    if result.get("isError"):
        text = ""
        for block in result.get("content") or []:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                text += block["text"] + "\n"
        raise ValueError("MCP tool error: %s" % (text.strip() or "tool returned an error"))
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    blocks = result.get("content")
    if isinstance(blocks, list):
        texts = [b.get("text") for b in blocks
                 if isinstance(b, dict) and isinstance(b.get("text"), str)]
        text = "\n".join(texts).strip()
        if text:
            try:
                return json.loads(text)
            except ValueError:
                return text
    return result


def _as_items(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, str):
        return [{"title": payload}]
    if isinstance(payload, dict):
        for key in ("items", "results", "data", "records", "nodes", "issues",
                    "events", "messages", "entries", "courses", "tasks"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                nested = _as_items(value)
                if nested:
                    return nested
        return [payload]
    if payload is None:
        return []
    return [{"title": str(payload)}]


def _get_path(obj, path):
    cur = obj
    for part in str(path).split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            cur = cur[idx] if 0 <= idx < len(cur) else None
        else:
            return None
    if isinstance(cur, (dict, list)):
        return None
    return cur


def _pick(item, field, mapping):
    path = mapping.get(field)
    if isinstance(path, str) and path.strip():
        return _get_path(item, path.strip())
    for key in AUTO_FIELDS.get(field, ()):
        value = _get_path(item, key)
        if value not in (None, ""):
            return value
    return None


def normalize(payload, mapping=None):
    mapping = mapping if isinstance(mapping, dict) else {}
    items = []
    for raw in _as_items(payload):
        obj = raw if isinstance(raw, dict) else {"title": str(raw)}
        title = _pick(obj, "title", mapping)
        subtitle = _pick(obj, "subtitle", mapping)
        date = _pick(obj, "date", mapping)
        url = _pick(obj, "url", mapping)
        amount = _pick(obj, "amount", mapping)
        ident = _pick(obj, "id", mapping)
        items.append({
            "id": str(ident) if ident is not None else "",
            "title": str(title) if title not in (None, "") else "Untitled",
            "subtitle": str(subtitle) if subtitle not in (None, "") else "",
            "date": str(date) if date not in (None, "") else "",
            "url": str(url) if url not in (None, "") else "",
            "amount": amount if isinstance(amount, (int, float)) else None,
        })
    return items[:100]


def _fetch_connection(data_dir, store, connection, refresh=False):
    server = _server_config(data_dir, None, connection.get("server", ""))
    args = connection.get("args") if isinstance(connection.get("args"), dict) else {}
    raw = _call_tool(server, connection.get("tool", ""), args)
    payload = _result_payload(raw)
    items = normalize(payload, connection.get("mapping"))
    return items


def _refresh_one(data_dir, connection, refresh=True):
    cache = _load_cache(data_dir)
    key = connection.get("id", "")
    try:
        store = _load(data_dir)
        items = _fetch_connection(data_dir, store, connection, refresh=refresh)
        cache[key] = {
            "items": items,
            "error": "",
            "fetchedAt": time.time(),
        }
    except Exception as exc:
        _fell_back()
        previous = cache.get(key) or {}
        cache[key] = {
            "items": previous.get("items") or [],
            "error": str(exc),
            "fetchedAt": previous.get("fetchedAt", 0),
        }
    with _LOCK:
        try:
            _save_cache(data_dir, cache)
        finally:
            # A failed write (a full disk) must not leave the key behind:
            # the connection would then never refresh again in this process.
            _REFRESHING.discard(key)
    return cache.get(key) or {}


def _background_refresh(data_dir, connection):
    key = connection.get("id", "")
    with _LOCK:
        if key in _REFRESHING:
            return
        _REFRESHING.add(key)
    threading.Thread(
        target=_refresh_one, args=(data_dir, connection, True),
        daemon=True, name="rebar-conn-refresh").start()


def feed(data_dir, refresh=False):
    store = _load(data_dir)
    cache = _load_cache(data_dir)
    out = []
    # One request must not serialise every connection's network timeout:
    # refresh a few inline and let the rest arrive on the next poll.
    budget = 4
    for connection in store["connections"]:
        key = connection.get("id", "")
        entry = cache.get(key) or {}
        ttl = connection.get("refreshSeconds")
        ttl = float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else 300.0
        age = time.time() - float(entry.get("fetchedAt") or 0)
        cached = entry.get("fetchedAt") is not None and age < ttl
        if refresh or entry.get("fetchedAt") is None:
            if budget > 0:
                budget -= 1
                entry = _refresh_one(data_dir, connection, refresh=True)
                cached = False
            else:
                _background_refresh(data_dir, connection)
        elif not cached:
            _background_refresh(data_dir, connection)
        out.append({
            "id": key,
            "name": connection.get("name", ""),
            "title": connection.get("title") or connection.get("name") or "Connection",
            "widget": connection.get("widget", "list"),
            "server": connection.get("server", ""),
            "tool": connection.get("tool", ""),
            "items": entry.get("items") or [],
            "error": entry.get("error", ""),
            "fetchedAt": float(entry.get("fetchedAt") or 0),
            "cached": cached,
        })
    return {"connections": out}


def test(data_dir, draft):
    server = _server_config(data_dir, draft.get("serverConfig") or draft.get("server"),
                            draft.get("server") if isinstance(draft.get("server"), str) else "")
    tool = str(draft.get("tool") or "").strip()
    if not tool:
        raise ValueError("choose a tool to call")
    args = draft.get("args")
    if isinstance(args, str) and args.strip():
        args = _json_object(args, "arguments")
    if not isinstance(args, dict):
        args = {}
    raw = _call_tool(server, tool, args)
    payload = _result_payload(raw)
    items = normalize(payload, draft.get("mapping"))
    return {"server": _mask_server(server), "tool": tool, "items": items,
            "count": len(items)}


def save(data_dir, draft):
    name = str(draft.get("title") or draft.get("name") or "").strip()
    if not name:
        raise ValueError("give the connection a name")
    tool = str(draft.get("tool") or "").strip()
    if not tool:
        raise ValueError("choose a tool")
    widget = str(draft.get("widget") or "list").lower()
    if widget not in WIDGETS:
        raise ValueError("widget must be one of %s" % ", ".join(WIDGETS))
    server_cfg = draft.get("serverConfig")
    server_name = str(draft.get("server") or "").strip()
    store = _load(data_dir)
    if isinstance(server_cfg, dict) and server_cfg:
        cfg = _server_config(data_dir, server_cfg,
                             server_cfg.get("name") or server_name)
        server_name = cfg["name"]
        replaced = False
        for index, server in enumerate(store["servers"]):
            if server.get("name") == server_name:
                store["servers"][index] = cfg
                replaced = True
                break
        if not replaced:
            if len(store["servers"]) >= MAX_SERVERS:
                raise ValueError("too many saved MCP servers (limit %d)"
                                 % MAX_SERVERS)
            store["servers"].append(cfg)
    else:
        cfg = _server_config(data_dir, None, server_name)
        server_name = cfg["name"]
    args = draft.get("args")
    if isinstance(args, str) and args.strip():
        args = _json_object(args, "arguments")
    if not isinstance(args, dict):
        args = {}
    mapping = draft.get("mapping")
    if isinstance(mapping, str) and mapping.strip():
        mapping = _json_object(mapping, "mapping")
    if not isinstance(mapping, dict):
        mapping = {}
    refresh = draft.get("refreshSeconds", 300)
    if isinstance(refresh, bool) or not isinstance(refresh, (int, float)) or refresh <= 0:
        refresh = 300
    conn_id = str(draft.get("id") or "").strip()
    if not conn_id:
        conn_id = "c%d" % (max([int(c.get("id", "0")[1:]) for c in store["connections"]
                                 if str(c.get("id", "")).startswith("c")
                                 and str(c.get("id", "c")[1:]).isdigit()] or [0]) + 1)
    connection = {
        "id": conn_id,
        "name": name,
        "title": name,
        "server": server_name,
        "tool": tool,
        "args": args,
        "widget": widget,
        "mapping": mapping,
        "refreshSeconds": int(refresh),
        "updatedAt": _now(),
    }
    replaced = False
    for index, existing in enumerate(store["connections"]):
        if existing.get("id") == conn_id:
            store["connections"][index] = connection
            replaced = True
            break
    if not replaced:
        if len(store["connections"]) >= MAX_CONNECTIONS:
            raise ValueError("too many saved connections (limit %d)"
                             % MAX_CONNECTIONS)
        store["connections"].append(connection)
    _prune_servers(store)
    _save(data_dir, store)
    _prune_clients(store)
    # prime the cache right away
    _refresh_one(data_dir, connection, refresh=True)
    return {"connection": connection, "state": state(data_dir)}


def delete(data_dir, connection_id):
    store = _load(data_dir)
    store["connections"] = [c for c in store["connections"]
                            if c.get("id") != connection_id]
    _prune_servers(store)
    _save(data_dir, store)
    _prune_clients(store)
    cache = _load_cache(data_dir)
    if connection_id in cache:
        cache.pop(connection_id, None)
        _save_cache(data_dir, cache)
    return state(data_dir)


def _prune_servers(store):
    used = {c.get("server") for c in store.get("connections") or []}
    store["servers"] = [s for s in store.get("servers") or []
                        if s.get("name") in used]
