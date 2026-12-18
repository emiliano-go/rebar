"""Generic MCP-backed dashboard connections.

A connection names one standard MCP tool, an argument object, a widget kind
and an optional field map. The organ discovers tools, calls them over stdio or
streamable HTTP, normalises the result into dashboard items and keeps a small
local cache so the dashboard opens instantly.
"""
import datetime
import ipaddress
import json
import os
import shlex
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import mcp_host

_LOCK = threading.RLock()
_CLIENTS = {}
_REFRESHING = set()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: a checked URL must not become an unchecked one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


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
        "command": server.get("command", ""),
        "args": server.get("args") or [],
        "url": server.get("url", ""),
        "envKeys": sorted((server.get("env") or {}).keys()),
        "headerKeys": sorted((server.get("headers") or {}).keys()),
    }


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
            "args": c.get("args") if isinstance(c.get("args"), dict) else {},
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
            with _OPENER.open(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session = sid
                if notify:
                    return None
                ctype = resp.headers.get("Content-Type", "")
                body = resp.read().decode("utf-8", "replace")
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
        while True:
            result = self._post("tools/list", {} if cursor is None else {"cursor": cursor}) or {}
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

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
    with _LOCK:
        _CLIENTS[key] = client
    return client


def _drop_client(server):
    key = json.dumps(server, sort_keys=True)
    with _LOCK:
        client = _CLIENTS.pop(key, None)
    if client is not None:
        try:
            client.close()
        except Exception:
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
        previous = cache.get(key) or {}
        cache[key] = {
            "items": previous.get("items") or [],
            "error": str(exc),
            "fetchedAt": previous.get("fetchedAt", 0),
        }
    with _LOCK:
        _save_cache(data_dir, cache)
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
    for connection in store["connections"]:
        key = connection.get("id", "")
        entry = cache.get(key) or {}
        ttl = connection.get("refreshSeconds")
        ttl = float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else 300.0
        age = time.time() - float(entry.get("fetchedAt") or 0)
        cached = entry.get("fetchedAt") is not None and age < ttl
        if refresh or entry.get("fetchedAt") is None:
            entry = _refresh_one(data_dir, connection, refresh=True)
            cached = False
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
        store["connections"].append(connection)
    _prune_servers(store)
    _save(data_dir, store)
    # prime the cache right away
    _refresh_one(data_dir, connection, refresh=True)
    return {"connection": connection, "state": state(data_dir)}


def delete(data_dir, connection_id):
    store = _load(data_dir)
    store["connections"] = [c for c in store["connections"]
                            if c.get("id") != connection_id]
    _prune_servers(store)
    _save(data_dir, store)
    cache = _load_cache(data_dir)
    if connection_id in cache:
        cache.pop(connection_id, None)
        _save_cache(data_dir, cache)
    return state(data_dir)


def _prune_servers(store):
    used = {c.get("server") for c in store.get("connections") or []}
    store["servers"] = [s for s in store.get("servers") or []
                        if s.get("name") in used]
