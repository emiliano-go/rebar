"""Canvas LMS connection and upcoming-work feed for the local dashboard.

The token stays on this machine in the user's workspace, never leaves through
the dashboard, and every call is made server-side so the browser never has to
talk to a Canvas instance directly.
"""
from core_py.loud import fell_back as _fell_back
import datetime
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import net_guard

MAX_REPLY = int(os.environ.get("REBAR_CANVAS_MAX_REPLY",
                              str(8 * 1024 * 1024)))

def _config_path(data_dir):
    return os.path.join(data_dir, "canvas.json")


def _feed_cache_path(data_dir):
    return os.path.join(data_dir, "canvas_feed.json")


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


def _load_config(data_dir):
    try:
        with open(_config_path(data_dir)) as fh:
            config = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    base = str(config.get("baseUrl") or "").strip().rstrip("/")
    token = str(config.get("token") or "").strip()
    if not base or not token:
        return None
    return config


def _normalize_base(base_url):
    value = str(base_url or "").strip().rstrip("/")
    if not value:
        raise ValueError("Canvas URL is required")
    if not re.match(r"^https?://", value, re.I):
        value = "https://" + value
    parsed = urllib.parse.urlparse(value)
    if not parsed.netloc:
        raise ValueError("Canvas URL is not valid")
    if parsed.username or parsed.password:
        raise ValueError("Canvas URL must not carry a username or password")
    if parsed.query or parsed.fragment:
        raise ValueError("Canvas URL must be the base URL only (no query "
                         "or fragment)")
    return value


def _request_json(base_url, token, path, timeout=8):
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer %s" % token,
        "Accept": "application/json",
        "User-Agent": "rebar-dashboard/1.0",
    })
    try:
        # base_url is user-supplied: refuse an internal address here and on
        # every redirect, so the token is not sent into the host's own network
        with net_guard.open_url(req, timeout=timeout) as resp:
            raw = resp.read(MAX_REPLY + 1)
            if len(raw) > MAX_REPLY:
                raise ValueError("Canvas reply is larger than %d bytes"
                                 % MAX_REPLY)
            body = raw.decode("utf-8", "replace")
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            payload = json.loads(exc.read().decode("utf-8", "replace"))
            detail = payload.get("message") or payload.get("error") or ""
        except Exception:
            _fell_back()
            pass
        if exc.code == 401:
            message = "Canvas rejected the token (401). Create a new access token and try again."
        elif exc.code == 403:
            message = "Canvas refused this request (403): %s" % (detail or "check token permissions")
        else:
            message = "Canvas answered HTTP %d%s" % (
                exc.code, (": " + detail) if detail else "")
        raise ValueError(message)
    except urllib.error.URLError as exc:
        raise ValueError("Could not reach Canvas: %s" % exc.reason)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Canvas request failed: %s" % exc)


def state(data_dir):
    config = _load_config(data_dir)
    if config is None:
        return {"connected": False, "baseUrl": "", "profile": None, "connectedAt": ""}
    return {
        "connected": True,
        "baseUrl": config.get("baseUrl", ""),
        "profile": config.get("profile") or {},
        "connectedAt": config.get("connectedAt", ""),
    }


def connect(data_dir, base_url, token):
    base = _normalize_base(base_url)
    token = str(token or "").strip()
    if not token:
        raise ValueError("Canvas access token is required")
    profile = _request_json(base, token, "/api/v1/users/self/profile")
    profile = profile if isinstance(profile, dict) else {}
    config = {
        "baseUrl": base,
        "token": token,
        "profile": {
            "id": profile.get("id"),
            "name": profile.get("name") or "",
            "shortName": profile.get("short_name") or "",
            "timeZone": profile.get("time_zone") or "",
        },
        "connectedAt": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write(_config_path(data_dir), config, private=True)
    try:
        os.remove(_feed_cache_path(data_dir))
    except OSError:
        pass
    return state(data_dir)


def disconnect(data_dir):
    for path in (_config_path(data_dir), _feed_cache_path(data_dir)):
        try:
            os.remove(path)
        except OSError:
            pass
    return state(data_dir)


def _courses_map(base, token):
    rows = _request_json(
        base, token,
        "/api/v1/courses?enrollment_state=active&per_page=50")
    out = {}
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            cid = row.get("id")
            if cid is None:
                continue
            out[str(cid)] = {
                "id": cid,
                "name": row.get("name") or row.get("course_code") or "Course",
                "courseCode": row.get("course_code") or "",
            }
    return out


def _planner_items(base, token):
    start = datetime.date.today().isoformat()
    path = ("/api/v1/planner/items?start_date=%s&per_page=50"
            % urllib.parse.quote(start))
    rows = _request_json(base, token, path)
    if isinstance(rows, dict) and isinstance(rows.get("items"), list):
        rows = rows["items"]
    if not isinstance(rows, list):
        return []
    return rows


def _fallback_events(base, token):
    rows = _request_json(base, token,
                         "/api/v1/users/self/upcoming_events?per_page=50")
    return rows if isinstance(rows, list) else []


def feed(data_dir, refresh=False):
    config = _load_config(data_dir)
    if config is None:
        return {"connected": False, "profile": None, "items": [], "error": ""}
    cache_path = _feed_cache_path(data_dir)
    if not refresh:
        try:
            with open(cache_path) as fh:
                cached = json.load(fh)
            if isinstance(cached, dict) and time.time() - float(cached.get("fetchedAt", 0)) < 60:
                cached = dict(cached)
                cached["cached"] = True
                cached["connected"] = True
                cached.pop("token", None)
                return cached
        except (OSError, ValueError, TypeError):
            pass
    base = config["baseUrl"]
    token = config["token"]
    error = ""
    try:
        courses = _courses_map(base, token)
    except ValueError as exc:
        courses = {}
        error = str(exc)
    items = []
    if not error:
        try:
            rows = _planner_items(base, token)
        except ValueError:
            try:
                rows = _fallback_events(base, token)
            except ValueError as exc:
                rows = []
                error = str(exc)
        for row in rows:
            if not isinstance(row, dict):
                continue
            plannable = row.get("plannable") if isinstance(row.get("plannable"), dict) else {}
            cid = row.get("course_id")
            course = courses.get(str(cid)) or {}
            title = (plannable.get("title") or plannable.get("name")
                     or row.get("context_name") or "Canvas item")
            due = (row.get("plannable_date") or plannable.get("due_at")
                   or row.get("start_at") or plannable.get("start_at") or "")
            kind = str(row.get("plannable_type") or "event")
            url = row.get("html_url") or plannable.get("html_url") or ""
            if not url and cid is not None:
                url = "%s/courses/%s" % (base, cid)
            if isinstance(url, str) and url.startswith("/"):
                url = base + url
            points = plannable.get("points_possible")
            items.append({
                "id": str(row.get("id") or row.get("plannable_id") or ""),
                "title": str(title),
                "type": kind,
                "dueAt": str(due) if due else "",
                "courseId": str(cid) if cid is not None else "",
                "courseName": course.get("name") or str(row.get("context_name") or ""),
                "points": points if isinstance(points, (int, float)) else None,
                "url": str(url),
            })
        items.sort(key=lambda item: (item["dueAt"] == "", item["dueAt"]))
        items = items[:50]
    result = {
        "connected": True,
        "profile": config.get("profile") or {},
        "baseUrl": base,
        "items": items,
        "fetchedAt": time.time(),
        "cached": False,
        "error": error,
    }
    _atomic_write(cache_path, result, private=True)
    return result
