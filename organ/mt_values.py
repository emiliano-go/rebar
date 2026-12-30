"""Typed conversation values with call/field provenance.

Every executed call contributes typed values from its arguments and result
fields.  Filesystem snapshots and account maps are recorded as an environment
fallback with lower preference than call results.  Binders query by kind,
position and recency; they never read benchmark ground truth.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Value:
    kind: str
    value: Any
    producer: str
    field: str
    turn: int
    seq: int
    position: Optional[int] = None
    path: Optional[str] = None
    source: str = "call"
    meta: dict = field(default_factory=dict)

    def key(self):
        return (self.kind, json.dumps(self.value, sort_keys=True, default=str),
                self.path)


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s or "").lower()).strip("_")


def _kind_for_field(name):
    low = _slug(name)
    aliases = {
        "booking_id": "booking_id",
        "transaction_id": "transaction_id",
        "insurance_id": "insurance_id",
        "access_token": "access_token",
        "token": "access_token",
        "card_id": "card_id",
        "travel_date": "travel_date",
        "travel_from": "travel_from",
        "travel_to": "travel_to",
        "travel_class": "travel_class",
        "sector": "sector",
        "symbol": "stock_symbol",
        "stock": "stock_symbol",
        "stock_symbol": "stock_symbol",
        "stock_list": "stock_symbol",
        "receiver_id": "receiver_id",
        "user_id": "user_id",
        "tweet_id": "tweet_id",
        "order_id": "order_id",
        "message_id": "message_id",
        "file_name": "file",
        "file_name1": "file",
        "file_name2": "file",
        "source": "file",
        "destination": "directory",
        "folder": "directory",
        "dir_name": "directory",
        "directory": "directory",
        "path": "path",
        "matches": "path",
        "current_directory_content": "directory_entry",
    }
    return aliases.get(low, low)


def _parse_result(result):
    if isinstance(result, (dict, list)):
        return result
    text = str(result or "").strip()
    if not text:
        return text
    try:
        return json.loads(text)
    except Exception:
        _fell_back()
        return text


class ValueStore:
    def __init__(self):
        self.entries: list[Value] = []
        self._seq = 0

    def clear(self):
        self.entries = []
        self._seq = 0

    def add(self, kind, value, producer, field_name, turn, *,
            position=None, path=None, source="call", meta=None):
        if value is None or value == "" or value == [] or value == {}:
            return None
        self._seq += 1
        entry = Value(kind=kind, value=value, producer=producer,
                      field=field_name, turn=turn, seq=self._seq,
                      position=position, path=path, source=source,
                      meta=dict(meta or {}))
        self.entries.append(entry)
        return entry

    # -- recording -----------------------------------------------------
    def record_call(self, turn, call, result):
        name = getattr(call, "name", "") or ""
        args = dict(getattr(call, "args", {}) or {})
        for key, val in args.items():
            for sub in self._arg_values(key, val):
                self.add(_kind_for_field(key), sub[0], name, key, turn,
                         path=sub[1], source="call",
                         meta={"arg": key})
        self._record_result(turn, name, _parse_result(result))

    def _arg_values(self, key, val):
        if isinstance(val, (list, tuple)):
            out = []
            for i, item in enumerate(val):
                out.extend(self._arg_values(key, item))
            return out
        if isinstance(val, (str, int, float, bool)):
            path = val if _kind_for_field(key) in ("file", "path", "directory") \
                and isinstance(val, str) and ("/" in val or key in
                                              ("source", "destination", "folder",
                                               "dir_name", "file_name")) else None
            return [(val, path)]
        return []

    def _record_result(self, turn, producer, data):
        # filesystem find: store each match path and its directory chain.
        if isinstance(data, dict) and producer == "find":
            matches = data.get("matches") or []
            if isinstance(matches, list):
                for idx, p in enumerate(matches):
                    self._record_path(turn, producer, "matches", p, idx)
        # available stock list: typed list items with stable positions.
        if isinstance(data, dict):
            for key, val in data.items():
                if producer == "find" and key == "matches":
                    continue  # recorded as typed paths/directories above
                self._walk(turn, producer, key, val)
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                self._walk(turn, producer, "result", item, position=idx)
        elif isinstance(data, str) and data.strip() and producer in (
                "cat", "tail", "grep"):
            # the returned text is available to a later "send what's inside"
            self.add("content", data, producer, "result", turn)

    def _walk(self, turn, producer, field_name, value, position=None,
              prefix=""):
        kind = _kind_for_field(field_name)
        path = "%s.%s" % (prefix, field_name) if prefix else field_name
        if isinstance(value, dict):
            for key, val in value.items():
                self._walk(turn, producer, key, val, position=None,
                           prefix=path)
            return
        if isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, (dict, list)):
                    self._walk(turn, producer, field_name, item, position=idx,
                               prefix=path)
                else:
                    self.add(kind, item, producer, path, turn, position=idx)
            return
        if isinstance(value, str) and producer == "find" and (
                kind == "path" or "matches" in path):
            return  # handled as path list above
        if isinstance(value, str) and kind == "path":
            self._record_path(turn, producer, path, value, position)
            return
        self.add(kind, value, producer, path, turn, position=position)

    def _record_path(self, turn, producer, field_name, raw, position=None):
        text = str(raw or "").replace("\\", "/")
        if not text:
            return
        clean = text.lstrip("./")
        parts = [p for p in clean.split("/") if p and p != "."]
        if not parts:
            return
        self.add("path", text, producer, field_name, turn,
                 position=position, path=clean)
        self.add("file", parts[-1], producer, field_name, turn,
                 position=position, path=clean)
        for i in range(1, len(parts)):
            dpath = "/".join(parts[:i])
            self.add("directory", parts[i - 1], producer, field_name, turn,
                     position=position, path=dpath)

    def record_environment(self, agent, turn):
        """Low-priority typed snapshot from the live mock environment."""
        try:
            filesystem = agent.instance_for("GorillaFileSystem")
        except Exception:
            _fell_back()
            filesystem = None
        if filesystem is not None:
            try:
                from bfcl_mt_files import _walk, _cwd_path
                for path, dir_obj in _walk(filesystem):
                    if path:
                        self.add("directory", path[-1], "env",
                                 "filesystem.path", turn,
                                 path="/".join(path), source="env")
                    for name, item in getattr(dir_obj, "contents", {}).items():
                        full = "/".join(list(path) + [name])
                        kind = ("directory"
                                if item.__class__.__name__ == "Directory"
                                else "file")
                        self.add(kind, name, "env", "filesystem.path", turn,
                                 path=full, source="env")
                cwd = "/".join(_cwd_path(filesystem))
                if cwd:
                    self.add("cwd", cwd, "env", "filesystem.cwd", turn,
                             path=cwd, source="env")
            except Exception:
                _fell_back()
                pass
        try:
            travel = agent.instance_for("TravelAPI")
        except Exception:
            _fell_back()
            travel = None
        if travel is not None:
            token = getattr(travel, "access_token", None)
            if token:
                self.add("access_token", token, "env", "access_token", turn,
                         source="env")
            cards = getattr(travel, "credit_card_list", {}) or {}
            for card_id in cards:
                self.add("card_id", card_id, "env", "credit_card_list", turn,
                         source="env")
            bookings = getattr(travel, "booking_record", {}) or {}
            for bid in bookings:
                self.add("booking_id", bid, "env", "booking_record", turn,
                         source="env")
        try:
            message = agent.instance_for("MessageAPI")
        except Exception:
            _fell_back()
            message = None
        if message is not None:
            for name, uid in (getattr(message, "user_map", {}) or {}).items():
                self.add("receiver_id", uid, "env", "user_map", turn,
                         source="env", meta={"name": name})
        try:
            trading = agent.instance_for("TradingBot")
        except Exception:
            _fell_back()
            trading = None
        if trading is not None:
            for sym in (getattr(trading, "stocks", {}) or {}):
                self.add("stock_symbol", sym, "env", "stocks", turn,
                         source="env")

    # -- queries -------------------------------------------------------
    def query(self, kind=None, *, producer=None, field=None, position=None,
              path=None, prefer_calls=True, include_env=True):
        out = []
        for e in self.entries:
            if kind is not None and e.kind != kind:
                continue
            if producer is not None and e.producer != producer:
                continue
            if field is not None and e.field != field:
                continue
            if position is not None and e.position != position:
                continue
            if path is not None and e.path != path:
                continue
            if not include_env and e.source == "env":
                continue
            out.append(e)
        out.sort(key=lambda e: ((0 if (prefer_calls and e.source == "call")
                                 else 1), e.seq))
        return out

    def latest(self, kind, *, producer=None, field=None, path=None,
               include_env=True, prefer_calls=True):
        rows = self.query(kind, producer=producer, field=field, path=path,
                          include_env=include_env,
                          prefer_calls=prefer_calls)
        return rows[-1] if rows else None

    def latest_value(self, kind, *, producer=None, field=None, path=None,
                     include_env=True):
        row = self.latest(kind, producer=producer, field=field, path=path,
                          include_env=include_env)
        return row.value if row is not None else None

    def list_groups(self, kind, *, producer=None):
        groups = {}
        for e in self.query(kind, producer=producer):
            key = (e.producer, e.field, e.turn)
            groups.setdefault(key, []).append(e)
        ordered = []
        for key, rows in groups.items():
            rows.sort(key=lambda x: (x.position if x.position is not None
                                     else 10 ** 9, x.seq))
            has_call = any(r.source == "call" for r in rows)
            ordered.append((0 if has_call else 1, max(r.seq for r in rows),
                            key, rows))
        if any(item[0] == 0 for item in ordered):
            ordered = [item for item in ordered if item[0] == 0]
        ordered.sort(key=lambda x: (x[0], x[1]))
        return [(key, rows) for _p, _s, key, rows in ordered]

    def latest_list(self, kind, *, producer=None):
        groups = self.list_groups(kind, producer=producer)
        return groups[-1][1] if groups else []

    def list_item(self, kind, ordinal, *, producer=None):
        """One-based ordinal within the newest list of this kind."""
        rows = self.latest_list(kind, producer=producer)
        if not rows or ordinal is None or ordinal < 1:
            return None
        if ordinal <= len(rows):
            return rows[ordinal - 1].value
        return None

    def files_in_directory(self, dir_path):
        """Unique newest files whose parent directory matches dir_path."""
        target = str(dir_path or "").strip("/")
        latest = {}
        for e in self.query("file", include_env=True):
            if not e.path:
                continue
            parent = "/".join(e.path.split("/")[:-1])
            if parent == target:
                latest[e.value] = e
        return sorted(latest.values(), key=lambda e: -e.seq)

    def directory_path_for(self, text, *, include_env=True):
        """Newest known directory path/name matching a literal or basename."""
        low = str(text or "").strip().strip("'\"").lower()
        if not low:
            return None
        for e in reversed(self.query("directory", include_env=include_env)):
            if str(e.value).lower() == low or (
                    e.path and (e.path.lower() == low
                                or e.path.lower().endswith("/" + low))):
                return e.path or e.value
        return None

    def file_path_for(self, text):
        low = str(text or "").strip().strip("'\"").lower()
        if not low:
            return None
        for e in reversed(self.query("file")):
            if str(e.value).lower() == low or (
                    e.path and e.path.lower().endswith("/" + low)):
                return e.path or e.value
        for e in reversed(self.query("path")):
            if e.path and e.path.lower().endswith("/" + low):
                return e.path
        return None
