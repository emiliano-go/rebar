"""Small observed-state file workflow loop (read -> observe -> final calls)."""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
import os
import re

from bfcl_mt_agent import Call


def _base(path):
    p = str(path).replace("\\", "/").rstrip("/")
    return p.rsplit("/", 1)[-1]


def plan(agent, text, calls):
    if os.environ.get("REBAR_MT_FILE_LOOP", "1").strip() == "0":
        return calls
    cat = getattr(agent, "catalogue", None) or {}
    matches = list(getattr(agent, "_mt_observed_matches", []) or [])
    low = str(text or "").lower()
    # A second/first file found refers to the last observed find result.
    chosen = None
    if matches:
        if re.search(r"\bsecond\s+file\b", low) and len(matches) >= 2:
            chosen = matches[1]
        elif re.search(r"\bfirst\s+file\b", low):
            chosen = matches[0]
    if chosen and "cat" in cat and not re.search(r"\b(last|first)\s+line\b", low):
        if re.search(r"\b(content|entire|display|show|read)\b", low):
            return [Call("cat", {"file_name": _base(chosen)},
                         why="observed_file_content")]
    if matches and len(matches) >= 2 and "diff" in cat and \
            re.search(r"\bdifference|diff\b", low):
        a, b = _base(matches[0]), _base(matches[1])
        diff_call = Call("diff", {"file_name1": a, "file_name2": b},
                         why="observed_diff")
        diff_result = None
        try:
            diff_result = agent.env.execute([diff_call.render()])[0]
        except Exception:
            _fell_back()
            return calls
        content = diff_result
        try:
            data = json.loads(diff_result) if isinstance(diff_result, str) else diff_result
            if isinstance(data, dict) and data.get("diff_lines") is not None:
                content = data["diff_lines"]
        except Exception:
            _fell_back()
            pass
        out = [diff_call]
        m = re.search(r"\bnew\s+file\s+(?:call(?:ed)?\s+)?['\"]?([\w.-]+\.[A-Za-z0-9]+)['\"]?", text, re.I)
        if not m:
            m = re.search(r"\b([\w.-]+\.[A-Za-z0-9]+)\b", text)
        name = m.group(1) if m else "diff.txt"
        if "touch" in cat:
            out.append(Call("touch", {"file_name": name}, why="observed_diff_file"))
        if "echo" in cat:
            out.append(Call("echo", {"content": content, "file_name": name},
                            why="observed_diff_content"))
        return out
    return calls
