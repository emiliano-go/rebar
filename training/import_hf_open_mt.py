"""Import open HuggingFace tool-use corpora into the open MT row formats.

Only public, non-BFCL corpora belong here.  BFCL v4 multi-turn episodes and
gold calls are never read; the downstream loaders still apply the eval guard
on function names.

Converters
----------
* ``hermes`` / ``hermes-reasoning``: ShareGPT-like conversations with
  ``<tool_call>`` / ``<tool_response>`` blocks -> APIGen-MT style JSON list
  (read by ``training.mt_state_data.load_apigen_mt``).
* ``nestful``: nested function calls with ``$var_N.result$`` references ->
  pipeline JSONL (``query`` / ``functions`` / ``plan`` with dependency edges).
* ``glaive``: Glaive function-calling v2 JSON -> APIGen-MT style JSON list.

The converter emits the raw open corpus formats; it does not launder labels
or touch BFCL.  Use ``python -m training.import_hf_open_mt --help``.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

# Public sources worth ingesting for data scale/coverage.  BFCL-derived
# datasets are deliberately absent (training firewall).
CATALOG = {
    "NousResearch/hermes-function-calling-v1": {
        "license": "apache-2.0", "format": "hermes",
        "use": "single/multi-turn function calling; tool results",
    },
    "interstellarninja/hermes_reasoning_tool_use": {
        "license": "apache-2.0", "format": "hermes",
        "use": "51k rows: relevance/no-call, multiturn and multistep",
    },
    "ibm-research/nestful": {
        "license": "apache-2.0", "format": "nestful",
        "use": "5-8k nested calls with dependency edges",
    },
    "glaiveai/glaive-function-calling-v2": {
        "license": "apache-2.0", "format": "glaive",
        "use": "112k single/multi-turn function-calling dialogues",
    },
    "Team-ACE/ToolACE": {
        "license": "apache-2.0", "format": "toolace",
        "use": "11.3k multi-turn dialogues over 26k diverse APIs",
    },
    "Salesforce/xlam-function-calling-60k": {
        "license": "cc-by-4.0", "format": "xlam",
        "use": "60k API function-calling (gated download)",
    },
    "liminghao1630/API-Bank": {
        "license": "see-card", "format": "api-bank",
        "use": "multi-turn API planning and retrieval dialogues",
    },
    "microsoft/Taskbench": {
        "license": "see-card", "format": "taskbench",
        "use": "task-automation tool graphs (decompose -> execute)",
    },
    "casey-martin/Seal-Tools": {
        "license": "see-card", "format": "seal",
        "use": "12k API selection/dependency dialogues",
    },
}

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOL_RESP = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_XML_TOOLS = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)
_SCHEMA_META = {
    "type", "properties", "required", "additionalProperties",
    "description", "title", "$schema", "examples",
}


def _load_jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = _FENCE.sub("", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # Glaive v2 writes the argument object as a single-quoted Python dict
    # inside an otherwise JSON call envelope.
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (dict, list)):
            return value
    except Exception:
        pass
    return None


def _type_name(value: Any) -> Any:
    if isinstance(value, list):
        return [_type_name(v) for v in value]
    if not isinstance(value, str):
        return value
    low = value.strip().lower()
    if low in ("str", "string", "text"):
        return "string"
    if low in ("int", "integer"):
        return "integer"
    if low in ("float", "double", "number", "int or float", "integer or float"):
        return "number"
    if low in ("bool", "boolean"):
        return "boolean"
    if low in ("list", "array"):
        return "array"
    if low in ("dict", "object", "map"):
        return "object"
    return value


def normalize_tool(raw: Any) -> dict[str, Any] | None:
    """Return one OpenAI-style function schema.

    Open corpora often store ``parameters`` as a bare property map (NESTFUL,
    Hermes-reasoning), use Python type names, or wrap the function under
    ``{"type":"function","function":{...}}``.  Normalise all of those so the
    planner data builders see one schema shape.
    """
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("function"), dict):
        raw = raw["function"]
    name = raw.get("name") or raw.get("api_name")
    if not name:
        return None
    out = {"name": str(name)}
    desc = raw.get("description") or raw.get("desc")
    if desc:
        out["description"] = " ".join(str(desc).split())
    params = raw.get("parameters")
    if isinstance(params, dict):
        if "properties" in params or "type" in params:
            props = params.get("properties")
            if not isinstance(props, dict):
                props = {
                    str(k): v for k, v in params.items()
                    if k not in _SCHEMA_META
                }
            required = params.get("required")
            if not isinstance(required, list):
                required = []
            new_params = {"type": "object", "properties": {}}
            for key, decl in props.items():
                if not isinstance(decl, dict):
                    decl = ({"type": _type_name(decl)}
                            if isinstance(decl, str) else {})
                else:
                    decl = dict(decl)
                    if "type" in decl:
                        decl["type"] = _type_name(decl["type"])
                new_params["properties"][str(key)] = decl
            new_params["required"] = [str(r) for r in required]
            out["parameters"] = new_params
        else:
            out["parameters"] = {
                "type": "object",
                "properties": {
                    str(k): (
                        {**v, "type": _type_name(v.get("type"))}
                        if isinstance(v, dict) and "type" in v
                        else dict(v) if isinstance(v, dict)
                        else {"type": _type_name(v)}
                        if isinstance(v, str) else {})
                    for k, v in params.items() if k not in _SCHEMA_META},
                "required": list(params.get("required") or []),
            }
    else:
        out["parameters"] = {"type": "object", "properties": {}, "required": []}
    return out


def normalize_tools(raw: Any) -> list[dict[str, Any]]:
    data = _load_jsonish(raw)
    if isinstance(data, dict) and "functions" in data:
        data = data["functions"]
    if isinstance(data, dict):
        data = list(data.values())
    out = []
    for item in data or []:
        tool = normalize_tool(item)
        if tool is not None:
            out.append(tool)
    return out


def _tools_from_system(text: str) -> list[dict[str, Any]]:
    match = _XML_TOOLS.search(str(text or ""))
    if not match:
        return []
    return normalize_tools(match.group(1))


def parse_tool_calls(text: Any) -> list[dict[str, Any]]:
    """Extract ``{name,args}`` calls from Hermes-style assistant text."""
    calls = []
    for block in _TOOL_CALL.findall(str(text or "")):
        data = _load_jsonish(block)
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("function")
            args = item.get("arguments", item.get("args", {}))
            args = _load_jsonish(args) if isinstance(args, str) else args
            if name and isinstance(args, dict):
                calls.append({"name": str(name), "args": args})
    return calls


def _strip_reasoning(text: str) -> str:
    return _THINK.sub("", str(text or "")).strip()


def _tool_response_blocks(text: Any) -> list[Any]:
    raw = str(text or "")
    blocks = _TOOL_RESP.findall(raw)
    if not blocks:
        return [raw]
    out = []
    for block in blocks:
        data = _load_jsonish(block)
        if isinstance(data, dict) and "content" in data:
            out.append(data["content"])
        else:
            out.append(data if data is not None else block.strip())
    return out


def _toolace_tools(text: str) -> list[dict[str, Any]]:
    marker = "functions in JSON format that you can invoke:"
    pos = str(text or "").find(marker)
    if pos < 0:
        return []
    rest = str(text)[pos + len(marker):].lstrip()
    try:
        data, _end = json.JSONDecoder().raw_decode(rest)
    except Exception:
        return []
    return normalize_tools(data)


def _toolace_split_args(text: str) -> list[str]:
    parts, cur, depth, quote, escape = [], [], 0, None, False
    for ch in str(text or ""):
        if escape:
            cur.append(ch)
            escape = False
            continue
        if ch == "\\":
            cur.append(ch)
            escape = True
            continue
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            cur.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _toolace_value(text: str) -> Any:
    raw = str(text or "").strip()
    if raw == "null":
        return None
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(raw)
        except Exception:
            continue
    try:
        return ast.literal_eval(re.sub(r"\bnull\b", "None", raw))
    except Exception:
        return raw


def _toolace_calls(text: str, names: set[str]) -> list[dict[str, Any]]:
    """Parse ``[Name(k=v, ...), Other(...)]`` against known tool names."""
    ordered = sorted(names, key=len, reverse=True)
    calls, pos, raw = [], 0, str(text or "")
    while pos < len(raw):
        while pos < len(raw) and raw[pos] in " \t\r\n,":
            pos += 1
        if pos < len(raw) and raw[pos] == "[":
            pos += 1
            continue
        if pos < len(raw) and raw[pos] == "]":
            break
        name = next((n for n in ordered if raw.startswith(n, pos)), None)
        if name is None:
            break
        pos += len(name)
        while pos < len(raw) and raw[pos] in " \t\r\n":
            pos += 1
        if pos >= len(raw) or raw[pos] != "(":
            break
        depth, quote, escape, start = 0, None, False, pos
        while pos < len(raw):
            ch = raw[pos]
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            pos += 1
        inner = raw[start + 1:pos]
        pos += 1
        args = {}
        for part in _toolace_split_args(inner):
            if "=" in part:
                key, value = part.split("=", 1)
                args[key.strip()] = _toolace_value(value)
        calls.append({"name": name, "args": args})
        while pos < len(raw) and raw[pos] in " \t\r\n,":
            pos += 1
        if pos < len(raw) and raw[pos] == "]":
            break
    return calls


def _toolace_tool_results(conv: list[dict], start: int):
    results, index = [], start
    while index < len(conv) and str(conv[index].get("from")) == "tool":
        data = _load_jsonish(conv[index].get("value"))
        if isinstance(data, list):
            results.extend(data)
        elif data is not None:
            results.append(data)
        else:
            results.append(conv[index].get("value"))
        index += 1
    return results, index


def _toolace_match(results: list, calls: list[dict]) -> list[Any]:
    buckets: dict[str, list] = {}
    plain = []
    for item in results:
        if isinstance(item, dict) and item.get("name"):
            buckets.setdefault(str(item["name"]), []).append(item)
        else:
            plain.append(item)
    out = []
    for index, call in enumerate(calls):
        bucket = buckets.get(str(call["name"]))
        item = bucket.pop(0) if bucket else None
        if item is None and index < len(results):
            candidate = results[index]
            if not (isinstance(candidate, dict) and candidate.get("name")):
                item = candidate
        if item is None and len(plain) == len(calls):
            item = plain[index]
        if item is None and index == 0 and plain:
            item = plain[0]
        if isinstance(item, dict) and "results" in item:
            item = item["results"]
        out.append(item)
    return out


def toolace_to_apigen(items: Iterable[Mapping[str, Any]],
                      limit: int = 0) -> tuple[list[dict], dict]:
    """Convert ToolACE dialogues into APIGen-MT style conversations."""
    dialogues: list[dict] = []
    stats = {"rows": 0, "dialogues": 0, "calls": 0, "nocall": 0,
             "no_tools": 0, "invalid_calls": 0}
    for row in items:
        stats["rows"] += 1
        tools = _toolace_tools(str(row.get("system") or ""))
        if not tools:
            stats["no_tools"] += 1
            continue
        names = {tool["name"] for tool in tools}
        out: list[dict] = []
        conv = list(row.get("conversations") or [])
        index = 0
        while index < len(conv):
            role = str(conv[index].get("from") or "")
            value = conv[index].get("value")
            if role == "user":
                out.append({"from": "human", "value": str(value or "")})
            elif role == "assistant":
                text = str(value or "")
                calls = []
                if text.lstrip().startswith("["):
                    calls = _toolace_calls(text, names)
                    stats["invalid_calls"] += sum(
                        1 for call in calls if call["name"] not in names)
                if calls:
                    results, after = _toolace_tool_results(conv, index + 1)
                    observed = _toolace_match(results, calls)
                    for call, result in zip(calls, observed):
                        out.append({
                            "from": "function_call",
                            "value": json.dumps(
                                {"name": call["name"], "args": call["args"]},
                                ensure_ascii=False)})
                        stats["calls"] += 1
                        if result is not None:
                            out.append({
                                "from": "observation",
                                "value": json.dumps(
                                    result, ensure_ascii=False)
                                if not isinstance(result, str) else result})
                    index = after
                    continue
                if text:
                    out.append({"from": "gpt", "value": text})
                    stats["nocall"] += 1
            elif role == "tool":
                data = _load_jsonish(value)
                out.append({
                    "from": "observation",
                    "value": json.dumps(data, ensure_ascii=False)
                    if data is not None and not isinstance(data, str)
                    else str(value or "")})
            index += 1
        if out:
            dialogues.append({"tools": tools, "conversations": out,
                              "source": "toolace-open"})
            stats["dialogues"] += 1
        if limit and len(dialogues) >= limit:
            break
    return dialogues, stats


def hermes_to_apigen(items: Iterable[Mapping[str, Any]],
                     limit: int = 0) -> tuple[list[dict], dict]:
    """Convert ShareGPT-like Hermes rows into APIGen-MT dialogues."""
    dialogues: list[dict] = []
    stats = {"rows": 0, "dialogues": 0, "calls": 0, "nocall": 0,
             "invalid_calls": 0, "no_tools": 0}
    for row in items:
        stats["rows"] += 1
        raw_tools = row.get("tools")
        tools = normalize_tools(raw_tools)
        conversations = row.get("conversations") or []
        if not tools:
            for turn in conversations:
                if turn.get("from") == "system":
                    tools = _tools_from_system(turn.get("value"))
                    if tools:
                        break
        if not tools:
            stats["no_tools"] += 1
            continue
        names = {t["name"] for t in tools}
        out_conv: list[dict] = []
        pending_calls: list[dict] = []

        def _flush(responses: list[Any] | None = None) -> None:
            """Emit pending calls interleaved with their observations.

            APIGen-MT's loader keeps one pending call at a time.  Emitting
            ``function_call, observation, function_call, observation`` keeps
            every result attached to the call that produced it.
            """
            nonlocal pending_calls
            if not pending_calls:
                return
            blocks = list(responses or [])
            for index, call in enumerate(pending_calls):
                out_conv.append({
                    "from": "function_call",
                    "value": json.dumps(
                        {"name": call["name"], "args": call["args"]},
                        ensure_ascii=False)})
                stats["calls"] += 1
                if index < len(blocks):
                    block = blocks[index]
                    out_conv.append({
                        "from": "observation",
                        "value": block if isinstance(block, str)
                        else json.dumps(block, ensure_ascii=False)})
            pending_calls = []

        for turn in conversations:
            role = str(turn.get("from") or "")
            value = turn.get("value")
            if role == "system":
                continue
            if role == "human":
                _flush(None)
                out_conv.append({"from": "human", "value": str(value or "")})
                continue
            if role == "gpt":
                text = str(value or "")
                calls = parse_tool_calls(text)
                if calls:
                    good = [c for c in calls if c["name"] in names]
                    stats["invalid_calls"] += len(calls) - len(good)
                    if good:
                        _flush(None)
                        pending_calls = good
                        continue
                _flush(None)
                reply = _strip_reasoning(text)
                if reply:
                    out_conv.append({"from": "gpt", "value": reply})
                    stats["nocall"] += 1
                continue
            if role == "tool":
                blocks = _tool_response_blocks(value)
                _flush(blocks)
        _flush(None)
        if not out_conv:
            continue
        dialogues.append({"tools": tools, "conversations": out_conv,
                          "source": row.get("source") or row.get("category")})
        stats["dialogues"] += 1
        if limit and len(dialogues) >= limit:
            break
    return dialogues, stats


def _param_deps(call: Mapping[str, Any], labels: Mapping[str, int]) -> list[int]:
    deps: list[int] = []
    for value in (call.get("arguments") or call.get("args") or {}).values():
        texts = value if isinstance(value, list) else [value]
        for text in texts:
            for match in re.finditer(r"\$var_(\d+)", str(text or "")):
                index = labels.get("$var_" + match.group(1))
                if index is not None and index not in deps:
                    deps.append(index)
    return sorted(deps)


def nestful_to_pipeline(items: Iterable[Mapping[str, Any]],
                        limit: int = 0) -> tuple[list[dict], dict]:
    """Convert NESTFUL nested calls into pipeline rows with dependency edges."""
    rows: list[dict] = []
    stats = {"rows": 0, "plans": 0, "deps": 0, "calls": 0}
    for item in items:
        stats["rows"] += 1
        tools = normalize_tools(item.get("tools"))
        if not tools:
            continue
        output = _load_jsonish(item.get("output"))
        if not isinstance(output, list) or not output:
            continue
        labels: dict[str, int] = {}
        parsed = []
        for call in output:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "")
            label = str(call.get("label") or "")
            if label:
                labels[label] = len(parsed)
            args = call.get("arguments", call.get("args", {}))
            if isinstance(args, str):
                args = _load_jsonish(args)
            parsed.append((name, dict(args or {}) if isinstance(args, dict)
                           else {}, call))
        if not parsed:
            continue
        plan = []
        for index, (name, args, raw_call) in enumerate(parsed):
            deps = _param_deps(raw_call, labels)
            deps = [d for d in deps if d < index]
            plan.append({"tool": name, "deps": deps})
            stats["deps"] += len(deps)
            stats["calls"] += 1
        query = str(item.get("input") or item.get("query") or "").strip()
        if not query:
            continue
        rows.append({
            "query": query,
            "functions": tools,
            "plan": plan,
            "mode": "single" if len(plan) == 1 else "sequential",
            "source": "nestful-open",
        })
        stats["plans"] += 1
        if limit and len(rows) >= limit:
            break
    return rows, stats


def seal_to_pipeline(items: Iterable[Mapping[str, Any]],
                     limit: int = 0) -> tuple[list[dict], dict]:
    """Convert Seal-Tools API-dependency dialogues into pipeline rows."""
    rows: list[dict] = []
    stats = {"rows": 0, "plans": 0, "calls": 0, "deps": 0,
             "no_tools": 0, "no_calls": 0, "no_query": 0}
    for item in items:
        stats["rows"] += 1
        conv = list(item.get("conversations") or [])
        human = next((str(turn.get("value") or "")
                      for turn in conv
                      if str(turn.get("from")) == "human"), "")
        match = re.search(
            r"api_list\s*=\s*(.*?)\s*task_instruction\s*=\s*(.*?)\s*Output:",
            human, re.S)
        if not match:
            stats["no_tools"] += 1
            continue
        api_list = _load_jsonish(match.group(1))
        if not isinstance(api_list, list) or not api_list:
            stats["no_tools"] += 1
            continue
        raw_task = match.group(2).strip()
        try:
            task = ast.literal_eval(raw_task)
        except Exception:
            task = raw_task.strip("'\"")
        task = str(task or "").strip()
        if not task:
            stats["no_query"] += 1
            continue
        raw_tools = []
        for api in api_list:
            if not isinstance(api, dict):
                continue
            raw_tools.append({
                "name": api.get("api_name") or api.get("name"),
                "description": api.get("api_description")
                or api.get("description"),
                "parameters": {
                    "type": "object",
                    "properties": api.get("parameters") or {},
                    "required": api.get("required") or [],
                },
            })
        tools = normalize_tools(raw_tools)
        if not tools:
            stats["no_tools"] += 1
            continue
        gpt = next((str(turn.get("value") or "") for turn in conv
                    if str(turn.get("from")) == "gpt"), "")
        calls = _load_jsonish(gpt)
        if not isinstance(calls, list) or not calls:
            stats["no_calls"] += 1
            continue
        labels: dict[str, int] = {}
        parsed = []
        for index, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            name = str(call.get("api") or call.get("name") or "")
            args = call.get("parameters", call.get("args", {}))
            if isinstance(args, str):
                args = _load_jsonish(args)
            for label in call.get("responses") or []:
                labels[str(label)] = len(parsed)
            parsed.append((name, dict(args or {}) if isinstance(args, dict)
                           else {}, call))
        plan = []
        for call_index, (name, _args, raw_call) in enumerate(parsed):
            deps = []
            for value in (raw_call.get("parameters") or {}).values():
                texts = value if isinstance(value, list) else [value]
                for text in texts:
                    for found in re.finditer(
                            r"API_call_\d+", str(text or "")):
                        dep = labels.get(found.group(0))
                        if dep is not None and dep < call_index \
                                and dep not in deps:
                            deps.append(dep)
            plan.append({"tool": name, "deps": sorted(deps)})
            stats["calls"] += 1
            stats["deps"] += len(deps)
        if not plan:
            stats["no_calls"] += 1
            continue
        rows.append({
            "query": task,
            "functions": tools,
            "plan": plan,
            "mode": "single" if len(plan) == 1 else "sequential",
            "source": "seal-open",
        })
        stats["plans"] += 1
        if limit and len(rows) >= limit:
            break
    return rows, stats


def glaive_to_apigen(items: Iterable[Mapping[str, Any]],
                     limit: int = 0) -> tuple[list[dict], dict]:
    """Convert Glaive v2 rows (system/chat) into APIGen-MT dialogues."""
    dialogues: list[dict] = []
    stats = {"rows": 0, "dialogues": 0, "calls": 0, "nocall": 0}
    role_re = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
    call_re = re.compile(
        r"<functioncall>\s*(.*?)\s*(?:<\|endoftext\|>|$)", re.S)
    for row in items:
        stats["rows"] += 1
        system = str(row.get("system") or "")
        # Glaive stores a bare JSON function object after the policy line.
        tools = []
        start = system.find("{")
        if start >= 0:
            parsed = []
            index = start
            while index < len(system):
                try:
                    obj, end = json.JSONDecoder().raw_decode(
                        system[index:])
                except Exception:
                    break
                parsed.append(obj)
                index += end
                while index < len(system) and system[index].isspace():
                    index += 1
                if index >= len(system) or system[index] != "{":
                    break
            tools = normalize_tools(parsed)
        if not tools:
            tools = normalize_tools(_XML_TOOLS.findall(system)[0]) \
                if _XML_TOOLS.search(system) else []
        if not tools:
            continue
        names = {t["name"] for t in tools}
        chat = str(row.get("chat") or "").replace("<|endoftext|>", "")
        # Glaive encodes turns as "USER: ...", "ASSISTANT: ..." and
        # "FUNCTION RESPONSE: ..." blocks.
        matches = list(role_re.finditer(chat))
        out_conv = []
        for i, match in enumerate(matches):
            role = match.group(1)
            end = matches[i + 1].start() if i + 1 < len(matches) \
                else len(chat)
            content = chat[match.end():end].strip()
            if not content:
                continue
            if role == "USER":
                out_conv.append({"from": "human", "value": content})
            elif role == "FUNCTION RESPONSE":
                data = _load_jsonish(content)
                try:
                    value = content if data is None else json.dumps(
                        data, ensure_ascii=False)
                except (TypeError, ValueError):
                    value = content
                out_conv.append({
                    "from": "observation",
                    "value": value})
            else:
                calls = []
                for block in call_re.findall(content):
                    data = _load_jsonish(block)
                    if isinstance(data, dict) and data.get("name"):
                        args = data.get("arguments", data.get("args", {}))
                        args = _load_jsonish(args) if isinstance(
                            args, str) else args
                        if isinstance(args, dict):
                            calls.append({"name": str(data["name"]),
                                          "args": args})
                good = [c for c in calls if c["name"] in names]
                if good:
                    for call in good:
                        out_conv.append({
                            "from": "function_call",
                            "value": json.dumps(
                                {"name": call["name"],
                                 "args": call["args"]},
                                ensure_ascii=False, default=str)})
                        stats["calls"] += 1
                else:
                    reply = call_re.sub("", content)
                    reply = _strip_reasoning(reply).strip()
                    if reply:
                        out_conv.append({"from": "gpt", "value": reply})
                        stats["nocall"] += 1
        if out_conv:
            dialogues.append({"tools": tools, "conversations": out_conv})
            stats["dialogues"] += 1
        if limit and len(dialogues) >= limit:
            break
    return dialogues, stats


def _read_parquet(path: str) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover - depends on offline env
        raise RuntimeError(
            "pyarrow is required for parquet sources; install it or add "
            "/data/agent-work/pydeps to PYTHONPATH") from exc
    table = pq.read_table(path)
    return table.to_pylist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True,
                    choices=("hermes", "hermes-reasoning", "nestful",
                             "glaive", "toolace", "seal", "catalog"))
    ap.add_argument("--input", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.source == "catalog":
        print(json.dumps(CATALOG, indent=2, ensure_ascii=False))
        return 0
    if not a.input:
        ap.error("--input is required for this source")
    path = Path(a.input)
    if a.source in ("hermes", "glaive", "toolace"):
        items = json.loads(path.read_text(encoding="utf-8"))
        # Glaive v2 ships one {"system", "chat"} object per line in some
        # mirrors, or a JSON list in others.
        if isinstance(items, dict) and "chat" in items:
            items = [items]
        if a.source == "glaive":
            fn = glaive_to_apigen
        elif a.source == "toolace":
            fn = toolace_to_apigen
        else:
            fn = hermes_to_apigen
        out, stats = fn(items, limit=a.limit)
    elif a.source in ("hermes-reasoning", "seal"):
        items = _read_parquet(str(path))
        if a.source == "seal":
            out, stats = seal_to_pipeline(items, limit=a.limit)
        else:
            out, stats = hermes_to_apigen(items, limit=a.limit)
    else:
        items = _read_parquet(str(path))
        out, stats = nestful_to_pipeline(items, limit=a.limit)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if a.source in ("nestful", "seal"):
        with out_path.open("w", encoding="utf-8") as fh:
            for row in out:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"source": a.source, "out": str(out_path), **stats},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
