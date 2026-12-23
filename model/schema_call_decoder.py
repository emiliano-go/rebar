"""Schema-conditioned function-call decoder built on PointerCopyGenHead v2.

The decoder serializes the offered tools and the user request into a compact
prompt, runs the copy-first sequence decoder, and parses canonical
``<call> name(arg=value) </call>`` blocks back into calls.
"""
from __future__ import annotations

import ast
import difflib
import os
import re
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = Path(os.environ.get(
    "REBAR_SCHEMA_CALL_CKPT",
    str(ROOT / "models" / "schema_call_decoder" / "schema_call_head.pt"),
))
DEFAULT_CACHE = ROOT / ".cache" / "modernbert-base"
DEFAULT_ENCODER_CKPT = ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"

# The tool block is long enough that 240 tokens truncated real schemas; 512
# keeps the full menu for the BFCL-style prompts used by this decoder.
MAX_SOURCE_TOKENS = 512
DEFAULT_MAX_TARGET_TOKENS = 192

_CALL_RE = re.compile(r"<call>\s*(.*?)\s*</call>", re.S)
_INDEX_CALL_RE = re.compile(r"^\s*@(\d+)")


def schema_line(fn: dict[str, Any], index: int | None = None) -> str:
    name = str(fn.get("name") or "")
    if not name:
        return ""
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = set(params.get("required") or [])
    bits = []
    for pname, decl in props.items():
        decl = decl if isinstance(decl, dict) else {}
        typ = str(decl.get("type") or "any")
        tag = "%s:%s%s" % (pname, typ, "*" if pname in required else "")
        enum = decl.get("enum")
        if isinstance(enum, list) and enum:
            tag += "[" + "|".join(str(x) for x in enum[:8]) + "]"
        bits.append(tag)
    desc = str(fn.get("description") or "").replace("\n", " ")[:110]
    prefix = "@%d " % index if index is not None else ""
    head = "%s%s(%s)" % (prefix, name, ", ".join(bits))
    if index is not None:
        return "%s - %s" % (head, desc) if desc else head
    # Non-indexed prompt stays byte-identical to the pre-index format so old
    # checkpoints see exactly the text they were trained on.
    return "%s(%s) - %s" % (name, ", ".join(bits), desc)


def tool_block(
    functions: Iterable[dict],
    target: str | None = None,
    indexed: bool = False,
) -> str:
    funcs = [f for f in functions if isinstance(f, dict) and f.get("name")]
    if indexed:
        # Indexed mode keeps the offered order: @i must match the prompt line.
        funcs = funcs[:8]
        lines = [line for line in (
            schema_line(f, i) for i, f in enumerate(funcs)) if line]
        return "\n".join(lines)
    if target:
        funcs.sort(key=lambda f: 0 if f.get("name") == target else 1)
    lines = [line for line in (schema_line(f) for f in funcs[:8]) if line]
    return "\n".join(lines)


def _funcs_from_specs(specs: dict[str, Any] | list[dict]) -> list[dict]:
    if isinstance(specs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v for v in specs.values()]
    else:
        funcs = list(specs)
    return [f for f in funcs if isinstance(f, dict) and f.get("name")]


def normalize_tools(specs: dict[str, Any] | list[dict]) -> list[dict]:
    """Offered tools in prompt order (a dict keeps its insertion order)."""
    return _funcs_from_specs(specs)


def build_source_parts(
    query: str,
    specs: dict[str, Any] | list[dict],
    indexed: bool = False,
) -> tuple[str, str]:
    """Split the prompt into ``(query_part, schema_part)``.

    The pointer-copy span is exactly ``query_part``: schemas carry names,
    defaults and descriptions that must never be copied into arguments.
    """
    funcs = _funcs_from_specs(specs)
    schema = tool_block(funcs, indexed=indexed)
    query_part = "[TASK: CALL] User: %s" % query
    schema_part = "[TOOLS]\n%s" % schema
    return query_part, schema_part


def build_source(
    query: str,
    specs: dict[str, Any] | list[dict],
    indexed: bool = False,
) -> str:
    query_part, schema_part = build_source_parts(query, specs, indexed=indexed)
    return query_part + "\n" + schema_part


def encode_source(
    tokenizer,
    query: str,
    specs: dict[str, Any] | list[dict],
    indexed: bool = False,
    max_length: int = MAX_SOURCE_TOKENS,
) -> dict[str, Any]:
    """Tokenize query and schema separately so the copy span is exact.

    Encoding the two parts independently guarantees the query/schema boundary
    is a token boundary (a BPE merge could otherwise straddle it).
    """
    query_part, schema_part = build_source_parts(query, specs, indexed=indexed)
    q_ids = list(tokenizer.encode(query_part, add_special_tokens=False))
    s_ids = list(tokenizer.encode(schema_part, add_special_tokens=False))
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    budget = max(1, max_length - len(prefix) - len(suffix))
    q_keep = min(len(q_ids), budget)
    s_keep = min(len(s_ids), budget - q_keep)
    input_ids = prefix + q_ids[:q_keep] + s_ids[:s_keep] + suffix
    copy_source_mask = (
        [0] * len(prefix) + [1] * q_keep + [0] * s_keep + [0] * len(suffix)
    )
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "copy_source_mask": copy_source_mask,
        "query_tokens": q_keep,
        "schema_tokens": s_keep,
        "truncated": (q_keep < len(q_ids)) or (s_keep < len(s_ids)),
    }


def token_pieces(tokenizer) -> list[str]:
    """Decoded text for every vocabulary id (used by the call grammar)."""
    return [
        tokenizer.decode([tid], skip_special_tokens=False)
        for tid in range(len(tokenizer))
    ]


def build_call_grammar(
    query: str,
    specs: dict[str, Any] | list[dict],
    pieces: list[str],
    eos_token_id: int | None = None,
    allow_exact_names: bool = True,
):
    """Build the canonical-call grammar for one request (max 8 tools)."""
    from model.pointer_copy_gen_head import (
        CallGrammar,
        CallGrammarSpec,
        ToolParam,
        ToolSpec,
    )

    tools = []
    for fn in normalize_tools(specs)[:8]:
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        tps = []
        for pname, decl in props.items():
            decl = decl if isinstance(decl, dict) else {}
            typ = decl.get("type") or "any"
            types = tuple(str(t) for t in typ) if isinstance(typ, list) else (str(typ),)
            enum = tuple(decl.get("enum") or ())
            tps.append(ToolParam(
                name=str(pname),
                types=types,
                enum=enum,
                required=str(pname) in required,
            ))
        tools.append(ToolSpec(name=str(fn["name"]), params=tuple(tps)))
    spec = CallGrammarSpec(
        tools=tools,
        pieces=pieces,
        query_text=query,
        allow_exact_names=allow_exact_names,
        eos_token_id=eos_token_id,
    )
    backend = os.environ.get("REBAR_GRAMMAR_BACKEND", "auto").strip().lower()
    if backend not in ("python", "py"):
        try:
            from model.call_grammar_rust import RustCallGrammar, rust_grammar_available

            if rust_grammar_available():
                return RustCallGrammar(spec)
        except Exception:
            if backend in ("rust", "rust_cq"):
                raise
    return CallGrammar(spec)


def _expand_index_call(block: str) -> str:
    """Turn ``@3(...)`` into a Python-parseable identifier (only at call start)."""
    match = _INDEX_CALL_RE.match(block)
    if not match:
        return block
    return "__tool_%s__" % match.group(1) + block[match.end():]


def parse_calls_text(
    text: str,
    tool_names: list[str] | None = None,
) -> list[dict[str, dict[str, Any]]]:
    """Parse ``<call> name(arg=value, ...) </call>`` blocks.

    ``name`` may be dotted (``math.factorial``) or a compact tool index
    (``@0``); indices resolve through ``tool_names`` in prompt order.
    Exact-name targets stay valid, so old checkpoints keep parsing.
    """
    def _call_name(node) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = _call_name(node.value)
            return (base + "." + node.attr) if base else None
        return None

    out: list[dict[str, dict[str, Any]]] = []
    for block in _CALL_RE.findall(text or ""):
        block = _expand_index_call(block.strip())
        if not block:
            continue
        try:
            node = ast.parse(block, mode="eval").body
        except Exception:
            continue
        name = _call_name(node.func) if isinstance(node, ast.Call) else None
        if not name:
            continue
        if name.startswith("__tool_") and name.endswith("__"):
            try:
                index = int(name[len("__tool_"):-2])
            except ValueError:
                continue
            if tool_names is None or not (0 <= index < len(tool_names)):
                continue
            name = str(tool_names[index])
        if node.args or any(k.arg is None for k in node.keywords):
            continue
        args = {}
        ok = True
        for kw in node.keywords:
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                ok = False
                break
        if ok:
            out.append({name: args})
    return out


def _valid_calls(calls: list[dict], specs: dict[str, Any]) -> bool:
    if not calls:
        return False
    for call in calls:
        if len(call) != 1:
            return False
        name, args = next(iter(call.items()))
        if name not in specs:
            return False
        spec = specs[name][0] if isinstance(specs[name], (tuple, list)) else specs[name]
        props = ((spec.get("parameters") or {}).get("properties") or {})
        if not isinstance(args, dict) or any(k not in props for k in args):
            return False
    return True


def _repair_calls(calls: list[dict], specs: dict[str, Any]) -> list[dict]:
    """Map decoded names/keys to the offered schema by similarity."""
    out = []
    for call in calls:
        if not isinstance(call, dict) or len(call) != 1:
            continue
        name, args = next(iter(call.items()))
        if name not in specs:
            if len(specs) == 1:
                name = next(iter(specs))
            else:
                name = max(specs, key=lambda s: difflib.SequenceMatcher(
                    None, str(name), str(s)).ratio())
                if difflib.SequenceMatcher(
                        None, str(next(iter(call))), name).ratio() < 0.5:
                    continue
        spec = specs[name][0] if isinstance(specs[name], (tuple, list)) else specs[name]
        props = (spec.get("parameters") or {}).get("properties") or {}
        fixed = {}
        for key, val in (args or {}).items():
            if key in props:
                fixed[key] = val
            elif props:
                match = max(props, key=lambda p: difflib.SequenceMatcher(
                    None, str(key), str(p)).ratio())
                if difflib.SequenceMatcher(None, str(key), str(match)).ratio() >= 0.7:
                    fixed[match] = val
        out.append({name: fixed})
    return out


class SchemaCallDecoder:
    def __init__(self, ckpt: str | Path = DEFAULT_CKPT, device: str | None = None):
        self.ckpt = Path(ckpt)
        self.device = device
        self._tok = None
        self._encoder = None
        self._head = None
        self._pieces: list[str] | None = None
        self._torch = None
        self._use_rust = os.environ.get(
            "REBAR_SCHEMA_CALL_BACKEND", "").strip().lower() in ("rust", "cq", "rust_cq")
        self._indexed = os.environ.get(
            "REBAR_SCHEMA_CALL_TOOL_INDICES", "1").strip().lower() not in (
                "0", "false", "no", "off")

    def _ensure(self):
        if self._head is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead

        self._torch = torch
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self._tok = AutoTokenizer.from_pretrained(str(DEFAULT_CACHE))
        encoder = AutoModel.from_pretrained(
            str(DEFAULT_CACHE), attn_implementation="sdpa", use_kernels=False
        )
        if DEFAULT_ENCODER_CKPT.is_file():
            ck = torch.load(str(DEFAULT_ENCODER_CKPT), map_location="cpu",
                            weights_only=False)
            sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
            enc_sd = {k[len("encoder."):]: v for k, v in sd.items()
                      if k.startswith("encoder.")}
            encoder.load_state_dict(enc_sd, strict=False)
        self._encoder = encoder.to(dev).eval()
        ck = torch.load(str(self.ckpt), map_location="cpu", weights_only=False)
        cfg = PointerCopyConfig(**(ck.get("config") or {}))
        self._head = PointerCopyGenHead(cfg).to(dev)
        self._head.load_state_dict(ck["state_dict"], strict=True)
        self._head.eval()

    def _vocab_pieces(self) -> list[str]:
        if self._pieces is None:
            self._pieces = token_pieces(self._tok)
        return self._pieces

    def generate(self, query: str, specs: dict[str, Any],
                 max_new_tokens: int = DEFAULT_MAX_TARGET_TOKENS) -> list[dict]:
        calls, _text = self.generate_with_text(query, specs, max_new_tokens)
        return calls

    def generate_with_text(self, query: str, specs: dict[str, Any],
                           max_new_tokens: int = DEFAULT_MAX_TARGET_TOKENS) -> tuple[list[dict], str]:
        src = build_source(query, specs, indexed=self._indexed)
        if self._use_rust:
            from organ.pointer_copy_runtime import generate_with_pointer_copy
            text = generate_with_pointer_copy(
                src, max_new_tokens=max_new_tokens,
                max_src_tokens=MAX_SOURCE_TOKENS) or ""
            names = [str(f["name"]) for f in normalize_tools(specs)[:8]]
            calls = parse_calls_text(text, tool_names=names)
            if os.environ.get("REBAR_SCHEMA_CALL_REPAIR", "").strip().lower() in (
                    "1", "true", "yes", "on"):
                calls = _repair_calls(calls, specs)
            return (calls if _valid_calls(calls, specs) else []), text
        self._ensure()
        torch = self._torch
        encoded = encode_source(
            self._tok, query, specs, indexed=self._indexed,
            max_length=MAX_SOURCE_TOKENS)
        input_ids = torch.tensor(
            [encoded["input_ids"]], dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(
            [encoded["attention_mask"]], dtype=torch.long, device=self.device)
        copy_source_mask = torch.tensor(
            [encoded["copy_source_mask"]], dtype=torch.bool, device=self.device)
        grammar = build_call_grammar(
            query, specs, self._vocab_pieces(),
            eos_token_id=self._tok.sep_token_id)
        with torch.no_grad():
            enc_hidden = self._encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            gen = self._head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=input_ids,
                src_attention_mask=attention_mask,
                copy_source_mask=copy_source_mask,
                max_new_tokens=max_new_tokens,
                top_p=0.0,
                grammar=grammar,
            )
        text = self._tok.decode(gen["token_ids"][0].tolist(),
                                skip_special_tokens=True)
        names = [str(f["name"]) for f in normalize_tools(specs)[:8]]
        calls = parse_calls_text(text, tool_names=names)
        if os.environ.get("REBAR_SCHEMA_CALL_REPAIR", "").strip().lower() in (
                "1", "true", "yes", "on"):
            calls = _repair_calls(calls, specs)
        return (calls if _valid_calls(calls, specs) else []), text
