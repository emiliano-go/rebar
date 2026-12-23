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
DEFAULT_CKPT = Path("/data/agent-work/tmp/schema_call_head.pt")
DEFAULT_CACHE = ROOT / ".cache" / "modernbert-base"
DEFAULT_ENCODER_CKPT = ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"

_CALL_RE = re.compile(r"<call>\s*(.*?)\s*</call>", re.S)


def schema_line(fn: dict[str, Any]) -> str:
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
    return "%s(%s) - %s" % (name, ", ".join(bits), desc)


def tool_block(functions: Iterable[dict], target: str | None = None) -> str:
    funcs = [f for f in functions if isinstance(f, dict) and f.get("name")]
    if target:
        funcs.sort(key=lambda f: 0 if f.get("name") == target else 1)
    lines = [line for line in (schema_line(f) for f in funcs[:8]) if line]
    return "\n".join(lines)


def build_source(query: str, specs: dict[str, Any] | list[dict]) -> str:
    if isinstance(specs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v for v in specs.values()]
    else:
        funcs = list(specs)
    return "[TASK: CALL] User: %s\n[TOOLS]\n%s" % (query, tool_block(funcs))


def parse_calls_text(text: str) -> list[dict[str, dict[str, Any]]]:
    """Parse ``<call> name(arg=value, ...) </call>`` blocks."""
    def _call_name(node) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = _call_name(node.value)
            return (base + "." + node.attr) if base else None
        return None

    out: list[dict[str, dict[str, Any]]] = []
    for block in _CALL_RE.findall(text or ""):
        block = block.strip()
        if not block:
            continue
        try:
            node = ast.parse(block, mode="eval").body
        except Exception:
            continue
        name = _call_name(node.func) if isinstance(node, ast.Call) else None
        if not name:
            continue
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
        self._torch = None
        self._use_rust = os.environ.get(
            "REBAR_SCHEMA_CALL_BACKEND", "").strip().lower() in ("rust", "cq", "rust_cq")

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

    def generate(self, query: str, specs: dict[str, Any],
                 max_new_tokens: int = 160) -> list[dict]:
        calls, _text = self.generate_with_text(query, specs, max_new_tokens)
        return calls

    def generate_with_text(self, query: str, specs: dict[str, Any],
                           max_new_tokens: int = 160) -> tuple[list[dict], str]:
        src = build_source(query, specs)
        if self._use_rust:
            from organ.pointer_copy_runtime import generate_with_pointer_copy
            text = generate_with_pointer_copy(
                src, max_new_tokens=max_new_tokens, max_src_tokens=238) or ""
            calls = parse_calls_text(text)
            if os.environ.get("REBAR_SCHEMA_CALL_REPAIR", "").strip().lower() in (
                    "1", "true", "yes", "on"):
                calls = _repair_calls(calls, specs)
            return (calls if _valid_calls(calls, specs) else []), text
        self._ensure()
        torch = self._torch
        enc = self._tok(src, return_tensors="pt", truncation=True,
                        max_length=240).to(self.device)
        with torch.no_grad():
            enc_hidden = self._encoder(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            ).last_hidden_state
            gen = self._head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=enc["input_ids"],
                src_attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                top_p=0.0,
            )
        text = self._tok.decode(gen["token_ids"][0].tolist(),
                                skip_special_tokens=True)
        calls = parse_calls_text(text)
        if os.environ.get("REBAR_SCHEMA_CALL_REPAIR", "").strip().lower() in (
                "1", "true", "yes", "on"):
            calls = _repair_calls(calls, specs)
        return (calls if _valid_calls(calls, specs) else []), text
