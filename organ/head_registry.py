"""Registry of the optional neural tool-use heads shipped under ``models/``.

The 150M core and the deterministic pipeline are the fallback for a fresh
checkout: ``models/`` is git-ignored, so a checkout that has not received the
shipped head artifacts must still run.  The task heads are therefore enabled
by presence of their shipped checkpoint, not by an unconditional default:

* shipped checkpoint present -> the head is on, unless its entry opts into
  ``"default": "off"`` (the remaining local decision heads are opt-in because
  the full MT ablation showed them net-negative);
* no shipped checkpoint -> the head stays off (the deterministic default);
* explicit ``0``/``off``/``false``/``no`` always disables it;
* explicit ``1``/``on``/``true``/``yes`` forces it on (the organ's own
  loader then falls back to its model-free path when the file is missing).

``apply_defaults`` turns that policy into the environment switches the
harness and organs already read.  It uses ``setdefault`` semantics, so a run
that names a switch keeps its choice.  The registry is the single list of
which heads exist and where their shipped artifact lives; tests hold the
switches and paths to it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional

REPO = Path(__file__).resolve().parents[1]

try:
    from . import policy_config as _policy
except ImportError:  # flat import path (script/test)
    import policy_config as _policy


def _head_env(name: str) -> dict:
    return dict((_policy.section("head_env").get(name) or {}))


def _env_name(name: str, fallback: str) -> str:
    return str(_head_env(name).get("env") or fallback)


def _legacy_envs(name: str) -> tuple:
    return tuple(_head_env(name).get("legacy") or ())

#: Explicit truthy / falsy spellings accepted by every head switch.
ON = frozenset({"1", "true", "yes", "on"})
OFF = frozenset({"0", "false", "no", "off"})

#: name -> registry entry.  ``path`` is relative to the checkout root and is
#: where the shipped artifact lives; ``ckpt_env`` is the path override read
#: by the organ's loader ('' when the loader already uses the shipped path).
HEADS: Dict[str, Dict[str, str]] = {
    "function_planner": {
        "env": _env_name("function_planner", "REBAR_FUNCTION_PLANNER"),
        "legacy_env": _legacy_envs("function_planner"),
        "path": "models/function_planner/function_planner.pt",
        "ckpt_env": "REBAR_FUNCTION_PLANNER_CKPT",
        "organ": "model/function_planner.py",
    },
    "schema_call_decoder": {
        "env": _env_name("schema_call_decoder", "REBAR_SCHEMA_DECODER"),
        "legacy_env": _legacy_envs("schema_call_decoder"),
        "path": "models/schema_call_decoder/schema_call_head.pt",
        "ckpt_env": "REBAR_SCHEMA_CALL_CKPT",
        "organ": "model/schema_call_decoder.py",
    },
    "argument_head": {
        "env": _env_name("argument_head", "REBAR_ARG_HEAD"),
        "legacy_env": _legacy_envs("argument_head"),
        "path": "models/function_call_head/argument_head.npz",
        "ckpt_env": "REBAR_ARG_HEAD_WEIGHTS",
        "organ": "organ/function_call_head.py",
    },
    "function_call_head": {
        "env": _env_name("function_call_head", "REBAR_NEURAL_ROUTE"),
        "legacy_env": _legacy_envs("function_call_head"),
        "path": "models/function_call_head/function_call_head.npz",
        "ckpt_env": "REBAR_FC_HEAD_WEIGHTS",
        "organ": "organ/function_call_head.py",
    },
    "toolset_selector": {
        "env": "REBAR_TOOLSET_SELECT",
        "path": "models/toolset/toolset.bin",
        "ckpt_env": "REBAR_TOOLSET_MODEL",
        "organ": "organ/toolset_select.py",
    },
    "method_select": {
        "env": "REBAR_METHOD_SELECT",
        "path": "models/method_select/method_select.npz",
        "ckpt_env": "REBAR_METHOD_SELECT_WEIGHTS",
        "organ": "organ/method_select.py",
    },
    "mt_planner": {
        "env": "REBAR_MT_PLANNER",
        "path": "models/mt_planner/mt_planner.pt",
        "ckpt_env": "REBAR_MT_PLANNER_CKPT",
        "organ": "organ/mt_plan.py",
    },
    "conversation_head": {
        "default": "off",
        "env": "REBAR_CONVERSATION_HEAD",
        "path": "models/conversation_head/conversation_head.pt",
        "ckpt_env": "REBAR_CONVERSATION_HEAD_CKPT",
        "organ": "organ/conversation_head.py",
    },
    "method_choice_head": {
        "env": "REBAR_METHOD_CHOICE_HEAD",
        "path": "models/method_choice_head/method_choice_head.npz",
        "ckpt_env": "REBAR_METHOD_CHOICE_HEAD_CKPT",
        "organ": "organ/method_choice_head.py",
    },
    "clause_scope_head": {
        "default": "off",
        "env": "REBAR_CLAUSE_SCOPE_HEAD",
        "path": "models/clause_scope_head/clause_scope_head.pt",
        "ckpt_env": "REBAR_CLAUSE_SCOPE_HEAD_CKPT",
        "organ": "organ/clause_scope_head.py",
    },
    "reference_source_head": {
        "default": "off",
        "env": "REBAR_REFERENCE_SOURCE_HEAD",
        "path": "models/reference_source_head/reference_source_head.pt",
        "ckpt_env": "REBAR_REFERENCE_SOURCE_HEAD_CKPT",
        "organ": "organ/reference_source_head.py",
    },
    "actionability_head": {
        "default": "off",
        "env": "REBAR_ACTIONABILITY_HEAD",
        "path": "models/actionability_head/actionability_head.pt",
        "ckpt_env": "REBAR_ACTIONABILITY_HEAD_CKPT",
        "organ": "organ/actionability_head.py",
    },
}


def shipped_path(name: str, root: Optional[Path] = None) -> Path:
    """The artifact path inside the checkout, whether or not it exists."""
    return Path(root or REPO) / HEADS[name]["path"]


def shipped_available(name: str, root: Optional[Path] = None) -> bool:
    """Whether the released head artifact is present in this checkout."""
    return shipped_path(name, root).is_file()


def checkpoint_path(name: str, root: Optional[Path] = None) -> str:
    """The path the loader should use: env override, then shipped artifact.

    The fallback is the shipped path even when missing so callers can test
    presence and report it; organs with an additional model-free fallback
    keep that fallback in their own loader.
    """
    env = HEADS[name].get("ckpt_env", "")
    raw = os.environ.get(env, "").strip() if env else ""
    return raw or str(shipped_path(name, root))


def _switch(name: str, env=None) -> Optional[bool]:
    source = os.environ if env is None else env
    entry = HEADS[name]
    for key in [entry["env"]] + list(entry.get("legacy_env", ())):
        raw = str(source.get(key, "")).strip().lower()
        if raw in OFF:
            return False
        if raw in ON:
            return True
    return None


def head_enabled(name: str, root: Optional[Path] = None) -> bool:
    """Switch state: explicit env wins, otherwise the shipped artifact."""
    explicit = _switch(name)
    if explicit is not None:
        return explicit
    if HEADS[name].get("default") == "off":
        return False
    return shipped_available(name, root)


def apply_defaults(
    environ: Optional[Mapping[str, str]] = None,
    root: Optional[Path] = None,
) -> Dict[str, str]:
    """Enable every shipped head the run did not explicitly configure.

    Returns the switches this call set.  Existing values (including an
    explicit ``0``) are never overwritten.  When a planner head turns on,
    the schema decoder mode defaults to ``fallback`` so a learned decoder
    only fills turns or arguments the deterministic planner left incomplete
    instead of replacing complete calls.
    """
    env = os.environ if environ is None else environ
    changed: Dict[str, str] = {}
    for name, entry in HEADS.items():
        names = [entry["env"]] + list(entry.get("legacy_env", ()))
        if any(key in env for key in names):
            continue
        if entry.get("default") == "off":
            continue
        if shipped_available(name, root):
            for key in names:
                env[key] = "1"
                changed[key] = "1"
    planner_on = _switch("function_planner", env) is True
    decoder_on = _switch("schema_call_decoder", env) is True
    mode_cfg = _head_env("schema_decoder_mode")
    mode_names = [str(mode_cfg.get("env") or "REBAR_SCHEMA_DECODER_MODE")]
    mode_names += [str(key) for key in (mode_cfg.get("legacy") or ())]
    if (planner_on or decoder_on) and not any(key in env for key in mode_names):
        for key in mode_names:
            env[key] = "fallback"
            changed[key] = "fallback"
    return changed


def status(root: Optional[Path] = None) -> Dict[str, Dict[str, object]]:
    """Per-head state for a report or a diagnostics command (never raises)."""
    out: Dict[str, Dict[str, object]] = {}
    for name, entry in HEADS.items():
        out[name] = {
            "env": entry["env"],
            "path": entry["path"],
            "shipped": shipped_available(name, root),
            "default": entry.get("default", "on"),
            "enabled": head_enabled(name, root),
        }
    return out
