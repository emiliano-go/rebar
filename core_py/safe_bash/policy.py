"""Shared limits, verb tiers and fixed patterns for the safe bash bridge."""

import os
import re

#: Verbs that only inspect the workspace: they run without a confirmation.
READ_ONLY = frozenset(("read", "head", "tail", "list", "stat", "search",
                      "count", "diff"))
#: Verbs that change the workspace: every one of them needs a confirmation.
WRITE = frozenset(("write", "append", "edit", "replace", "insert", "delete",
                   "copy", "move", "remove", "rmdir", "mkdir", "mkdirs", "undo"))
#: A write subset that is destructive enough to preview in a shadow copy.
DESTRUCTIVE = frozenset(("remove", "rmdir", "move", "copy", "delete"))

MAX_EXPAND_FILES = 32
MAX_TREE = 512
MAX_PLAN_STEPS = 32
SUMMARY_AT = 30
FULL_OUTPUT_CAP = 4000

PLACEHOLDER = re.compile(r"<([A-Z]+)_(\d+)>")
FILE_VERB = re.compile(
    r"\b(?:read|show|list|open|find|search|grep|count|head|tail|diff|compare"
    r"|write|append|edit|replace|insert|delete|remove|copy|move|mkdir|create"
    r"|stat|size|cat|rm|rmdir|chmod)\b", re.I)
DOCS_WORDS = re.compile(
    r"\b(?:documents?|docs?|repository|repo|codebase|archive|inbox|"
    r"knowledge base)\b", re.I)
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")


def enabled():
    """Operational kill switch; the wiring is on by default."""
    return os.environ.get("REBAR_SAFE_BASH", "1").strip().lower() not in (
        "0", "off", "false", "no")
