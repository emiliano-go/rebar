"""Deterministic NL -> restricted-DSL template compiler.

This is arm (b) of the experiment: instead of asking a 3.08M byte model to
invent shell text, map the request through a small ordered table of
templates. The output is the same DSL the engine parses, so the safety
properties are the engine's, not the compiler's: the compiler can only be
wrong about *which* allowed operation was meant, never about whether an
operation is allowed.

Unmatched text returns ``None`` (an honest refusal), never a guess.
"""
import re

_UNSAFE = set(" \t\n;|&<>$`*?[]{}()!#~\\'\"")
_QUOTES = ("'", '"')


class Unrepresentable(ValueError):
    """An argument cannot be quoted for the engine's no-escape grammar."""


def quote(arg):
    """Quote only when needed. The engine strips one outer quote pair."""
    if arg and not (set(arg) & _UNSAFE):
        return arg
    if "'" not in arg:
        return "'" + arg + "'"
    if '"' not in arg and not (set(arg) & set("$`")):
        return '"' + arg + '"'
    raise Unrepresentable("argument mixes quotes with $ or `: %r" % arg)


# Ordered: the first matching pattern wins, so specific forms come first.
_RULES = [
    (r"read (?:the file )?(?P<path>.+)", "read {path}"),
    (r"show me (?P<path>.+)", "read {path}"),
    (r"list the files in the current directory", "list ."),
    (r"list the files in (?:the )?(?P<path>.+) directory", "list {path}"),
    (r"list the files in (?P<path>.+)", "list {path}"),
    (r"list (?P<path>.+)", "list {path}"),
    (r"what files are in (?P<path>.+?)\??", "list {path}"),
    (r"tell me the size of (?P<path>.+)", "stat {path}"),
    (r"is (?P<path>.+) a directory\??", "stat {path}"),
    (r"find the line containing (?P<pattern>\S+) in (?P<path>.+)",
     "search {path} for {pattern}"),
    (r"find (?P<pattern>.+) in (?P<path>.+)", "search {path} for {pattern}"),
    (r"make a directory called (?P<path>.+)", "mkdir {path}"),
    (r"create (?P<path>.+) containing (?P<content>.+)",
     "write {path} with {content}"),
    (r"create (?P<path>.+)", "mkdir {path}"),
    (r"add the line (?P<content>.+) to (?P<path>\S+)",
     "append {content} to {path}"),
    (r"append (?P<content>.+) to (?P<path>\S+)",
     "append {content} to {path}"),
    (r"change (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"rename (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"mark every unchecked box in (?P<path>\S+) as checked",
     "edit {path} replace '[ ]' with '[x]'"),
    (r"write (?P<content>.+) to (?P<path>\S+)",
     "write {path} with {content}"),
    (r"put (?P<content>.+) in (?P<path>\S+)",
     "write {path} with {content}"),
]

_COMPILED = [(re.compile("^" + pat + "$", re.IGNORECASE), out)
             for pat, out in _RULES]


def compile_nl(text):
    """Return a DSL command string, or None when no template matches."""
    text = " ".join(text.strip().split())
    for rx, template in _COMPILED:
        m = rx.match(text)
        if not m:
            continue
        try:
            fields = {k: quote(v.strip()) for k, v in m.groupdict().items()}
            return template.format(**fields)
        except Unrepresentable:
            return None
    return None
