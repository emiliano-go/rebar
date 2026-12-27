"""Deterministic NL -> restricted-DSL template compiler.

This is the deterministic arm: instead of asking a generative model to
invent shell text, map the request through a small ordered table of
templates. The output is the same DSL the engine parses, so the safety
properties are the engine's, not the compiler's: the compiler can only be
wrong about *which* allowed operation was meant, never about whether an
operation is allowed.

Multi-step requests are composed: the text is split on ``and then`` /
``then`` / ``and`` outside quotes and every clause must compile on its own;
otherwise the whole text is offered to the single-step table. A clause that
does not compile makes the composition fall back, never guess.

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
    # -- read ranges, head, tail --------------------------------------
    (r"show me lines (?P<start>\d+) to (?P<end>\d+) of (?P<path>.+)",
     "read {path} lines {start}-{end}"),
    (r"read lines (?P<start>\d+) to (?P<end>\d+) of (?P<path>.+)",
     "read {path} lines {start}-{end}"),
    (r"show the first (?P<n>\d+) lines of (?P<path>.+)", "head {n} {path}"),
    (r"show the last (?P<n>\d+) lines of (?P<path>.+)", "tail {n} {path}"),
    (r"read the first (?P<n>\d+) lines of (?P<path>.+)", "head {n} {path}"),
    (r"read the last (?P<n>\d+) lines of (?P<path>.+)", "tail {n} {path}"),
    (r"first (?P<n>\d+) lines of (?P<path>.+)", "head {n} {path}"),
    (r"last (?P<n>\d+) lines of (?P<path>.+)", "tail {n} {path}"),
    # -- count --------------------------------------------------------
    (r"count how many lines contain (?P<pattern>.+?) in (?P<path>.+)",
     "count {path} for {pattern}"),
    (r"count the lines containing (?P<pattern>.+?) in (?P<path>.+)",
     "count {path} for {pattern}"),
    (r"count the lines in (?P<path>.+)", "count {path}"),
    (r"count lines in (?P<path>.+)", "count {path}"),
    (r"how many lines are in (?P<path>.+)", "count {path}"),
    (r"count (?P<path>.+)", "count {path}"),
    # -- diff ---------------------------------------------------------
    (r"compare (?P<path>.+?) (?:with|to|and) (?P<other>.+)",
     "diff {path} to {other}"),
    (r"diff (?P<path>.+?) (?:with|to|and) (?P<other>.+)",
     "diff {path} to {other}"),
    (r"what changed between (?P<path>.+?) and (?P<other>.+)",
     "diff {path} to {other}"),
    # -- replace all / replace one ------------------------------------
    (r"replace (?:every|all) (?P<old>.+?) with (?P<new>.+?) in (?P<path>\S+)",
     "replace {path} all {old} with {new}"),
    (r"replace (?P<old>.+?) with (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    # -- insert / delete lines ----------------------------------------
    (r"insert (?P<content>.+?) after line (?P<line>\d+) in (?P<path>.+)",
     "insert {path} after {line} with {content}"),
    (r"insert (?P<content>.+?) before line (?P<line>\d+) in (?P<path>.+)",
     "insert {path} before {line} with {content}"),
    (r"add (?P<content>.+?) after line (?P<line>\d+) in (?P<path>.+)",
     "insert {path} after {line} with {content}"),
    (r"delete lines (?P<start>\d+) to (?P<end>\d+) from (?P<path>.+)",
     "delete {path} lines {start}-{end}"),
    (r"delete line (?P<start>\d+) from (?P<path>.+)",
     "delete {path} lines {start}-{start}"),
    # -- copy / move ---------------------------------------------------
    (r"copy (?P<src>.+?) to (?P<dst>.+)", "copy {src} to {dst}"),
    (r"move (?P<src>.+?) to (?P<dst>.+)", "move {src} to {dst}"),
    # -- remove / rmdir ------------------------------------------------
    (r"remove the directory (?P<path>.+)", "rmdir {path}"),
    (r"delete the directory (?P<path>.+)", "rmdir {path}"),
    (r"remove the file (?P<path>.+)", "remove {path}"),
    (r"delete the file (?P<path>.+)", "remove {path}"),
    (r"remove (?P<path>.+)", "remove {path}"),
    # -- mkdir / mkdirs ------------------------------------------------
    (r"make directories (?P<path>.+)", "mkdirs {path}"),
    (r"create the directories (?P<path>.+)", "mkdirs {path}"),
    (r"make the directory (?P<path>.+)", "mkdir {path}"),
    # -- corporate edit synonyms -------------------------------------
    (r"change the value of (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"update (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"set (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    # -- original single-step table ----------------------------------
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
    # a path is one word or quoted: "create an invoice for Cord 20.50 ..." made a directory
    (r"create (?P<path>[^\s'\"]+|'[^']+'|\"[^\"]+\")", "mkdir {path}"),
    (r"add the line (?P<content>.+) to (?P<path>\S+)",
     "append {content} to {path}"),
    (r"append (?P<content>.+) to (?P<path>\S+)",
     "append {content} to {path}"),
    (r"change (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"rename (?P<old>.+?) to (?P<new>.+?) in (?P<path>\S+)",
     "edit {path} replace {old} with {new}"),
    (r"rename (?P<src>.+?) to (?P<dst>.+)", "move {src} to {dst}"),
    (r"mark every unchecked box in (?P<path>\S+) as checked",
     "edit {path} replace '[ ]' with '[x]'"),
    (r"write (?P<content>.+) to (?P<path>\S+)",
     "write {path} with {content}"),
    (r"write (?P<path>\S+) with (?P<content>.+)",
     "write {path} with {content}"),
    (r"put (?P<content>.+) in (?P<path>\S+)",
     "write {path} with {content}"),
]

_COMPILED = [(re.compile("^" + pat + "$", re.IGNORECASE), out)
             for pat, out in _RULES]

_MULTI_SEPS = (" and then ", " after that ", " then ", " and ")
_MAX_DEPTH = 3


def _split_all_outside(text, sep):
    """Split on every occurrence of sep outside quotes."""
    parts = []
    quote = None
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in _QUOTES:
            quote = ch
            i += 1
            continue
        if text.startswith(sep, i):
            parts.append(text[start:i])
            i += len(sep)
            start = i
        else:
            i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _compile_one(text):
    for rx, template in _COMPILED:
        m = rx.match(text)
        if not m:
            continue
        try:
            fields = {k: quote(v.strip()) for k, v in m.groupdict().items()}
            return template.format(**fields)
        except (Unrepresentable, KeyError):
            return None
    return None


def _compile(text, depth):
    if depth < _MAX_DEPTH:
        for sep in _MULTI_SEPS:
            parts = _split_all_outside(text, sep)
            if len(parts) < 2:
                continue
            parts[0] = re.sub(r"^first,?\s+", "", parts[0],
                              flags=re.IGNORECASE)
            compiled = [_compile(part, depth + 1) for part in parts]
            if all(compiled):
                return "\n".join(compiled)
    return _compile_one(text)


def compile_nl(text):
    """Return a DSL command string (possibly several lines), or None."""
    text = " ".join(text.strip().split())
    return _compile(text, 0)


def compile_plan(text):
    """Compile a request into a structured plan envelope, or None."""
    compiled = compile_nl(text)
    if compiled is None:
        return None
    steps = [{"dsl": line, "why": ""} for line in compiled.splitlines()]
    return {"version": 1, "steps": steps}
