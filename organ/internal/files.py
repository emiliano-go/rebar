"""F1 file reader: list, read and search files inside one declared root.

The root is fixed when the operations are built. Planner arguments are relative paths only.
A path is refused when it is absolute, contains a '..' part, or resolves (through symlinks)
to a location outside the root. Binary files, files over the size limit and non-regular files
are refused. Read results carry the file sha256, byte offsets and a `truncated` flag.
Search skips files it cannot read and says so in `skipped`; nothing is dropped silently.
"""

from __future__ import annotations

import codecs
import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from organ.graph.errors import GraphError, SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate

PRODUCER = "organ.internal.files"
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024
MIN_READ_BYTES = 4  # one UTF-8 character is at most 4 bytes
DEFAULT_READ_BYTES = 16384
MAX_READ_BYTES = 65536
DEFAULT_LIST_ENTRIES = 200
MAX_LIST_ENTRIES = 1000
DEFAULT_MATCHES = 50
MAX_MATCHES = 200
MAX_SCANNED_FILES = 2000
MAX_QUERY_CHARS = 256
SNIPPET_CHARS = 200

_PATH = {"type": "string", "description": "Path relative to the declared root."}

LIST_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": _PATH,
        "recursive": {"type": "boolean"},
        "max_entries": {"type": "integer"},
    },
    "required": [],
    "additionalProperties": False,
}

READ_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": _PATH,
        "offset": {"type": "integer", "description": "Byte offset to start at (default 0)."},
        "length": {"type": "integer", "description": "Bytes to read, 4 to 65536."},
    },
    "required": ["path"],
    "additionalProperties": False,
}

SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Literal text, no line breaks."},
        "path": {"type": "string", "description": "File or directory scope; default '.'."},
        "case_sensitive": {"type": "boolean"},
        "max_matches": {"type": "integer"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


class FileRefusal(Exception):
    """Internal: stops an operation with a status and a closed reason code."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class Entry:
    """One directory entry seen by a scan. `real` is set for regular files only."""

    rel: str
    kind: str  # file | dir | symlink | symlink_outside_root | other | unreadable
    size: int | None
    real: Path | None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inside(path: Path, root: Path) -> bool:
    return path == root or str(path).startswith(str(root) + os.sep)


class FileRoot:
    """A declared directory that all file operations are confined to."""

    def __init__(self, root: str | os.PathLike[str],
                 max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> None:
        if not isinstance(root, (str, os.PathLike)) or not os.fspath(root):
            raise GraphError("invalid_root", "root must be a non-empty path")
        real = os.path.realpath(os.fspath(root))
        if not os.path.isdir(real):
            raise GraphError("invalid_root", "root must be an existing directory")
        if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) \
                or max_file_bytes < 1:
            raise GraphError("invalid_limit", "max_file_bytes must be a positive integer")
        self.root = Path(real)
        self.max_file_bytes = max_file_bytes

    def resolve(self, rel: object) -> Path:
        """Map a planner path to a real path inside the root, or raise FileRefusal."""
        if not isinstance(rel, str):
            raise FileRefusal("failed", "wrong_type")
        if rel == "" or "\x00" in rel:
            raise FileRefusal("failed", "invalid_path")
        if os.path.isabs(rel):
            raise FileRefusal("blocked", "absolute_path")
        if ".." in rel.split("/"):
            raise FileRefusal("blocked", "path_traversal")
        real = Path(os.path.realpath(os.path.join(self.root, rel)))
        if not _inside(real, self.root):
            raise FileRefusal("blocked", "symlink_outside_root")
        return real

    def relative(self, real: Path) -> str:
        return os.path.relpath(real, self.root)

    def read_bytes(self, real: Path) -> bytes:
        """Read a whole regular file. Refuses non-regular, oversized and binary files."""
        try:
            # O_NONBLOCK keeps a FIFO from blocking the open; fstat then refuses it.
            fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        except (FileNotFoundError, NotADirectoryError):
            raise FileRefusal("missing", "not_found") from None
        except PermissionError:
            raise FileRefusal("failed", "permission_denied") from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise FileRefusal("blocked", "symlink_loop") from None
            raise FileRefusal("failed", "io_error") from None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise FileRefusal("failed", "not_regular_file")
            data = bytearray()
            while len(data) <= self.max_file_bytes:
                chunk = os.read(fd, min(65536, self.max_file_bytes + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
        finally:
            os.close(fd)
        if len(data) > self.max_file_bytes:
            raise FileRefusal("failed", "file_too_large")
        if b"\x00" in data:
            raise FileRefusal("failed", "binary_file")
        return bytes(data)

    def scan(self, start: Path, recursive: bool) -> Iterator[Entry]:
        """Yield entries under `start` in a deterministic order. Never follows directory links."""
        pending = [start]
        while pending:
            directory = pending.pop(0)
            try:
                names = sorted(os.listdir(directory))
            except OSError:
                yield Entry(self.relative(directory), "unreadable", None, None)
                continue
            subdirs: list[Path] = []
            for name in names:
                path = Path(os.path.join(directory, name))
                rel = self.relative(path)
                if path.is_symlink():
                    real = Path(os.path.realpath(path))
                    kind = "symlink" if _inside(real, self.root) else "symlink_outside_root"
                    yield Entry(rel, kind, None, None)
                elif path.is_dir():
                    yield Entry(rel, "dir", None, None)
                    subdirs.append(path)
                elif path.is_file():
                    yield Entry(rel, "file", path.stat().st_size, path)
                else:
                    yield Entry(rel, "other", None, None)
            if recursive:
                pending.extend(subdirs)


def decode_window(data: bytes, offset: int, length: int) -> tuple[str, int]:
    """Decode UTF-8 from data[offset:offset+length]. Returns (text, bytes_consumed).

    A partial character at the end of the window is left for the next read. A partial
    character at the start, or invalid UTF-8, refuses.
    """
    window = data[offset:offset + length]
    final = offset + len(window) == len(data)
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        text = decoder.decode(window, final=final)
    except UnicodeDecodeError:
        raise FileRefusal("failed", "invalid_utf8") from None
    return text, len(text.encode("utf-8"))


def _int_arg(args: dict[str, Any], name: str, default: int, low: int, high: int) -> int:
    value = args.get(name, default)
    if not low <= value <= high:
        raise FileRefusal("failed", f"invalid_{name}")
    return value


def _list(root: FileRoot, args: dict[str, Any]) -> OrganResult:
    start = root.resolve(args.get("path", "."))
    limit = _int_arg(args, "max_entries", DEFAULT_LIST_ENTRIES, 1, MAX_LIST_ENTRIES)
    if not start.exists():
        raise FileRefusal("missing", "not_found")
    entries: list[dict[str, Any]] = []
    refused: list[dict[str, str]] = []
    truncated = False
    if start.is_dir():
        scanned = root.scan(start, bool(args.get("recursive", False)))
    else:
        scanned = iter([Entry(root.relative(start), "file", start.stat().st_size, start)])
    for entry in scanned:
        if entry.kind in ("symlink_outside_root", "other", "unreadable"):
            refused.append({"path": entry.rel, "reason": entry.kind})
            continue
        if len(entries) >= limit:
            truncated = True
            break
        entries.append({"path": entry.rel, "type": entry.kind, "size": entry.size})
    value = {"path": root.relative(start), "entries": entries, "refused": refused,
             "truncated": truncated}
    return OrganResult(status="done", value=value,
                       evidence=(("collection", value, {"operation": "list"}),))


def _read(root: FileRoot, args: dict[str, Any]) -> OrganResult:
    real = root.resolve(args["path"])
    data = root.read_bytes(real)
    offset = args.get("offset", 0)
    if offset < 0 or offset > len(data):
        raise FileRefusal("failed", "invalid_offset")
    length = _int_arg(args, "length", DEFAULT_READ_BYTES, MIN_READ_BYTES, MAX_READ_BYTES)
    text, consumed = decode_window(data, offset, length)
    end = offset + consumed
    digest = sha256_hex(data)
    value = {"path": root.relative(real), "sha256": digest, "size": len(data),
             "offset": offset, "end_offset": end, "text": text, "truncated": end < len(data)}
    source = {"path": value["path"], "sha256": digest, "offset": offset, "end_offset": end}
    return OrganResult(status="done", value=value, evidence=(("text", text, source),))


def _search_file(root: FileRoot, real: Path, query: str, case_sensitive: bool,
                 budget: int) -> tuple[list[dict[str, Any]], str | None, bool]:
    """Return (matches, skip_reason, more). `more` is True if matches were left over."""
    data = root.read_bytes(real)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [], "invalid_utf8", False
    haystack = text if case_sensitive else text.lower()
    needle = query if case_sensitive else query.lower()
    if len(haystack) != len(text):
        return [], "case_fold_changes_length", False
    digest = sha256_hex(data)
    found: list[dict[str, Any]] = []
    # Walk matches left to right, counting bytes, lines and snippets incrementally.
    position, byte_pos, line = 0, 0, 1
    index = haystack.find(needle)
    while index != -1 and len(found) < budget:
        byte_pos += len(text[position:index].encode("utf-8"))
        line += text.count("\n", position, index)
        position = index
        line_start = text.rfind("\n", 0, index) + 1
        line_end = text.find("\n", index)
        snippet = text[line_start:len(text) if line_end == -1 else line_end]
        found.append({"line": line, "byte_offset": byte_pos, "sha256": digest,
                      "snippet": snippet[:SNIPPET_CHARS],
                      "snippet_truncated": len(snippet) > SNIPPET_CHARS})
        index = haystack.find(needle, index + 1)
    return found, None, index != -1


def _search(root: FileRoot, args: dict[str, Any]) -> OrganResult:
    query = args["query"]
    if not query or len(query) > MAX_QUERY_CHARS or "\n" in query or "\r" in query:
        raise FileRefusal("failed", "invalid_query")
    start = root.resolve(args.get("path", "."))
    limit = _int_arg(args, "max_matches", DEFAULT_MATCHES, 1, MAX_MATCHES)
    case_sensitive = bool(args.get("case_sensitive", True))
    if start.is_dir():
        candidates = root.scan(start, True)
    elif start.is_file():
        candidates = iter([Entry(root.relative(start), "file", None, start)])
    else:
        raise FileRefusal("missing", "not_found")
    matches: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    scanned = 0
    truncated = False
    for entry in candidates:
        if entry.kind != "file" or entry.real is None:
            if entry.kind in ("symlink", "symlink_outside_root", "other", "unreadable"):
                skipped.append({"path": entry.rel, "reason": entry.kind})
            continue
        if scanned >= MAX_SCANNED_FILES or len(matches) >= limit:
            truncated = True
            break
        scanned += 1
        try:
            found, reason, more = _search_file(root, entry.real, query, case_sensitive,
                                               limit - len(matches))
        except FileRefusal as refusal:
            skipped.append({"path": entry.rel, "reason": refusal.reason})
            continue
        if reason is not None:
            skipped.append({"path": entry.rel, "reason": reason})
        truncated = truncated or more
        for match in found:
            match["path"] = entry.rel
            matches.append(match)
    value = {"query": query, "scope": root.relative(start), "matches": matches[:limit],
             "files_scanned": scanned, "skipped": skipped, "truncated": truncated}
    return OrganResult(status="done", value=value,
                       evidence=(("collection", value, {"operation": "search"}),))


def guarded(parameters: dict[str, Any],
            handler: Callable[[dict[str, Any]], OrganResult]
            ) -> Callable[[dict[str, Any]], OrganResult]:
    """Wrap a handler so schema violations and refusals come back as typed results."""

    def invoke(args: dict[str, Any]) -> OrganResult:
        try:
            validate(args, parameters)
        except SchemaError as exc:
            return OrganResult(status="failed", reason=exc.reason)
        try:
            return handler(args)
        except FileRefusal as refusal:
            return OrganResult(status=refusal.status, reason=refusal.reason)
    return invoke


def file_operations(root: str | os.PathLike[str],
                    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> tuple[Operation, ...]:
    """Return F1_list, F1_read and F1_search bound to `root`. All are read-only."""
    declared = FileRoot(root, max_file_bytes)
    return (
        Operation(name="F1_list", parameters=LIST_PARAMETERS, access="read",
                  invoke=guarded(LIST_PARAMETERS, lambda a: _list(declared, a)),
                  producer=PRODUCER),
        Operation(name="F1_read", parameters=READ_PARAMETERS, access="read",
                  invoke=guarded(READ_PARAMETERS, lambda a: _read(declared, a)),
                  producer=PRODUCER),
        Operation(name="F1_search", parameters=SEARCH_PARAMETERS, access="read",
                  invoke=guarded(SEARCH_PARAMETERS, lambda a: _search(declared, a)),
                  producer=PRODUCER),
    )
