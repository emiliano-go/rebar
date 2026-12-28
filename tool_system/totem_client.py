"""Totem MCP client for REBAR.

Speaks JSON-RPC 2.0 over stdio to the `totem-mcp` server (the dsh-totem
memory store). One lazy long-lived connection per process; every call is
synchronous. All failures raise TotemError - callers decide whether that
is fatal. REBAR uses this as a mirror for its facts layer, so a Totem
failure must never break the deterministic path.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import subprocess
import tempfile

DEFAULT_COMMAND = "totem-mcp"
# REBAR's memory is its own store. This used to default to the coding agent's
# LIVE engineering store at the git root, which put a person's facts beside
# build notes and let an agent session read them. It now sits beside the organ's
# other owner data. A fresh path needs no setup: the server creates
# .totem/totem.db and runs its migrations on the first write, which was checked
# against a scratch directory before this default changed.
DEFAULT_HOME = os.path.join(os.path.expanduser("~"), ".rebar")


def default_project():
    """The directory whose .totem store holds REBAR's memory.

    An explicit REBAR_TOTEM_PROJECT still wins, so a deployment can put the
    store on another volume or another machine.
    """
    explicit = os.environ.get("REBAR_TOTEM_PROJECT", "").strip()
    if explicit:
        return explicit
    return os.path.join(DEFAULT_HOME, "memory")


DEFAULT_PROJECT = default_project()


class TotemError(Exception):
    pass


class TotemClient:
    # The store caps the size of its own reply and says so in an envelope
    # rather than refusing. A search asking for more than the cap therefore
    # comes back cut, and a cut reply read as a plain dict holds no results:
    # the emptiest possible answer to a question that had thousands. The ask is
    # halved until the reply fits, which walks a hundred down to one item in
    # eight tries, so a cap of any size above zero is reached.
    SHRINK_TRIES = 8

    def __init__(self, command=None, project=None, timeout=30):
        self.command = command or os.environ.get("REBAR_TOTEM_CMD", DEFAULT_COMMAND)
        self.project = project or default_project()
        self.timeout = timeout
        self.proc = None
        self._id = 0
        self._runtime = None

    #, containment -------------------------------------------------

    def _runtime_dir(self):
        """A writable directory the store's side effects can land in.

        The store's own data path is named on every call, so this is only the
        scratch space its start-up wants: somewhere to put the agent
        documentation it installs and the project directory it believes it is
        opening.
        """
        base = os.path.join(
            os.environ.get("REBAR_DATA_ROOT") or DEFAULT_HOME, "totem-runtime")
        try:
            os.makedirs(base, exist_ok=True)
            probe = os.path.join(base, ".writable")
            with open(probe, "w") as fh:
                fh.write("")
            os.remove(probe)
            return base
        except OSError:
            pass
        if self._runtime is None:
            self._runtime = tempfile.mkdtemp(prefix="rebar-totem-runtime-")
        return self._runtime

    def _child_env(self):
        """The environment the store's process gets.

        On its first write the server installs agent documentation: it appends
        an AGENTS.md to the directory it was started in and copies a skill file
        into the home directory it sees. REBAR wants neither. A memory store
        that edits the folder REBAR happened to be launched in is changing a
        person's project on their behalf, and on a machine whose home cannot be
        written the same step fails the write outright, which is how this was
        found.

        Moving HOME cannot reach the data, because every call names the store it
        wants. It can reach the server's user-level store, which is derived from
        home and would fork into a second empty database, so that path is pinned
        where it already lives whenever that location can be written.
        """
        base = self._runtime_dir()
        env = dict(os.environ)
        user_db = env.get("TOTEM_USER_DB") or os.path.join(
            os.path.expanduser("~"), ".local", "share", "totem", "totem.db")
        parent = os.path.dirname(user_db) or "."
        if os.access(parent, os.W_OK) or os.access(user_db, os.W_OK):
            env["TOTEM_USER_DB"] = user_db
        env["HOME"] = base
        env["XDG_CONFIG_HOME"] = os.path.join(base, ".config")
        cache = os.path.join(os.path.expanduser("~"), ".cache")
        env["XDG_CACHE_HOME"] = (cache if os.access(cache, os.W_OK)
                                 else os.path.join(base, ".cache"))
        return env

    #, transport ----------------------------------------------------

    def connect(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = subprocess.Popen(
            [self.command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=self._runtime_dir(), env=self._child_env())
        self._id = 0
        res = self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "rebar", "version": "1.0"}})
        if "result" not in res:
            raise TotemError("initialize failed: %s" % json.dumps(res)[:200])
        self._notify("notifications/initialized")

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                _fell_back()
                pass
            self.proc.terminate()
            self.proc = None

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise TotemError("totem server closed the pipe")
        return json.loads(line)

    def _rpc(self, method, params):
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id,
                    "method": method, "params": params})
        while True:
            res = self._read()
            if res.get("id") == self._id:
                return res
            # ignore server-initiated messages

    def _notify(self, method):
        self._send({"jsonrpc": "2.0", "method": method})

    #, tool calls ---------------------------------------------------

    def _call(self, tool, args):
        self.connect()
        res = self._rpc("tools/call", {"name": tool, "arguments": args})
        if res.get("error"):
            raise TotemError(res["error"].get("message", "tool error"))
        out = res.get("result", {})
        if out.get("isError"):
            raise TotemError("tool %s failed" % tool)
        text = ""
        for c in out.get("content", []):
            if c.get("type") == "text":
                text = c.get("text", "")
                break
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return text
        if isinstance(parsed, dict) and "error" in parsed:
            # embedded errors come shaped either way: {"error":
            # {"message": ...}} or a bare string - handle both
            e = parsed["error"]
            msg = e.get("message", e) if isinstance(e, dict) else e
            raise TotemError(str(msg)[:300])
        return parsed

    #, memory API used by REBAR --------------------------------------

    def memory_create(self, mtype, title, statement, tags, metadata=None,
                      asserted_by="user", project=None, valid_from=None,
                      valid_to=None, evidence=None, provenance=None,
                      confidence=None, importance=None, supersedes_id=None):
        """Create a memory item; returns the raw tool result (dict/str).

        valid_from is the moment the statement became true, not the moment it
        was written, so a memory of an old event can be recalled by when it
        happened. Both bounds are ISO strings and are omitted when unknown,
        which keeps an undated memory honest rather than dated by accident.

        evidence, provenance, confidence and importance are optional and only
        sent when given: an import restores what an export carried, and nothing
        is invented for a field the source did not have.

        supersedes_id makes this statement the successor of another one. The
        store marks the older item superseded and records a typed edge between
        them, which is why a correction is written as a new item here rather
        than as an edit of the old one: an edit keeps only the latest value, and
        "what did I say it was before" is a question about the older one.
        """
        args = {"type": mtype, "title": title, "statement": statement,
                "tags": tags, "asserted_by": asserted_by,
                "project": project or self.project}
        if metadata:
            args["metadata"] = metadata
        if valid_from:
            args["valid_from"] = valid_from
        if valid_to:
            args["valid_to"] = valid_to
        if evidence:
            args["evidence"] = evidence
        if provenance:
            args["provenance"] = provenance
        if confidence is not None:
            args["confidence"] = confidence
        if importance is not None:
            args["importance"] = importance
        if supersedes_id:
            args["supersedes_id"] = supersedes_id
        return self._call("memory_create_tool", args)

    def memory_search(self, query, tags=None, limit=10, types=None,
                      project=None, require_all_tags=False,
                      include_expired=False, include_stale=False):
        """Memories matching the query, or an error - never a silent empty.

        The store truncates a reply that exceeds its own output cap and returns
        an envelope describing the cut. That envelope is a dict with no result
        key, so the client used to hand back an empty list: a search for a
        hundred items answered "nothing found" while fifty answered with a
        hundred and eighty. A cut reply is now asked for again, smaller, and a
        reply that is still cut is raised rather than reported as an empty
        store, because "I have nothing" is a claim and "I could not ask" is not.
        """
        want = max(1, int(limit or 10))
        for _ in range(self.SHRINK_TRIES):
            args = {"query": query, "limit": want,
                    "project": project or self.project}
            if tags:
                args["tags"] = tags
            if types:
                args["types"] = types
            if include_expired:
                # A copy that drops what is no longer true is not a copy of the
                # record; corrections and supersessions are the interesting part.
                args["include_expired"] = True
            if include_stale:
                args["include_stale"] = True
            res = self._call("memory_search_tool", args)
            if not self._truncated_reply(res):
                break
            want = max(1, want // 2)
        else:
            raise TotemError(
                "the store cut this reply down to one item at a time, so it is "
                "not an empty result and it is not reported as one")
        items = self._items(res)
        if require_all_tags and tags:
            need = set(tags)
            items = [it for it in items
                     if need.issubset(set(it.get("tags", [])))]
        return items

    @staticmethod
    def _truncated_reply(res):
        """Whether the store cut its own reply rather than answering it."""
        return (isinstance(res, dict) and res.get("truncated") is True
                and "preview" in res)

    @staticmethod
    def _items(res):
        """Search results come as a list or as {'results': [...]}.

        A reply this client does not recognise is not an empty store, and it
        raises instead of reading as one: the truncation envelope above was
        read as no results for as long as it existed, and nothing anywhere said
        so. Only a genuine empty list or an empty string means nothing matched.
        """
        if isinstance(res, list):
            return res
        if isinstance(res, str):
            return []
        if isinstance(res, dict):
            for key in ("results", "items", "memories"):
                if isinstance(res.get(key), list):
                    return res[key]
            if "id" in res:
                return [res]
        raise TotemError(
            "this reply is not a result set, so the answer is unknown rather "
            "than empty: %s" % str(res)[:160])

    def memory_update(self, mid, statement=None, reason="rebar update",
                       metadata=None, title=None, project=None, valid_to=None,
                       tags=None):
        """Amend one memory, or close its window without restating it.

        valid_to is how a superseded statement stops being true at a moment
        rather than being deleted: the item stays in the store for an as-of read
        and stops answering questions about now. tags, when given, replaces
        the row's tag list - that is how a row written before ownership tags
        is claimed for a workspace (see memory_ownership).
        """
        args = {"id": mid, "reason": reason,
                "project": project or self.project}
        if title is not None:
            args["title"] = title
        if statement is not None:
            args["statement"] = statement
        if metadata is not None:
            args["metadata"] = metadata
        if tags is not None:
            args["tags"] = tags
        if valid_to is not None:
            args["valid_to"] = valid_to
        return self._call("memory_update_tool", args)

    def memory_delete(self, mid, reason, project=None):
        return self._call("memory_delete_tool",
                          {"id": mid, "reason": reason,
                           "project": project or self.project})

    def memory_relations(self, mid, project=None):
        """The typed edges into and out of one memory.

        A supersede is an edge, not a field, so following a correction to what
        it replaced means reading the graph. The client exposed create, search,
        update and delete, which left the store's own relations unreachable from
        the product that writes them.
        """
        return self._call("memory_relations_tool",
                          {"id": mid, "project": project or self.project})


# process-wide shared client (REBAR_TOTEM gate lives in tool_ctl)
_SHARED = None


def shared_client():
    global _SHARED
    if _SHARED is None:
        _SHARED = TotemClient()
    return _SHARED
