"""Rebar as an embeddable model API, in process, versioned.

This is the stable facade for code that wants Rebar's behaviour without the
MCP server or the HTTP API: a harness, a notebook, another product. It is
deliberately thin - every method names an engine operation that already
exists - and deliberately versioned, because an embedding surface that
changes shape with the engine is not an API, it is an import.

    from model_api import ModelAPI
    with ModelAPI(user="default") as model:
        print(model.health()["windows"]["document"]["window"])
        model.ingest("docs/")
        answer = model.ask("what does the contract say about renewal?")
        print(answer.get("answer") or answer.get("detail"))

The interface, grouped as the owner asked (``API_VERSION`` is the version):

    turns        ask, turn, ingest
    records      records
    memory       memory
    retrieval    retrieve
    context      document_context
    windows      window, set_window, set_document_window
    profile      profile, set_profile
    caps         caps, set_caps, reset_caps
    health       health, metrics

Compatibility contract for 1.x: method names and the keys documented in
their docstrings stay; new keys and methods may be added; a method is only
removed in a new major version, after one minor version that returns it with
a deprecation note. The engine's raw result dict is returned untouched under
"raw" where a wrapper would otherwise have to guess, so a caller can always
reach a field this facade has not learned yet.

In-process means in this interpreter: :mod:`tool_system.engine_inproc` opens
the engine directly (the same class rebar-mcp's own tests use) instead of the
MCP proxy. It finds the rebar-mcp checkout through REBAR_MCP_HOME, the
installed package, or the sibling directory. ``in_process=False`` is the
escape hatch for a deployment that only has the proxy installed.
"""
import os
import time

from core_py import harness_caps

API_VERSION = "1.0"
API_STABILITY = "stable"


def _engine_class(in_process):
    if in_process:
        from engine_inproc import ToolCtl
        return ToolCtl
    from rebartools.tool_ctl import ToolCtl
    return ToolCtl


class ModelAPI:
    """One Rebar model instance, in process, with a stable method set."""

    api_version = API_VERSION

    def __init__(self, user="default", data=None, registry=None, policy=None,
                 hooks=(), settings_file=None, in_process=True,
                 hooks_raise=True):
        ToolCtl = _engine_class(in_process)
        try:
            import harness_status
            harness_status.apply_process_defaults()
        except Exception:
            pass  # a missing deployment surface must not break embedding
        self.in_process = bool(in_process)
        self._started = time.time()
        self.user = user
        self.settings_file = settings_file
        self._ctl = ToolCtl(user=user, data=data, registry=registry,
                            policy=policy, hooks=hooks,
                            hooks_raise=hooks_raise)

    # -- lifecycle -------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Release the engine's archive and cache handles, if it holds any."""
        closer = getattr(self._ctl, "close", None)
        if callable(closer):
            closer()

    @property
    def controller(self):
        """The underlying engine. Not part of the stable API."""
        return self._ctl

    @property
    def data(self):
        return getattr(self._ctl, "data", None)

    def _root(self):
        """What the caps module reads settings from (workspace or file)."""
        return self.settings_file or self.data

    # -- turns -----------------------------------------------------------
    def ask(self, text, session_id=None, files=None):
        """One turn from text. Returns the engine's result dict.

        Stable keys a caller may rely on: ``status`` ("done" or "abstain"),
        ``answer``/``detail`` (the text), ``tool`` and ``action`` when a tool
        ran, ``trace`` when the decision trace is attached.
        """
        return self._ctl.handle(str(text), session_id=session_id,
                                files=files)

    def turn(self, messages, session_id=None):
        """One turn from an OpenAI-style message list (or a plain string).

        Only the last human message is Rebar's input, exactly as the HTTP
        surface reads it: the engine is stateless per turn and session memory
        is what carries a referent forward. A trailing ``[rebar-session:id]``
        mark on the message selects the session when ``session_id`` is unset.
        """
        if isinstance(messages, str):
            return self.ask(messages, session_id=session_id)
        from api_text import extract_user_text, _strip_session_mark
        text = extract_user_text(messages or [])
        if session_id is None:
            for message in reversed(messages or []):
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, list):
                        content = " ".join(
                            part.get("text", "") for part in content
                            if isinstance(part, dict))
                    _, found = _strip_session_mark(str(content or ""))
                    session_id = found
                    break
        return self.ask(text, session_id=session_id)

    def ingest(self, path, everything=False):
        """Read a file or folder into the document archive for this instance."""
        return self._ctl._docs_ingest(path, everything)

    # -- records / memory / retrieval / context --------------------------
    def records(self, limit=60):
        """Every record tool's fields and recent rows, read-only."""
        tools, total = {}, 0
        for name, tool in sorted((getattr(self._ctl, "tools", None) or {}).items()):
            try:
                rows = self._ctl._read(name) or []
            except Exception:
                rows = []
            tools[name] = {"fields": list((tool.get("fields") or {}).keys()),
                           "actions": tool.get("actions") or [],
                           "count": len(rows),
                           "records": rows[-int(limit):]}
            total += len(rows)
        return {"user": getattr(self._ctl, "user", "default"),
                "total": total, "tools": tools}

    def memory(self, limit=60, history=False, full=False):
        """What this instance remembers, across the four memory systems."""
        from api_views import _memory_payload
        return _memory_payload(limit=limit, history=history, full=full,
                               user=getattr(self._ctl, "user", None),
                               controller=self._ctl)

    def retrieve(self, query, k=None):
        """Ranked document spans for a query, inside the document window.

        Returns the admitted spans plus the ``document_context`` report the
        consumer wrote: budget, used, found, dropped. Retrieval runs only over
        an archive ingested in this instance; with none loaded the reason is
        named rather than an empty list pretending there was nothing to find.
        """
        docs = getattr(self._ctl, "docs", None)
        if not isinstance(docs, dict) or not docs.get("ctx"):
            return {"query": query, "spans": [],
                    "reason": "no_document_archive_loaded",
                    "hint": "call ingest(path) first"}
        from organ.consumer import consumer_text
        k = int(k) if k is not None else harness_caps.get(
            "retrieval_k", self._root())
        spans = consumer_text.ranked_spans(query, docs.get("L"), docs["ctx"],
                                           k=k)
        return {"query": query,
                "spans": [{"file": fname, "text": text}
                          for text, fname in spans],
                "document_context": docs["ctx"].get("document_context")}

    def document_context(self, query=None, budget=None):
        """The document context window, its budgets, and a live retrieval.

        This is the harness budget, not the attention window: it says how much
        evidence a turn may carry and how it relates to the retrieval package.
        """
        root = self._root()
        out = {
            "windows": harness_caps.windows(root),
            "budget": (int(budget) if budget is not None
                       else harness_caps.document_window(root)),
            "reason_context_chars": harness_caps.reason_budget(root),
            "retrieval_k": harness_caps.get("retrieval_k", root),
            "cache": harness_caps.cache_budgets(root),
        }
        if query:
            out["retrieval"] = self.retrieve(query)
        return out

    # -- windows / profile ----------------------------------------------
    def window(self):
        """Both windows, attention and document, with their sources."""
        return harness_caps.windows(self._root())

    def set_window(self, value):
        """Persist the attention window (applies when the model is next built)."""
        from core_py import rebar_window
        ok, out = harness_caps.set_caps(
            {"attention_window": value}, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        row = out["caps"]["attention_window"]
        return {"window": row["value"], "profile": row["profile"],
                "trained": row["trained"],
                "extrapolated": row["extrapolated"],
                "saved": True, "applies": "next start",
                "note": rebar_window.describe(self.data)}

    def set_document_window(self, value):
        """Persist the document context window (applies to the next turn)."""
        ok, out = harness_caps.set_caps(
            {"doc_context_window": value}, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    def profile(self, name=None):
        """The active MCP tool profile, or the whole list when name is None."""
        from mcp_client import profiles, set_profile
        if name is None:
            return profiles(self._ctl)
        return set_profile(self._ctl, name)

    def set_profile(self, name):
        return self.profile(name)

    # -- caps / settings -------------------------------------------------
    def caps(self):
        """Every cap with its value, source, range and meaning."""
        return harness_caps.report(self._root())

    def set_caps(self, values):
        """Validate and save a batch of caps; raises ValueError on refusal."""
        ok, out = harness_caps.set_caps(values, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    def reset_caps(self, names=None):
        ok, out = harness_caps.reset_caps(names, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    # -- health / metrics ------------------------------------------------
    def health(self):
        """A cheap, local readiness view: no network, no model build."""
        rss = None
        try:
            with open("/proc/self/statm") as fh:
                rss = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        return {
            "ok": True,
            "api_version": API_VERSION,
            "in_process": self.in_process,
            "user": getattr(self._ctl, "user", self.user),
            "uptime_s": round(time.time() - self._started, 3),
            "rss_bytes": rss,
            "windows": harness_caps.windows(self._root()),
            "caps": {name: row["value"]
                     for name, row in harness_caps.report(
                         self._root())["caps"].items()},
        }

    def metrics(self):
        """The engine's own counters plus the harness budget figures."""
        engine = {}
        try:
            engine = self._ctl.metrics()
        except Exception as exc:
            engine = {"error": "%s: %s" % (type(exc).__name__, exc)}
        cache = harness_caps.cache_budgets(self._root())
        return {"api_version": API_VERSION, "engine": engine,
                "document_context_bytes": harness_caps.document_window(
                    self._root()),
                "cache": cache}


def api_info():
    """The versioned description an embedding host can print or check."""
    return {
        "name": "rebar-model-api",
        "version": API_VERSION,
        "stability": API_STABILITY,
        "in_process": True,
        "methods": sorted(name for name, value in vars(ModelAPI).items()
                          if callable(value) and not name.startswith("_")),
    }
