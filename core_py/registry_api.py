"""Registry Api (ToolCtl mixin)."""
import copy
import json
import os
import re
import sys
import time


import contextlib
import hashlib
import threading

from core_py import jsonl
from core_py import rebar_access
from core_py import rebar_window# noqa: F401
from core_py.shared import BASE_DATE, BUILTIN_SPECS
from core_py.shared import validate_tool
from core_py import shared as _shared
from core_py.hooks import TurnContext


_TURN_STATE = threading.local()


def _derived_id(rec):
    """A stable id for a record that was written without one.

    The archive is documented as readable and editable, so the loader may not
    assume an id is there. It hashes the content rather than counting rows,
    because a confirmation can outlive the turn that built it: an edit or a
    delete names the record by id, and a positional id would point at a
    different row once anything above it was removed. Same content, same id, in
    any process and any order.
    """
    body = json.dumps({k: v for k, v in rec.items() if k != "id"},
                      sort_keys=True, default=str)
    return "x" + hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]


AUTOWEB_RE = re.compile(
    r"^(?:auto[\s-]?web|web[\s-]?search[\s-]?on[\s-]?miss)"
    r"[\s:=-]*(on|off|status|toggle)?[.!]?\s*$", re.I)


WINDOW_RE = re.compile(
    r"^(?:window|reach|context[\s-]?(?:window|size))"
    r"[\s:=-]*(\d+|status)?[.!]?\s*$", re.I)


class RegistryApiMixin:
    def _settings_path(self):
        # workspace-scoped: a test instance (isolated data root) never
        # inherits the choices of the live model, and the switch travels
        # with the user's records
        return os.environ.get("REBAR_SETTINGS_FILE") or os.path.join(
            self.data, "settings.json")

    def _settings_load(self):
        try:
            with open(self._settings_path()) as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _settings_save(self, d):
        try:
            p = self._settings_path()
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            tmp = p + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(d, fh, indent=1, sort_keys=True)
            os.replace(tmp, p)
            return True
        except Exception:
            return False

    def _autoweb_initial(self):
        st = self._settings_load()
        if "auto_web" in st:
            return bool(st.get("auto_web"))
        return os.environ.get("REBAR_AUTO_WEB", "0") == "1"

    def _autoweb_result(self):
        return {"status": "done", "tool": "settings", "action": "edit",
                "auto_web": bool(self._auto_web),
                "value": "on" if self._auto_web else "off"}

    def _autoweb_cmd(self, text):
        """'autoweb on|off|status' -> a settings result, else None.

        The composer chip submits exactly this line, so the chip and the
        typed form share one code path and one persisted state."""
        m = AUTOWEB_RE.match((text or "").strip())
        if not m:
            return None
        want = (m.group(1) or "").lower()
        if want == "status":
            return self._autoweb_result()
        if want == "on":
            self._auto_web = True
        elif want == "off":
            self._auto_web = False
        else:  # bare 'autoweb' / 'autoweb toggle'
            self._auto_web = not self._auto_web
        st = self._settings_load()
        st["auto_web"] = self._auto_web
        self._settings_save(st)
        return self._autoweb_result()

    def _window_result(self):
        want = rebar_window.configured(self.data)
        return {"status": "done", "tool": "settings", "action": "edit",
                "window": want, "value": str(want),
                "note": rebar_window.describe(self.data)}

    def _window_cmd(self, text):
        """'window 2048' / 'window status' -> a settings result, else None.

        The window sizes the carried keys and the mask, so it is fixed when the
        model is built: this records the choice and says when it takes effect
        rather than implying a running decoder changed its reach.
        """
        m = WINDOW_RE.match((text or "").strip())
        if not m:
            return None
        want = (m.group(1) or "").lower()
        if want in ("", "status"):
            return self._window_result()
        st = self._settings_load()
        st[rebar_window.SETTING] = rebar_window.clamp(want)
        saved = self._settings_save(st)
        res = self._window_result()
        res["applies"] = "next start" if saved else "unsaved"
        return res

    def _authorize(self, tool, action, kind="tool", **ctx):
        """Raise AccessDenied when the policy refuses this capability.
        kind='tool' mutations are the data writes; 'admin' covers the
        shared registry; 'docs' covers the archive model."""
        req = {"kind": kind, "tool": tool, "action": action,
               "mutation": action in ("create", "edit", "delete",
                                      "register_tool", "unregister_tool",
                                      "ingest", "forget")}
        req.update(ctx)
        # the tool's own declaration travels with the request, so a policy
        # can hold it to what it promised without reaching into the ifc
        if tool in self.tools:
            req["spec"] = self.tools[tool]
        ok, note = self.policy.allowed(self.user, req)
        if not ok:
            raise rebar_access.AccessDenied(tool, action, note)

    def _read(self, tool):
        """Load the tool's archive through the policy's visibility
        filter. Hidden records are invisible in EVERY read path - they
        never resolve, never join, never count. Writes deliberately use
        the unfiltered _load: a hidden record must never be dropped by
        a filtered read-modify-write."""
        return self.policy.visible(self.user, tool, self._load(tool))

    def capabilities(self):
        """What every installed tool declares it may do, for inspection.

        This is the manifest the access policy enforces, read from the same
        specs the engine dispatches on, so the list a person sees cannot
        drift from the list that is checked. The built-in surfaces are in it
        for the same reason: the archive's ability to forget is a capability
        like any other, and while it was missing from here the policy was
        refusing it in the dark.
        """
        specs = dict(BUILTIN_SPECS)
        specs.update(self.tools)
        return rebar_access.manifest(specs)

    def _path(self, tool, kind="archive"):
        t = self.tools[tool]
        if kind == "archive":
            p = os.path.join(self.data, t["archive"])
            if os.path.dirname(os.path.abspath(p)) != \
                    os.path.abspath(self.data):
                raise ValueError("archive %r escapes the user data dir"
                                 % t["archive"])
            return p
        return os.path.join(self.data, "journal_%s.jsonl" % tool)

    def _load(self, tool):
        """The tool's rows off disk, or none when no archive exists yet.

        A person who has never written to a tool has no file for it, and that
        is the ordinary state rather than an error: the read used to raise, so
        a query against a tool whose archive had been removed crashed the turn
        instead of answering "nothing on record", and the mirror fallback that
        exists exactly for a missing local record could never run.
        """
        _path = self._path(tool)
        try:
            _st = os.stat(_path)
        except OSError:
            return []
        _key = (_st.st_mtime_ns, _st.st_size)
        _cache = getattr(self, "_load_cache", None)
        if _cache is None:
            _cache = self._load_cache = {}
        _hit = _cache.get(tool)
        if _hit is not None and _hit[0] == _key:
            # deep copy: callers mutate loaded records in place (do_edit),
            # and a shared cached list would leak those mutations to
            # every other holder (the H5 suite caught exactly this)
            return copy.deepcopy(_hit[1])
        try:
            with open(_path) as fh:
                records = json.load(fh)
        except FileNotFoundError:
            return []
        except (ValueError, TypeError) as e:
            # hand-edited/corrupt archive (the format is documented as
            # editable): quarantine the bytes instead of crashing the
            # turn, and never let a later save silently overwrite them
            try:
                os.replace(self._path(tool),
                           self._path(tool) + ".corrupt")
            except OSError:
                pass
            sys.stderr.write("rebar: archive for %s corrupt (%s); "
                             "quarantined to %s.corrupt, treating as empty\n"
                             % (tool, e, self._path(tool)))
            return []
        if not isinstance(records, list):
            sys.stderr.write("rebar: archive for %s is not a list; "
                             "treating as empty (file left in place)\n" % tool)
            return []
        # an id is derived rather than assumed: every edit, delete and
        # ambiguity question names a record by it, and one hand edited row
        # without one used to turn that question into a KeyError
        seen = set()
        for rec in records:
            rid = rec.get("id")
            if not rid:
                rid, n = _derived_id(rec), 1
                while rid in seen:
                    n += 1
                    rid = "%s-%d" % (_derived_id(rec), n)
                rec["id"] = rid
            seen.add(rec["id"])
        _cache[tool] = (_key, copy.deepcopy(records))
        return records

    def _save(self, tool, records):
        """Write the archive so a reader never sees a half-written file.

        The old plain `open(path, "w")` truncated in place, so a kill -9 or a
        power cut between the truncate and the last brace left an unparseable
        archive - the one failure that loses everything at once. Write to a
        sibling temp file, flush it to disk, then rename over the target: on
        POSIX the rename is atomic, so the file is either the old one or the
        new one and never in between.
        """
        path = self._path(tool)
        tmp = "%s.tmp.%d" % (path, os.getpid())
        with open(tmp, "w") as fh:
            json.dump(records, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            _st = os.stat(path)
            _cache = getattr(self, "_load_cache", None)
            if _cache is None:
                _cache = self._load_cache = {}
            _cache[tool] = ((_st.st_mtime_ns, _st.st_size),
                              copy.deepcopy(records))
        except OSError:
            pass

    @contextlib.contextmanager
    def _turn_lock(self):
        """One turn at a time, across threads AND across processes.

        `self._lock` already serializes turns inside this process, but the
        tick timer (jobs_tick.py) and any script are separate processes
        doing the same load-mutate-save, and an interleaved read-modify-write
        silently drops a record. An advisory lock on the user's directory
        closes that. Re-entrant per thread: a turn that calls back into the
        engine must not try to take the same file lock twice, which would
        deadlock against itself.
        """
        held = getattr(_TURN_STATE, "held", None)
        if held is not None and held == os.path.abspath(self.data):
            _TURN_STATE.depth = getattr(_TURN_STATE, "depth", 1) + 1
            try:
                yield
            finally:
                _TURN_STATE.depth -= 1
            return
        fh = open(os.path.join(self.data, ".turn.lock"), "a+")
        locked = False
        try:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except Exception as _e:
                # no fcntl (not POSIX): the in-process lock still holds, so
                # degrade rather than refuse to serve - but say so, because
                # cross-process exclusion is silently gone without it
                sys.stderr.write("rebar: turn file lock unavailable (%s); "
                                 "falling back to the in-process lock\n" % _e)
            _TURN_STATE.depth = 1
            _TURN_STATE.held = os.path.abspath(self.data)
            yield
        finally:
            _TURN_STATE.depth = 0
            _TURN_STATE.held = None
            if locked:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            fh.close()

    def _journal(self, tool, action, before, after):
        jsonl.append(self._path(tool, "journal"),
                     {"tool": tool, "action": action,
                      "before": before, "after": after})
        # Episodic memory is written here because every mutation ends here,
        # which keeps the writer in one place instead of one per action.
        try:
            self._totem_mirror_event(tool, action, before, after)
        except Exception as e:
            sys.stderr.write("rebar totem event mirror failed: %s\n" % e)
        # A tool that keeps facts in memory is mirrored here for the same
        # reason. It used to hang off two branches of the text path, so a fact
        # created any other way was never remembered: the store stayed empty
        # while the facts were being taught.
        if (self.tools.get(tool) or {}).get("totem_mirror"):
            try:
                if action == "create" and after:
                    self._totem_mirror_create(tool, after)
                elif action == "edit" and after:
                    self._totem_mirror_update(tool, after)
                elif action == "delete" and before:
                    self._totem_mirror_delete(tool, before)
            except Exception as e:
                sys.stderr.write("rebar totem fact mirror failed: %s\n" % e)

    def _save_registry(self):
        tmp = _shared.REG + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.registry, fh, indent=1)
        os.replace(tmp, _shared.REG)
        self._dkw = None  # registry changed: distinctive cache invalid
        self._gram_cache = None  # grammar tokens changed with it

    def _journal_registry(self, action, spec):
        jsonl.append(os.path.join(self.data, "journal_registry.jsonl"),
                     {"action": action, "spec": spec,
                      "user": self.user, "when": BASE_DATE})

    def register_tool(self, spec):
        """Install a validated tool spec at runtime. Returns a response
        dict; errors come back as a list, never an exception, so chat and
        MCP callers can show them. On any refusal the registry and the
        data dirs are left exactly as they were."""
        if self._injected:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "this instance runs an injected bench "
                              "registry; the shared registry is read-only"}
        # admin gate: the shared registry is cross-user state - the
        # policy must grant it. Returns a response (never raises) so
        # MCP direct calls and chat confirms both get a clean refusal.
        ok, note = self.policy.allowed(self.user, {
            "kind": "admin", "tool": "admin", "action": "register_tool",
            "mutation": True,
            "spec": spec if isinstance(spec, dict) else None})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "admin", "action": "register_tool",
                    "note": note}
        if not isinstance(spec, dict):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "a tool spec must be a JSON object"}
        with self._lock:
            return self._register_tool_locked(spec)

    def _register_tool_locked(self, spec):
        errs = []
        names = {t["name"] for t in self.registry["tools"]}
        prefixes = {t["id_prefix"] for t in self.registry["tools"]}
        archives = {t["archive"] for t in self.registry["tools"]}
        if spec.get("name") in names:
            errs.append("a tool named '%s' already exists" % spec.get("name"))
        if spec.get("id_prefix") in prefixes:
            errs.append("id_prefix '%s' is already in use" % spec.get("id_prefix"))
        if spec.get("archive") in archives:
            errs.append("archive file '%s' already belongs to another tool"
                         % spec.get("archive"))
        kw_owners = {}
        for t in self.registry["tools"]:
            for k in t["keywords"]:
                kw_owners.setdefault(k, set()).add(t["name"])
        clashes = sorted(k for k in spec.get("keywords", []) if k in kw_owners)
        if clashes:
            errs.append("keyword(s) %s already route to %s - routing keywords "
                        "must be unique per tool"
                        % (", ".join(clashes),
                           ", ".join(sorted({o for k in clashes
                                             for o in kw_owners[k]}))))
        # the archive existence check inside validate_tool needs the empty
        # file to exist first; create it provisionally and roll back on any
        # refusal so a rejected spec leaves nothing behind
        ap = os.path.join(self.data, spec.get("archive", ""))
        made = False
        if not errs and not os.path.exists(ap):
            json.dump([], open(ap, "w"))
            made = True
        errs += validate_tool(spec, self.data)
        if errs:
            if made:
                os.remove(ap)
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "; ".join(errs), "errors": errs}
        self.registry["tools"].append(spec)
        self._save_registry()
        self.tools[spec["name"]] = spec
        self._journal_registry("register", spec)
        _rctx = TurnContext(text="", user=self.user, engine=self,
                            spec=spec, name=spec.get("name"))
        self._fire("on_register", _rctx, raise_errors=False)
        return {"status": "done", "tool": spec["name"], "action": "register",
                "keywords": spec["keywords"], "nouns": spec.get("nouns", {}),
                "archive": spec["archive"]}

    def unregister_tool(self, name):
        """Remove a tool definition from the shared registry. The user's
        archive file and journal are DATA - they stay on disk untouched;
        re-registering the same name later picks them up again."""
        if self._injected:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "this instance runs an injected bench "
                              "registry; the shared registry is read-only"}
        # admin gate (see register_tool - response, never raises)
        ok, note = self.policy.allowed(self.user, {
            "kind": "admin", "tool": "admin", "action": "unregister_tool",
            "mutation": True, "name": name})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "admin", "action": "unregister_tool",
                    "note": note}
        if name not in self.tools:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no tool named '%s' is registered" % name}
        with self._lock:
            return self._unregister_tool_locked(name)

    def _unregister_tool_locked(self, name):
        spec = self.tools[name]
        if spec.get("locked"):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the %s tool is locked in the registry" % name}
        self.registry["tools"] = [t for t in self.registry["tools"]
                                  if t["name"] != name]
        self._save_registry()
        del self.tools[name]
        self._journal_registry("unregister", spec)
        _rctx = TurnContext(text="", user=self.user, engine=self,
                            spec=spec, name=name)
        self._fire("on_unregister", _rctx, raise_errors=False)
        return {"status": "done", "tool": name, "action": "unregister",
                "archive": spec["archive"],
                "note": "records and journal stay on disk in %s" % self.data}

    def _spec_from_chat(self, m):
        """Chat grammar -> minimal spec: item/keyword field, full CRUD,
        the given routing keywords, the given specific nouns (records are
        only created when a request names one - the abstention doctrine),
        and the tool's own name as the generic noun. Anything richer
        (money/date fields, hard fields, Totem mirroring) is a
        programmatic register_tool call."""
        def words(blob):
            return [w.strip().lower() for w in re.split(r",|\band\b", blob)
                    if w.strip()]

        def expand(kws):
            # routing matches keywords on word boundaries, so 'my workouts'
            # must not fail to route on the singular 'workout': add the
            # regular s-variant of every chat-given keyword (irregular and
            # y-endings are left alone - the collision check still covers
            # the expanded list)
            out = list(kws)
            for k in kws:
                if k.endswith(("s", "y")):
                    continue
                if k + "s" not in out:
                    out.append(k + "s")
            return out

        name = re.sub(r"[^a-z0-9_-]+", "_", m["name"].strip().lower()).strip("_")
        nouns = words(m["nouns"]) if m["nouns"] else []
        return {"name": name,
                "keywords": expand(words(m["kws"])),
                "archive": "%s.json" % name,
                "actions": ["create", "edit", "delete", "query"],
                "id_prefix": (name[:2] or "u"),
                "fields": {"item": "keyword"},
                "nouns": {"specific": nouns, "generic": [name]}}

