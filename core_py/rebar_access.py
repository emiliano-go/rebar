"""The access-control abstraction for the REBAR tool layer (07/12/26).

The model ENFORCES; the harness DECIDES. A policy is any object with:

    allowed(user, req) -> (ok, note)
        req = {"kind", "tool", "action", "mutation",
               "path"?, "spec"?}
        kind: "tool" | "admin" | "docs"
        The note names the capability, never other users' content.

    visible(user, tool, records) -> records
        The data-level hook: return only the records this principal may
        see. Invisible records never resolve, never join into answers,
        never appear in queries or counts - to that user they do not
        exist. The filter NEVER touches what gets saved: writes see the
        full archive, so a hidden record can never be dropped by a
        filtered read-modify-write.

Safety doctrine:
- fail closed: a policy that raises, returns None, or returns anything
  but a clear (True, ...) DENIES.
- default open: no policy injected = today's single-user behavior
  (workspaces are already per-user isolated; every suite tests it).
- deny wins: in the declarative policy, deny beats allow, and a user
  who has any allow rule needs an explicit allow for everything else.
- enforcement lives at the model's choke points - do_create/do_edit/
  do_delete, resolve() and every read path, the registry admin, the
  docs layer - so chat, MCP, the intent-decoder replay and plan steps
  all pass the same gate. No surface bypasses the policy.
- a denial never leaks: responses name the capability, not the data.
"""

import json
import os
import sys


def multi_tenant_mode(api_keys=None, users_root=None, env=None):
    """Whether this deployment serves more than one person or tenant.

    One rule, shared by everything that has to tell a single-user local
    install from a multi-user one (legacy-memory ownership, and whether an
    operator identity may be inferred at all). First hit wins:

        REBAR_MULTI_TENANT=1/0     the deployment says so, explicitly
        a non-empty API key map   several principals are configured
        more than one workspace   under users_root (an org workspace counts)
        otherwise                 single-user

    ``api_keys`` and ``users_root`` may be passed by a caller that already
    holds them; the environment is only read for the values not given. An
    invalid explicit value raises rather than guessing, because the guess
    would decide whether an implicit admin exists.
    """
    env = os.environ if env is None else env
    raw = env.get("REBAR_MULTI_TENANT")
    if raw is not None and str(raw).strip() != "":
        value = str(raw).strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ValueError("REBAR_MULTI_TENANT must be 1/0, got %r" % raw)
    keys = api_keys if api_keys is not None else env.get("REBAR_API_KEYS")
    keys = str(keys or "").strip()
    if keys:
        try:
            if keys.startswith("{"):
                if json.loads(keys):
                    return True
            elif any("=" in part for part in keys.split(",") if part.strip()):
                return True
        except ValueError:
            # a malformed key map is still a key map: the safe direction is
            # to treat the deployment as multi-user
            return True
    if users_root:
        try:
            names = [n for n in os.listdir(users_root)
                     if not n.startswith(".")
                     and os.path.isdir(os.path.join(users_root, n))]
        except OSError:
            names = []
        if len(names) > 1:
            return True
    return False


class AccessDenied(Exception):
    """A mutation was refused by the access policy. Raised from the
    do_* choke points and converted to an abstain response at the one
    public entry (handle) - internal callers never see it."""

    def __init__(self, tool, action, note=None):
        super().__init__("%s:%s denied" % (tool, action))
        self.tool = tool
        self.action = action
        self.note = note


class AccessPolicy:
    """Base policy: allow everything, hide nothing. Subclass or wrap."""

    def to_spec(self):
        """A JSON-able description of this policy, or None if it has none.

        An object cannot cross the MCP boundary, so a policy that can
        describe itself crosses as data and is rebuilt on the other side
        by policy_from_spec(). None means "not representable": the caller
        must configure the policy by environment (REBAR_POLICY or
        REBAR_POLICY_FILE) instead of the server silently running open.
        """
        return None

    def allowed(self, user, req):
        return True, None

    def visible(self, user, tool, records):
        return records


class OpenPolicy(AccessPolicy):
    """The default: single-user back-compat. Workspace isolation (one
    directory per uid, uid fixed at construction) is the only boundary."""

    def to_spec(self):
        return {}


def _match(cap, pat):
    """'meetings:create' vs patterns like 'meetings:*', '*:create',
    'admin:register_tool'. Exact caps only - no substring surprises."""
    return (pat == "*" or pat == cap
            or (":*" in pat and cap.startswith(pat.split(":*")[0] + ":"))
            or ("*:" in pat and cap.endswith(":" + pat.split("*:")[1])))


class RulePolicy(AccessPolicy):
    """Declarative policy from a JSON-able dict, so the harness can wire
    access control without writing code:

        {
          "*":     {"deny": ["admin:*"]},          # everyone: no admin
          "alice": {"allow": ["shopping:*",
                              "expenses:query",
                              "docs:*"],
                    "hide": {"facts": ["wifi"]}},  # record filter
          "bob":   {"deny": ["meetings:create"]}
        }

    Semantics (fail-closed):
    - "*" is the baseline; a user's own entry overrides it. Precedence:
      user deny > user allow > base deny > base allow > default.
      (An explicit user allow grants what "*" denies - otherwise a
      baseline deny could never be delegated per user.)
    - a user with at least one allow rule needs an explicit allow for
      every capability (default deny); a user with none inherits the
      baseline (default open when "*" has no allow either).
    - hide maps tool -> list of keys matched against a record's id or
      its item/title (case-insensitive substring) - hidden records are
      invisible to that user in every read path.
    - paths is the filesystem half of a capability: when a request carries
      a path (docs ingest, database connect, a file tool), the path must
      resolve inside one of the roots granted to that user (or the "*"
      baseline when the user has none). A path request with no root at all
      is DENIED: a capability that can name a file is not granted by a rule
      that never says where it may read. Roots are absolute directories and
      are compared after realpath, so a symlink cannot walk out.
    Construction validates the shape and raises ValueError - the
    harness learns a bad config at boot, not at the first denial.
    """

    def __init__(self, rules=None):
        self.rules = {}
        if not isinstance(rules, dict):
            raise ValueError("RulePolicy: rules must be a dict")
        for user, r in rules.items():
            if not isinstance(r, dict):
                raise ValueError("RulePolicy: rules[%r] must be a dict"
                                 % user)
            bad = set(r) - {"allow", "deny", "hide", "paths"}
            if bad:
                raise ValueError("RulePolicy: unknown keys %s in %r"
                                 % (sorted(bad), user))
            for key in ("allow", "deny"):
                if key in r and (not isinstance(r[key], list)
                                or not all(isinstance(x, str)
                                           for x in r[key])):
                    raise ValueError("RulePolicy: rules[%r].%s must be a "
                                    "list of strings" % (user, key))
            if "hide" in r:
                h = r["hide"]
                if not isinstance(h, dict) or not all(
                        isinstance(v, list)
                        and all(isinstance(x, str) for x in v)
                        for v in h.values()):
                    raise ValueError("RulePolicy: rules[%r].hide must map"
                                     " tool -> list of keys" % user)
            if "paths" in r:
                paths = r["paths"]
                if not isinstance(paths, list) or not all(
                        isinstance(x, str) and x.strip()
                        and os.path.isabs(os.path.expanduser(x))
                        for x in paths):
                    raise ValueError(
                        "RulePolicy: rules[%r].paths must be a list of "
                        "absolute directory paths" % user)
        self.rules = json.loads(json.dumps(rules))  # private copy

    def path_roots(self, user):
        """The roots this user's path-bearing requests may touch.

        A user entry with its own paths replaces the baseline; an entry
        without one inherits it. An explicit empty list is a deliberate
        deny-all and is kept as such.
        """
        base = self.rules.get("*", {})
        mine = self.rules.get(user, {})
        if "paths" in mine:
            return [os.path.expanduser(p) for p in mine["paths"]]
        if "paths" in base:
            return [os.path.expanduser(p) for p in base["paths"]]
        return []

    def path_allowed(self, user, path):
        """(ok, note) for one path, resolved the way the process will open it."""
        roots = self.path_roots(user)
        real = os.path.realpath(os.path.abspath(str(path or "")))
        for root in roots:
            root = os.path.realpath(os.path.abspath(root))
            try:
                if os.path.commonpath([real, root]) == root:
                    return True, None
            except ValueError:      # different drives on Windows
                continue
        return False, ("the access policy does not allow that path"
                       if roots else
                       "the access policy grants no path root for this "
                       "request")

    def allowed(self, user, req):
        base = self.rules.get("*", {})
        mine = self.rules.get(user, {})
        cap = "%s:%s" % (req.get("tool"), req.get("action"))
        if "path" in req:
            ok, note = self.path_allowed(user, req.get("path"))
            if not ok:
                return False, "%s (%s)" % (note, cap)
        if any(_match(cap, p) for p in mine.get("deny", [])):
            return False, "the access policy denies %s" % cap
        if any(_match(cap, p) for p in mine.get("allow", [])):
            return True, None
        if any(_match(cap, p) for p in base.get("deny", [])):
            return False, "the access policy denies %s" % cap
        if any(_match(cap, p) for p in base.get("allow", [])):
            return True, None
        if mine.get("allow"):
            return False, "the access policy does not grant %s" % cap
        return True, None

    def visible(self, user, tool, records):
        hide = {}
        for src in (self.rules.get("*", {}).get("hide", {}),
                    self.rules.get(user, {}).get("hide", {})):
            for t, keys in src.items():
                hide.setdefault(t, [])
                for k in keys:
                    if k not in hide[t]:
                        hide[t].append(k)
        keys = [k.lower() for k in hide.get(tool, [])]
        if not keys:
            return records
        out = []
        for r in records:
            rid = str(r.get("id", "")).lower()
            name = str(r.get("item", r.get("title", ""))).lower()
            if any(k in rid or k in name for k in keys):
                continue
            out.append(r)
        return out

    def to_spec(self):
        return {"rules": self.rules}


PRIVILEGES = ("read", "local_write", "external_read", "external_write",
              "destructive", "administrative")

_DESTRUCTIVE_ACTIONS = ("delete", "forget", "drop", "purge", "truncate",
                       "reset", "revoke")
_WRITE_ACTIONS = ("create", "edit", "ingest", "save", "receive", "connect",
                  "import", "export", "write", "move", "copy", "approve",
                  "schedule", "run", "tick")
_ADMIN_ACTIONS = ("register_tool", "unregister_tool", "register",
                  "unregister")


def _action_has(action, words):
    """True when an action name is or contains one of these verbs.

    Actions are named by the tool ("tasks_delete", "save", "forget"), so an
    exact-match table missed every compound name and classified a deletion as
    a read.
    """
    toks = [t for t in str(action or "").lower().replace("-", "_").split("_")
            if t]
    return any(w in toks or str(action or "").lower() == w for w in words)


def required_privilege(req):
    """The one capability a request needs, from its kind and its action."""
    if (req.get("kind") or "tool") == "admin":
        return "administrative"
    action = str(req.get("action") or "")
    if _action_has(action, _DESTRUCTIVE_ACTIONS):
        return "destructive"
    if _action_has(action, _ADMIN_ACTIONS):
        return "administrative"
    if _action_has(action, _WRITE_ACTIONS) or (
            req.get("mutation") and action):
        return "local_write"
    return "read"


def declared_privileges(spec):
    """What a tool spec promises, and nothing beyond it.

    A spec with no capability block at all is an old or generated one; it
    gets read and writes to its own archive, which is what a record store
    does, and never delete or anything off the machine. A spec that has a
    capability block but no privileges list is held to read alone, so a
    tool written against the newer contract cannot silently keep writes.
    """
    cap = (spec or {}).get("capability")
    if not isinstance(cap, dict):
        return ("read", "local_write")
    got = cap.get("privileges")
    if not isinstance(got, list):
        return ("read",)
    return tuple(p for p in got if isinstance(p, str))


class CapabilityPolicy(AccessPolicy):
    """Declared capabilities, conservative by default.

    Each tool declares the privileges it needs in its registry entry, and a
    request needing one the tool did not declare is refused. Deleting needs
    'destructive' and touching the registry needs 'administrative', so
    neither arrives by implication: installing a tool grants exactly what
    its manifest names and no more.

    It wraps another policy rather than replacing it, so a harness's rules
    still run first: their denial wins and this layer can only narrow. The
    spec travels on the request (req["spec"]), so the policy needs no view
    of the registry and a bench's injected registry is held to the same
    rule as the shipped one.
    """

    def __init__(self, inner=None, specs=None):
        self.inner = inner if inner is not None else OpenPolicy()
        self.specs = specs or {}

    def allowed(self, user, req):
        ok, note = self.inner.allowed(user, req)
        if not ok:
            return False, note
        # An admin request asks to change the registry itself; the spec it
        # carries describes the tool being installed, not the caller's
        # authority, so it cannot be the thing that grants administrative
        # access. The wrapped policy already decided that.
        if (req.get("kind") or "tool") == "admin":
            return True, note
        tool = req.get("tool")
        spec = req.get("spec")
        if spec is None:
            spec = self.specs.get(tool)
        need = required_privilege(req)
        if need in declared_privileges(spec):
            return True, None
        return False, ("the tool %s does not declare the %s capability"
                       % (tool, need))

    def visible(self, user, tool, records):
        return self.inner.visible(user, tool, records)

    def to_spec(self):
        # the capability wrapper is implied when a rules spec is rebuilt;
        # per-tool specs have no wire form yet, so say so rather than
        # crossing without them
        if self.specs:
            return None
        inner = getattr(self.inner, "to_spec", None)
        return inner() if callable(inner) else None


def answer_contract(spec):
    """The question shapes one tool's declarations let it answer.

    The engine totals the first declared money field, sorts by a declared date
    and breaks down by a declared field. Those are the rules read here, so a
    manifest cannot offer a shape the tool will then refuse, and a shape that
    needs a field the tool does not declare is absent rather than promised.

    Absent is the honest answer for another reason: while a controller had to
    discover shapes by trying them, every tool needed an adapter of its own on
    the other side. A shape that is simply not in this list needs no adapter,
    because there is nothing to guess about it.
    """
    fields = dict(spec.get("fields") or {})
    kinds = {}
    for name, ty in fields.items():
        kinds.setdefault(str(ty), []).append(name)
    money = kinds.get("money") or []
    dates = kinds.get("date") or []
    actions = [str(a) for a in (spec.get("actions") or [])]
    declared = list(declared_privileges(spec))
    return {"lookup": True,
            "count": True,
            "sum": money[0] if money else None,
            "extreme": money[0] if money else None,
            "breakdown": sorted(fields),
            "when": dates[0] if dates else None,
            "write": ("local_write" in declared) or ("create" in actions),
            "forget": "destructive" in declared}


def manifest(specs):
    """Every tool's declared capabilities, in a shape a person can read.

    'declared' tells an entry apart from one that only inherited the
    built-in default, which is the difference between a promise the tool
    author made and one this module assumed.

    Version, description, keywords and the field contract travel with the
    privileges so a controller can validate, advertise and generate from one
    answer instead of keeping a hand-written adapter per tool. A spec that
    omits version or description reports an empty string: a visible gap is
    worth more than a plausible invention.
    """
    out = []
    for name in sorted(specs or {}):
        spec = specs[name]
        cap = spec.get("capability") or {}
        out.append({"tool": name,
                    "version": spec.get("version") or "",
                    "description": spec.get("description") or "",
                    "keywords": list(spec.get("keywords") or []),
                    "fields": dict(spec.get("fields") or {}),
                    "answers": answer_contract(spec),
                    "privileges": list(declared_privileges(spec)),
                    "declared": isinstance(cap.get("privileges"), list),
                    "actions": list(spec.get("actions") or []),
                    "level": cap.get("level"),
                    "locked": bool(spec.get("locked"))})
    return out


def capability_policy():
    """Factory for REBAR_POLICY=rebartools.rebar_access:capability_policy."""
    return CapabilityPolicy()


class SafePolicy(AccessPolicy):
    """Fail-closed wrapper around whatever the harness plugs in. Any
    exception, None, or malformed return value denies; every denial is
    logged to stderr so a misbehaving policy is loud, never silent."""

    def __init__(self, inner=None):
        self.inner = inner if inner is not None else OpenPolicy()

    def to_spec(self):
        inner = getattr(self.inner, "to_spec", None)
        return inner() if callable(inner) else None

    def allowed(self, user, req):
        try:
            out = self.inner.allowed(user, req)
            if isinstance(out, tuple) and len(out) == 2 and \
                    out[0] is True:
                return True, (out[1] if isinstance(out[1], str) else None)
            if isinstance(out, tuple) and len(out) == 2 and \
                    out[0] is False:
                return False, (out[1] if isinstance(out[1], str)
                              else "denied by the access policy")
            if out is True:
                return True, None
            sys.stderr.write("rebar-access: malformed policy result for "
                             "%s:%s - denying\n"
                             % (user, req.get("tool")))
            return False, "the access policy denied this"
        except Exception as e:
            sys.stderr.write("rebar-access: policy raised %r for %s:%s -"
                             " denying\n" % (e, user, req.get("tool")))
            return False, "the access policy denied this"

    def visible(self, user, tool, records):
        try:
            out = self.inner.visible(user, tool, records)
            if isinstance(out, list):
                return out
        except Exception as e:
            sys.stderr.write("rebar-access: visible() raised %r for %s:%s"
                             " - hiding everything\n"
                             % (e, user, tool))
        # a broken read filter fails closed: the user sees nothing from
        # this tool rather than something they should not
        return []


def from_config(cfg):
    """Rebuild a policy from its to_config() form.

    Unknown or malformed configuration raises: a policy that cannot be
    understood must stop the caller, never quietly become the open default.
    A bare rules dict (the documented RulePolicy shape) is accepted too.
    """
    if not isinstance(cfg, dict):
        raise ValueError("policy config must be an object, got %r"
                         % type(cfg).__name__)
    kind = cfg.get("kind")
    if kind is None:
        return RulePolicy(cfg)
    if kind == "open":
        return OpenPolicy()
    if kind == "rules":
        rules = cfg.get("rules")
        if not isinstance(rules, dict):
            raise ValueError("rules policy needs a rules object")
        return RulePolicy(rules)
    raise ValueError("unknown policy kind %r" % (kind,))


def policy_from_file(path=None):
    """Load declarative RBAC rules from a JSON file and wrap them in
    SafePolicy(CapabilityPolicy(RulePolicy(rules))).

    Fail-closed: raises if the path is unset, unreadable, invalid JSON,
    or fails RulePolicy validation."""
    path = path if path is not None else os.environ.get("REBAR_POLICY_FILE")
    if not path:
        raise ValueError("REBAR_POLICY_FILE is not set")
    with open(path, "r", encoding="utf-8") as fh:
        rules = json.load(fh)
    return SafePolicy(CapabilityPolicy(RulePolicy(rules)))


def policy_from_spec(spec):
    """Rebuild a policy from the JSON-able spec it crossed a wire as.

    Accepted shapes (one form per spec, never mixed):
      None                                -> None (no policy: open)
      {}                                  -> open rules
      {"rules": {...}}                    -> the declarative RBAC rules
      {"file": path}                      -> policy_from_file(path)
      {"module": "m", "factory": "f"}      -> load_policy("m:f")
      {user: {"allow"/"deny"/"hide": ...}} -> the rules document itself

    This is the counterpart of AccessPolicy.to_spec(): together they let a
    policy cross the MCP boundary as data instead of arriving as a repr
    string. A malformed spec raises ValueError - a policy that cannot be
    rebuilt must refuse the session, never fall back to open.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("policy spec must be a JSON object, got %s"
                         % type(spec).__name__)
    reserved = {"rules", "file", "module", "factory"} & set(spec)
    if not reserved:
        # a bare rules document: RulePolicy validates its shape
        return SafePolicy(CapabilityPolicy(RulePolicy(spec)))
    forms = reserved & {"rules", "file", "module"}
    if len(forms) != 1 or ("factory" in reserved and "module" not in reserved):
        raise ValueError("policy spec mixes forms: %s" % sorted(spec))
    if "rules" in spec:
        return SafePolicy(CapabilityPolicy(RulePolicy(spec["rules"])))
    if "file" in spec:
        return policy_from_file(str(spec["file"]))
    mod, fac = spec.get("module"), spec.get("factory")
    if not isinstance(mod, str) or not mod or not isinstance(fac, str) or not fac:
        raise ValueError("policy spec module form needs module and factory")
    return load_policy("%s:%s" % (mod, fac))


def load_policy(env=None):
    """REBAR_POLICY='module:factory' -> import module, call factory().
    If REBAR_POLICY is unset and REBAR_POLICY_FILE is set, loads the
    JSON RBAC policy via policy_from_file(). Returns None when both are
    unset (default open). A factory or policy file that raises
    propagates - a configured policy that cannot load must not silently
    downgrade to open."""
    env = env if env is not None else os.environ.get("REBAR_POLICY")
    if not env:
        if os.environ.get("REBAR_POLICY_FILE"):
            return policy_from_file()
        return None
    mod, _, attr = env.rpartition(":")
    if not mod or not attr:
        raise ValueError("REBAR_POLICY must be 'module:factory', got %r"
                         % env)
    import importlib
    m = importlib.import_module(mod)
    f = getattr(m, attr)
    p = f()
    if not hasattr(p, "allowed") or not hasattr(p, "visible"):
        raise ValueError("policy factory %s produced an object without "
                         "allowed()/visible()" % env)
    return p
