"""Spaces, record ACLs and relation-based access for the REBAR org plane.

Phase 2 of the organisation architecture.  The workspace principal
(``users/<uid>``) stays the isolation primitive: a person's records live in
their own workspace and an organisation's shared records live in
``users/org-<org>``.  Inside one workspace, records are no longer implicitly
shared by everybody who can reach it.  Every record carries its own
metadata::

    owner    the uid that created it
    tenant   org:<org> for an organisation plane, user:<uid> for a person
    space    the space it lives in (personal/team/org/project)
    acl      explicit grants: [{"principal": ..., "role": ...}, ...]

and a record is visible only when the asking principal is allowed by the
record's ACL *or* by the space it belongs to.  The default is the space:
an ``org:<org>`` record is readable by the organisation's members, a
``team:<org>:<name>`` record only by that team, and a ``personal:<uid>``
record only by its owner.  No role - organisation owner or platform admin
included - reads another space's content by virtue of being an admin.

The relation graph is Zanzibar-shaped: ``(object, relation, subject)``
tuples, where a subject is either ``user:<uid>`` or a userset such as
``team:acme:core#member``.  Checking a relation expands usersets and parent
spaces with a depth limit and a visited set, so a malformed graph cannot
loop.  Organisation membership is RBAC (``orgs/<org>/members.json``) and is
projected onto the organisation's own space only; team and project spaces
are ReBAC and never inherit an organisation admin.

Storage is per tenant, beside the membership it describes::

    <root>/orgs/<org>/spaces.json      space documents
    <root>/orgs/<org>/relations.json   ReBAC tuples
    <root>/users/<uid>/spaces.json     a person's own spaces
    <root>/users/<uid>/relations.json

The archive ACL index lives in each workspace's ``rebar.db`` (see
``sqlite_store``), so retrieval asks the store which record ids this
principal may see *before* it loads or ranks anything.  Filtering after
ranking is the mistake this module exists to make impossible.
"""
import contextlib
import json
import os
import re
import threading
import time

SPACE_TYPES = ("personal", "org", "team", "project")
SPACE_ROLES = ("reader", "writer", "admin", "owner")
ROLE_RANK = {name: i + 1 for i, name in enumerate(SPACE_ROLES)}
ACL_ROLES = ("reader", "writer", "admin")

SPACE_ID_RE = re.compile(
    r"^(personal|org|team|project):[A-Za-z0-9][A-Za-z0-9._@-]*"
    r"(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
PRINCIPAL_RE = re.compile(
    r"^(user|team|org|space|project):[A-Za-z0-9][A-Za-z0-9._@:-]*"
    r"(?:#[A-Za-z][A-Za-z0-9_]*)?$")
#: A person's workspace id, the same shape the organisation model accepts:
#: one plain path component and never the org workspace namespace.
USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")
ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
RELATION_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

#: What a granted relation implies.  ``member`` is the ordinary membership
#: relation of a team; ``writer`` can read, ``admin`` can write, ``owner`` can
#: do everything.  A check for ``reader`` succeeds on any of these.
_IMPLIES = {
    "reader": ("reader", "writer", "admin", "owner", "member"),
    "writer": ("writer", "admin", "owner"),
    "admin": ("admin", "owner"),
    "owner": ("owner",),
    "member": ("member", "reader", "writer", "admin", "owner"),
}

#: Organisation RBAC role (orgs.py) -> the relation it gives on org:<org>.
#: A viewer reads; a member participates; admin/owner manage the space.  It
#: reaches the organisation's own space and nothing else.
_ORG_ROLE_RELATION = {
    "viewer": "reader",
    "member": "writer",
    "admin": "admin",
    "owner": "owner",
}

MAX_DEPTH = 16
ACL_MODE_ENV = "REBAR_ACL"
ACL_MODES = ("enforce", "compat", "off")

_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _local_lock(key):
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.RLock()
        return lock


@contextlib.contextmanager
def _file_lock(path):
    """One tenant's relation document, serialised across threads/processes."""
    local = _local_lock(path)
    with local:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        with open(path + ".lock", "a+") as fh:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            try:
                yield
            finally:
                try:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except (ImportError, OSError):
                    pass


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def _atomic_json(path, obj):
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, mode=0o700, exist_ok=True)
    tmp = path + ".tmp-%d-%d" % (os.getpid(), threading.get_ident())
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp):
                os.unlink(tmp)


# -- ids and tenants --------------------------------------------------------

def valid_space_id(space):
    return isinstance(space, str) and bool(SPACE_ID_RE.match(space))


def valid_principal(principal):
    return isinstance(principal, str) and bool(PRINCIPAL_RE.match(principal))


def space_type(space):
    return str(space or "").split(":", 1)[0]


def space_org(space):
    """The organisation a space belongs to, or None for a personal space."""
    parts = str(space or "").split(":")
    if parts[0] == "org" and len(parts) >= 2:
        return parts[1]
    if parts[0] in ("team", "project") and len(parts) >= 3:
        return parts[1]
    return None


def space_name(space):
    parts = str(space or "").split(":")
    return parts[-1] if len(parts) >= 2 else ""


def personal_space(uid):
    return "personal:%s" % uid


def org_space(org):
    return "org:%s" % org


def team_space(org, name):
    return "team:%s:%s" % (org, name)


def project_space(org, name):
    return "project:%s:%s" % (org, name)


def tenant_of_space(space):
    kind = space_type(space)
    if kind == "personal":
        return "user:%s" % space_name(space)
    org = space_org(space)
    return "org:%s" % org if org else None


def tenant_of_workspace(user):
    user = str(user or "")
    if user.startswith("org-") and len(user) > 4:
        return "org:%s" % user[4:]
    return "user:%s" % user


def org_of_workspace(user):
    user = str(user or "")
    if user.startswith("org-") and len(user) > 4:
        return user[4:]
    return None


def tenant_dir(root, tenant):
    """Where one tenant's ACL documents live, or None for an unknown tenant."""
    if not tenant or ":" not in str(tenant):
        return None
    kind, name = str(tenant).split(":", 1)
    if not name or "/" in name or name in (".", ".."):
        return None
    if kind == "org":
        return os.path.join(os.path.abspath(root), "orgs", name)
    if kind == "user":
        return os.path.join(os.path.abspath(root), "users", name)
    return None


def _org_members(root, org):
    """uid -> role, read from the org model's members document.

    core_py must not import rebar_mcp_server (the dependency points the other
    way), so the one field this module needs is read directly.  A missing or
    broken document is an empty membership: fail closed, never open.
    """
    doc = _read_json(os.path.join(os.path.abspath(root), "orgs", org,
                                  "members.json"), {})
    org_doc = _read_json(os.path.join(os.path.abspath(root), "orgs", org,
                                      "org.json"), {})
    if isinstance(org_doc, dict) and org_doc.get("deleted"):
        # a soft-deleted organisation has no members any more, whatever the
        # membership file still lists for audit
        return {}
    members = doc.get("members") if isinstance(doc, dict) else None
    if not isinstance(members, dict):
        return {}
    return {str(uid): str(ent.get("role"))
            for uid, ent in members.items() if isinstance(ent, dict)}


def _org_deleted(root, org):
    doc = _read_json(os.path.join(os.path.abspath(root), "orgs", org,
                                  "org.json"), {})
    return bool(isinstance(doc, dict) and doc.get("deleted"))


def valid_user_id(uid):
    """A person's workspace id: one plain component, not the org namespace."""
    uid = str(uid or "")
    return (bool(USER_ID_RE.match(uid)) and uid not in (".", "..")
            and not uid.startswith("org-"))


# -- the relation store -----------------------------------------------------

class RelationStore:
    """One tenant's ReBAC tuples, read and written as a whole document.

    The document is small (membership, not content), so a read-modify-write
    under a file lock is simpler than an index and cannot disagree with
    itself.  Every write is atomic; a corrupt document reads as empty, which
    hides spaces rather than opening them.
    """

    def __init__(self, root, tenant):
        self.root = os.path.abspath(root)
        self.tenant = tenant
        base = tenant_dir(self.root, tenant)
        if base is None:
            raise ValueError("unknown tenant %r" % (tenant,))
        self.path = os.path.join(base, "relations.json")
        self.spaces_path = os.path.join(base, "spaces.json")
        # Per-instance caches: a store is built for one request, so these
        # cannot outlive a membership change. The check expansion is the hot
        # path of the prefilter and used to re-read the document per step.
        self._tuples_cache = None
        self._org_cache = {}
        self._role_cache = {}

    def _read(self):
        doc = _read_json(self.path, {})
        tuples = doc.get("tuples") if isinstance(doc, dict) else None
        if not isinstance(tuples, list):
            return []
        return [t for t in tuples if isinstance(t, dict)
                and t.get("object") and t.get("relation")
                and t.get("subject")]

    def tuples(self):
        if self._tuples_cache is None:
            self._tuples_cache = self._read()
        return self._tuples_cache

    def _invalidate(self):
        self._tuples_cache = None
        self._org_cache = {}
        self._role_cache = {}

    def add(self, obj, relation, subject):
        if not (isinstance(obj, str) and obj and valid_principal(obj)):
            raise ValueError("object must be a principal-shaped id")
        if not RELATION_RE.match(str(relation or "")):
            raise ValueError("invalid relation %r" % (relation,))
        if not valid_principal(subject):
            raise ValueError("subject must be user:<uid> or an object#relation")
        with _file_lock(self.path):
            rows = self._read()
            row = {"object": obj, "relation": relation, "subject": subject}
            if row not in rows:
                rows.append(row)
                _atomic_json(self.path, {"version": 1, "tuples": rows})
        self._invalidate()
        return row

    def remove(self, obj, relation=None, subject=None):
        with _file_lock(self.path):
            rows = self._read()
            kept = [r for r in rows
                    if not (r.get("object") == obj
                            and (relation is None
                                 or r.get("relation") == relation)
                            and (subject is None
                                 or r.get("subject") == subject))]
            gone = len(rows) - len(kept)
            if gone:
                _atomic_json(self.path, {"version": 1, "tuples": kept})
        self._invalidate()
        return gone

    def spaces(self):
        doc = _read_json(self.spaces_path, {})
        spaces = doc.get("spaces") if isinstance(doc, dict) else None
        return spaces if isinstance(spaces, dict) else {}

    def space(self, space):
        return self.spaces().get(space)

    def save_space(self, doc):
        with _file_lock(self.spaces_path):
            spaces = self.spaces()
            spaces[str(doc["id"])] = doc
            _atomic_json(self.spaces_path,
                         {"version": 1, "spaces": spaces})

    def delete_space(self, space):
        with _file_lock(self.spaces_path):
            spaces = self.spaces()
            if space not in spaces:
                return False
            del spaces[space]
            _atomic_json(self.spaces_path,
                         {"version": 1, "spaces": spaces})
        return True

    # -- check ---------------------------------------------------------
    def check(self, obj, relation, principal, _depth=0, _seen=None):
        """Whether `principal` holds `relation` on `obj`.

        Zanzibar expansion: direct tuples, userset subjects (``X#rel``),
        parent spaces and - for an organisation object only - the
        organisation's RBAC membership.  A visited set plus a depth limit
        make a cyclic graph terminate, and an unknown relation is False.
        """
        if _depth > MAX_DEPTH or not obj or not relation:
            return False
        want = _IMPLIES.get(str(relation))
        if not want:
            return False
        principal = str(principal or "")
        _seen = _seen if _seen is not None else set()
        key = (str(obj), str(relation), principal)
        if key in _seen:
            return False
        _seen.add(key)
        if obj.startswith("personal:"):
            # A person's own space is theirs without a stored tuple: it is
            # the one space whose membership is the workspace itself.
            return principal == "user:" + obj.split(":", 1)[1]
        rows = self.tuples()
        for row in rows:
            if row.get("object") != obj:
                continue
            if row.get("relation") not in want:
                continue
            if self._subject_matches(row.get("subject"), principal,
                                     _depth, _seen):
                return True
        if obj.startswith("org:"):
            org = obj.split(":", 1)[1]
            if _org_deleted(self.root, org):
                return False
            members = self._org_cache.get(org)
            if members is None:
                members = self._org_cache[org] = _org_members(self.root, org)
            uid = principal[len("user:"):] if principal.startswith("user:") \
                else principal
            role = members.get(uid)
            if role and _ORG_ROLE_RELATION.get(role) in want:
                return True
            # the organisation's own shared workspace is a service principal
            # of that organisation: it acts as the org itself, never as a
            # person, and cannot reach a team or a personal space.
            if principal == "user:org-%s" % org:
                return True
        for row in rows:
            if row.get("object") == obj and row.get("relation") == "parent":
                if self.check(row.get("subject"), relation, principal,
                              _depth + 1, _seen):
                    return True
        return False

    def _subject_matches(self, subject, principal, depth, seen):
        subject = str(subject or "")
        if subject == principal:
            return True
        if "#" in subject:
            obj, rel = subject.rsplit("#", 1)
            return self.check(obj, rel, principal, depth + 1, seen)
        # a bare object subject means its member relation
        if ":" in subject:
            return self.check(subject, "member", principal, depth + 1, seen)
        return False

    def role(self, space, principal):
        """The strongest space role a principal holds, or None."""
        key = (str(space), str(principal))
        if key in self._role_cache:
            return self._role_cache[key]
        found = None
        for name in reversed(SPACE_ROLES):
            if self.check(space, name, principal):
                found = name
                break
        self._role_cache[key] = found
        return found


# -- record metadata --------------------------------------------------------

def _record_owner(rec):
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    if meta.get("rebar_user"):
        return str(meta["rebar_user"])
    for tag in rec.get("tags") or []:
        tag = str(tag)
        if tag.startswith("user:") and len(tag) > 5:
            return tag[5:]
    return None


def effective_meta(rec, workspace_user):
    """(owner, tenant, space, acl) for one record, legacy rows included.

    A row written before Phase 2 has no metadata.  It is read through the
    same conservative defaults the workspace already had: it belongs to the
    workspace it lives in, and its space is that workspace's default.  An
    organisation's shared workspace therefore keeps its existing
    all-members-read behaviour for old rows, and a person's workspace stays
    private.  Nothing is opened beyond what workspace isolation already
    allowed.
    """
    owner = str(rec.get("owner") or "").strip()
    space = str(rec.get("space") or "").strip()
    tenant = str(rec.get("tenant") or "").strip()
    acl = rec.get("acl")
    acl = [a for a in acl if isinstance(a, dict)
           and valid_principal(a.get("principal"))
           and a.get("role") in ACL_ROLES] if isinstance(acl, list) else []
    if not owner:
        owner = _record_owner(rec) or str(workspace_user)
    if not space:
        org = org_of_workspace(workspace_user)
        space = org_space(org) if org else personal_space(owner)
    if not tenant:
        tenant = tenant_of_space(space) or tenant_of_workspace(workspace_user)
    return owner, tenant, space, acl


def acl_index_row(rec, workspace_user):
    owner, tenant, space, acl = effective_meta(rec, workspace_user)
    return {"record_id": str(rec.get("id") or ""), "owner": owner,
            "tenant": tenant, "space": space,
            "acl": json.dumps(acl, sort_keys=True)}


def _row_acl(row):
    try:
        value = json.loads(row.get("acl") or "[]")
    except ValueError:
        return []
    return [a for a in value if isinstance(a, dict)] if isinstance(
        value, list) else []


def _acl_role(acl, principal, store):
    best = None
    for entry in acl:
        role = str(entry.get("role") or "")
        if role not in ROLE_RANK:
            continue
        subject = str(entry.get("principal") or "")
        if subject == principal or (
                store is not None
                and store._subject_matches(subject, principal, 0, set())):
            if best is None or ROLE_RANK[role] > ROLE_RANK[best]:
                best = role
    return best


def _highest(*roles):
    best = None
    for role in roles:
        if role and (best is None or ROLE_RANK.get(role, 0) > ROLE_RANK[best]):
            best = role
    return best


def row_role(row, principal, store):
    """The role one ACL-index row grants this principal, or None.

    The owner is always the owner.  Otherwise the strongest of the explicit
    ACL grant and the space's own relation wins.  There is no admin bypass:
    an organisation owner who is not in the space gets nothing here.
    """
    owner = str(row.get("owner") or "")
    if owner and (owner == principal or "user:" + owner == principal):
        return "owner"
    space = str(row.get("space") or "")
    space_role = store.role(space, principal) if store is not None else None
    return _highest(space_role, _acl_role(_row_acl(row), principal, store))


def row_can(row, principal, action, store):
    role = row_role(row, principal, store)
    if role is None:
        return False
    need = {"read": "reader", "write": "writer",
            "share": "admin", "admin": "admin"}.get(action, "reader")
    return ROLE_RANK[role] >= ROLE_RANK[need]


def acl_mode(env=None):
    """The deployment's ACL mode: enforce (default), compat or off.

    ``compat`` keeps indexing and metadata but never hides a row that the old
    workspace isolation would have shown, so a deployment can migrate with
    the new code in place.  ``off`` disables the prefilter entirely.  An
    unknown value raises rather than guessing open.
    """
    raw = str((os.environ if env is None else env).get(ACL_MODE_ENV)
              or "enforce").strip().lower()
    if raw not in ACL_MODES:
        raise ValueError("%s must be one of %s, got %r"
                         % (ACL_MODE_ENV, ", ".join(ACL_MODES), raw))
    return raw


# -- the ToolCtl mixin ------------------------------------------------------

class SpaceAclMixin:
    """Space and ACL operations on the engine controller.

    These methods are the one surface every caller uses: chat tools, the MCP
    `rebar_acl` tool, the HTTP org routes and ModelAPI all reach the same
    implementation, so the UI can never state a rule the engine does not
    enforce.
    """

    # -- identity and location ----------------------------------------
    def _acl_root(self):
        root = getattr(self, "root", None)
        if root:
            return os.path.abspath(root)
        data = os.path.abspath(getattr(self, "data", "."))
        return os.path.dirname(os.path.dirname(data))

    def _actor_uid(self):
        actor = getattr(self, "actor", None)
        if actor:
            return str(actor)
        return str(getattr(self, "user", "default"))

    def _actor_principal(self):
        return "user:%s" % self._actor_uid()

    def _workspace_tenant(self):
        return tenant_of_workspace(getattr(self, "user", "default"))

    def _tenant_for_space(self, space):
        return tenant_of_space(space) or self._workspace_tenant()

    def _store(self, tenant=None):
        return RelationStore(self._acl_root(),
                             tenant or self._workspace_tenant())

    def _require_org_member(self, org, need="viewer"):
        """(role, error) for the actor's organisation membership."""
        role = _org_members(self._acl_root(), org).get(self._actor_uid())
        if role is None:
            return None, {"ok": False, "code": "forbidden",
                          "error": "not a member of %s" % org}
        rank = {"viewer": 1, "member": 2, "admin": 3, "owner": 4}
        if rank.get(role, 0) < rank.get(need, 1):
            return None, {"ok": False, "code": "forbidden",
                          "error": "%s requires the %s role (you are %s)"
                                   % (org, need, role)}
        return role, None

    def _space_admin(self, space):
        """Whether the actor may manage this space's membership."""
        org = space_org(space)
        store = self._store(self._tenant_for_space(space))
        if store.role(space, self._actor_principal()) in ("admin", "owner"):
            return True
        if org:
            role, _ = self._require_org_member(org, "admin")
            return role is not None and space_type(space) == "org"
        return False

    # -- spaces --------------------------------------------------------
    def _space_doc(self, space):
        store = self._store(self._tenant_for_space(space))
        doc = store.space(space)
        if isinstance(doc, dict):
            return doc
        kind = space_type(space)
        if not valid_space_id(space):
            return None
        org = space_org(space)
        return {"id": space, "type": kind, "name": space_name(space),
                "tenant": tenant_of_space(space), "org": org,
                "parent": None, "created": None, "created_by": None,
                "implicit": True}

    def space_get(self, space):
        space = str(space or "")
        doc = self._space_doc(space)
        if doc is None:
            return {"ok": False, "code": "invalid_space",
                    "error": "not a space id: %r" % space}
        store = self._store(self._tenant_for_space(space))
        role = store.role(space, self._actor_principal())
        if role is None and not self._space_admin(space):
            return {"ok": False, "code": "forbidden",
                    "error": "you are not in %s" % space}
        return {"ok": True, "space": doc, "role": role,
                "members": self._space_members(space, store)}

    def _space_members(self, space, store):
        """Members of a space, as relation rows that name a person."""
        out = []
        for row in store.tuples():
            if row.get("object") != space:
                continue
            subject = str(row.get("subject") or "")
            if subject.startswith("user:"):
                out.append({"user": subject[5:], "role": row.get("relation"),
                            "via": "direct"})
            elif "#" in subject:
                out.append({"principal": subject, "role": row.get("relation"),
                            "via": "userset"})
        org = space_org(space)
        if org and space_type(space) == "org":
            for uid, role in sorted(_org_members(self._acl_root(), org).items()):
                out.append({"user": uid, "role": role, "via": "org"})
        return out

    def space_list(self, org=None):
        """Every space the actor can read, in one tenant (or all theirs)."""
        principal = self._actor_principal()
        tenants = []
        if org:
            org = str(org)
            if not ORG_ID_RE.match(org):
                return {"ok": False, "code": "invalid_org",
                        "error": "invalid organisation id"}
            tenants.append("org:%s" % org)
        else:
            tenants.append(self._workspace_tenant())
            current_org = org_of_workspace(getattr(self, "user", ""))
            if current_org:
                tenants.append("org:%s" % current_org)
        rows, seen = [], set()
        for tenant in tenants:
            store = self._store(tenant)
            spaces = dict(store.spaces())
            if tenant.startswith("org:"):
                o = tenant.split(":", 1)[1]
                spaces.setdefault(org_space(o), self._space_doc(org_space(o)))
            elif tenant.startswith("user:"):
                u = tenant.split(":", 1)[1]
                spaces.setdefault(personal_space(u),
                                  self._space_doc(personal_space(u)))
            for space in sorted(spaces):
                if space in seen:
                    continue
                seen.add(space)
                role = store.role(space, principal)
                if role is None:
                    continue
                doc = spaces[space] if isinstance(spaces[space], dict) else {}
                rows.append({"id": space, "type": space_type(space),
                             "name": doc.get("name") or space_name(space),
                             "tenant": tenant, "role": role,
                             "parent": doc.get("parent"),
                             "implicit": bool(doc.get("implicit"))})
        return {"ok": True, "user": self._actor_uid(), "spaces": rows,
                "count": len(rows)}

    def space_create(self, kind, name, parent=None, org=None):
        kind = str(kind or "").strip().lower()
        if kind not in ("team", "project"):
            return {"ok": False, "code": "invalid_space_type",
                    "error": "create a team or project space; personal and "
                             "org spaces already exist"}
        org = str(org or space_org(str(parent or ""))
                  or org_of_workspace(getattr(self, "user", "")) or "")
        if not org:
            return {"ok": False, "code": "invalid_org",
                    "error": "a team or project space belongs to an organisation"}
        role, err = self._require_org_member(org, "member")
        if err:
            return err
        slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:32]
        if not slug or not slug[0].isalnum():
            return {"ok": False, "code": "invalid_name",
                    "error": "a space needs a name (letters or digits)"}
        space = ("%s:%s:%s" % (kind, org, slug))
        if not valid_space_id(space):
            return {"ok": False, "code": "invalid_space",
                    "error": "could not form a space id from that name"}
        store = self._store("org:%s" % org)
        if store.space(space) is not None:
            return {"ok": False, "code": "space_exists",
                    "error": "%s already exists" % space}
        if parent:
            parent = str(parent)
            if tenant_of_space(parent) != "org:%s" % org:
                return {"ok": False, "code": "invalid_parent",
                        "error": "parent space is in another tenant"}
            if store.role(parent, self._actor_principal()) is None:
                return {"ok": False, "code": "forbidden",
                        "error": "you are not in the parent space"}
        doc = {"id": space, "type": kind, "name": str(name).strip()[:80],
               "tenant": "org:%s" % org, "org": org,
               "parent": parent, "created": _now(),
               "created_by": self._actor_uid(), "implicit": False}
        store.save_space(doc)
        store.add(space, "owner", self._actor_principal())
        if parent:
            store.add(space, "parent", parent)
        self._acl_audit("space.create", space,
                        {"kind": kind, "parent": parent})
        return {"ok": True, "space": doc,
                "role": store.role(space, self._actor_principal())}

    def space_member_add(self, space, user, role="reader"):
        space, user = str(space or ""), str(user or "")
        role = str(role or "reader")
        if role not in ("reader", "writer", "admin"):
            return {"ok": False, "code": "invalid_role",
                    "error": "role must be reader, writer or admin"}
        if not valid_space_id(space):
            return {"ok": False, "code": "invalid_space",
                    "error": "invalid space id"}
        if not valid_user_id(user):
            return {"ok": False, "code": "invalid_user",
                    "error": "user must be a plain workspace name"}
        if not self._space_admin(space):
            return {"ok": False, "code": "forbidden",
                    "error": "only a space admin may add members"}
        store = self._store(self._tenant_for_space(space))
        # set semantics: the new role replaces an older direct grant, but
        # never the owner tuple - ownership is transferred, not overwritten
        for relation in ("reader", "writer", "admin", "member"):
            store.remove(space, relation, "user:%s" % user)
        store.add(space, role, "user:%s" % user)
        self._acl_audit("space.member_add", space,
                        {"user": user, "role": role})
        return {"ok": True, "space": space, "user": user, "role": role}

    def space_member_remove(self, space, user):
        space, user = str(space or ""), str(user or "")
        if not valid_space_id(space):
            return {"ok": False, "code": "invalid_space",
                    "error": "invalid space id"}
        if not valid_user_id(user):
            return {"ok": False, "code": "invalid_user",
                    "error": "user must be a plain workspace name"}
        if not self._space_admin(space):
            return {"ok": False, "code": "forbidden",
                    "error": "only a space admin may remove members"}
        store = self._store(self._tenant_for_space(space))
        if store.check(space, "owner", "user:%s" % user) and not store.check(
                space, "owner", self._actor_principal()):
            return {"ok": False, "code": "forbidden",
                    "error": "only the owner can remove an owner; transfer "
                             "ownership first"}
        if store.check(space, "owner", "user:%s" % user):
            owners = [row for row in store.tuples()
                      if row.get("object") == space
                      and row.get("relation") == "owner"
                      and str(row.get("subject") or "").startswith("user:")]
            if len(owners) <= 1:
                return {"ok": False, "code": "last_owner",
                        "error": "a space needs an owner; give somebody else "
                                 "the owner relation first"}
        gone = 0
        for relation in ("reader", "writer", "admin", "owner", "member"):
            gone += store.remove(space, relation, "user:%s" % user)
        self._acl_audit("space.member_remove", space,
                        {"user": user, "removed": gone})
        return {"ok": True, "space": space, "user": user, "removed": gone}

    def space_delete(self, space):
        space = str(space or "")
        if not valid_space_id(space):
            return {"ok": False, "code": "invalid_space",
                    "error": "invalid space id"}
        if not self._space_admin(space):
            return {"ok": False, "code": "forbidden",
                    "error": "only a space admin may delete a space"}
        store = self._store(self._tenant_for_space(space))
        gone = store.delete_space(space)
        store.remove(space)
        self._acl_audit("space.delete", space, {"removed": gone})
        return {"ok": True, "space": space, "deleted": gone}

    def set_space(self, space):
        """Choose the space new records of this turn are written into."""
        space = str(space or "").strip()
        if not valid_space_id(space):
            return {"ok": False, "code": "invalid_space",
                    "error": "invalid space id"}
        if (space_type(space) == "personal"
                and org_of_workspace(getattr(self, "user", ""))):
            return {"ok": False, "code": "invalid_space",
                    "error": "personal records stay in the personal "
                             "workspace; choose a shared space here"}
        store = self._store(self._tenant_for_space(space))
        role = store.role(space, self._actor_principal())
        if role is None or ROLE_RANK.get(role, 0) < ROLE_RANK["writer"]:
            return {"ok": False, "code": "forbidden",
                    "error": "you need write access to %s" % space}
        self._space = space
        return {"ok": True, "space": space}

    def active_space(self):
        return self._active_space()

    def _active_space(self):
        asked = getattr(self, "_space", None)
        if asked:
            return str(asked)
        org = org_of_workspace(getattr(self, "user", ""))
        if org:
            return org_space(org)
        return personal_space(self._actor_uid())

    # -- relations -----------------------------------------------------
    def relation_add(self, obj, relation, subject):
        obj = str(obj or "").strip()
        if not obj:
            return {"ok": False, "code": "invalid_object",
                    "error": "an object is required"}
        tenant = tenant_of_space(obj)
        if tenant is None:
            kind, _, name = str(obj or "").partition(":")
            if kind in ("org", "user") and name:
                tenant = "%s:%s" % (kind, name)
            else:
                tenant = self._workspace_tenant()
        store = self._store(tenant)
        if not self._relation_admin(obj, store):
            return {"ok": False, "code": "forbidden",
                    "error": "only an admin of %s may change its relations"
                             % obj}
        try:
            row = store.add(obj, relation, subject)
        except ValueError as exc:
            return {"ok": False, "code": "invalid_relation",
                    "error": str(exc)}
        self._acl_audit("relation.add", obj, dict(row))
        return {"ok": True, "tuple": row}

    def relation_remove(self, obj, relation=None, subject=None):
        obj = str(obj or "").strip()
        if not obj:
            return {"ok": False, "code": "invalid_object",
                    "error": "an object is required"}
        tenant = tenant_of_space(obj)
        if tenant is None:
            kind, _, name = str(obj or "").partition(":")
            tenant = ("%s:%s" % (kind, name) if kind in ("org", "user") and name
                      else self._workspace_tenant())
        store = self._store(tenant)
        if not self._relation_admin(obj, store):
            return {"ok": False, "code": "forbidden",
                    "error": "only an admin of %s may change its relations"
                             % obj}
        gone = store.remove(obj, relation, subject)
        self._acl_audit("relation.remove", obj,
                        {"relation": relation, "subject": subject,
                         "removed": gone})
        return {"ok": True, "object": obj, "removed": gone}

    def relation_list(self, obj=None):
        if obj is not None:
            obj = str(obj or "").strip()
            if not obj:
                return {"ok": False, "code": "invalid_object",
                        "error": "an object is required"}
        store = self._store(tenant_of_space(obj) if obj
                            else self._workspace_tenant())
        rows = [r for r in store.tuples()
                if obj is None or r.get("object") == obj]
        if obj is not None and store.role(obj, self._actor_principal()) is None \
                and not self._space_admin(obj):
            return {"ok": False, "code": "forbidden",
                    "error": "you are not in %s" % obj}
        return {"ok": True, "object": obj, "tuples": rows,
                "count": len(rows)}

    def _relation_admin(self, obj, store):
        if store.role(obj, self._actor_principal()) in ("admin", "owner"):
            return True
        # An organisation admin manages the organisation's own space. Team
        # and project spaces are ReBAC and never inherit that role - letting
        # relation_add use the org-admin fallback would mint team grants for
        # somebody the team never admitted.
        org = space_org(obj)
        if org and space_type(obj) == "org":
            role, _ = self._require_org_member(org, "admin")
            return role is not None
        return False

    def access_check(self, principal, obj, relation):
        """Whether a principal holds a relation; only about yourself unless admin."""
        principal = str(principal or "") or self._actor_principal()
        obj = str(obj or "").strip()
        relation = str(relation or "").strip()
        if not obj or not relation:
            return {"ok": False, "code": "invalid_object",
                    "error": "an object and a relation are required"}
        if not principal.startswith("user:"):
            principal = "user:%s" % principal
        if principal != self._actor_principal():
            org = space_org(obj) or (obj.split(":", 1)[1]
                                    if str(obj).startswith("org:") else None)
            role = _org_members(self._acl_root(), org).get(self._actor_uid()) \
                if org else None
            if role not in ("admin", "owner"):
                return {"ok": False, "code": "forbidden",
                        "error": "you may only check your own access"}
        store = self._store(tenant_of_space(obj) or self._workspace_tenant())
        return {"ok": True, "principal": principal, "object": obj,
                "relation": relation,
                "allowed": store.check(obj, relation, principal)}

    # -- records -------------------------------------------------------
    def record_acl(self, tool, record_id):
        tool, record_id = str(tool or ""), str(record_id or "")
        if not tool or not record_id:
            return {"ok": False, "code": "not_found",
                    "error": "no such record"}
        rec = self._find_record_raw(tool, record_id)
        if rec is None:
            return {"ok": False, "code": "not_found",
                    "error": "no such record"}
        owner, tenant, space, acl = effective_meta(
            rec, getattr(self, "user", "default"))
        store = self._store(tenant)
        principal = self._actor_principal()
        if not row_can({"owner": owner, "space": space, "acl": json.dumps(acl)},
                       principal, "read", store):
            return {"ok": False, "code": "forbidden",
                    "error": "you cannot read that record"}
        return {"ok": True, "tool": tool, "id": str(record_id),
                "owner": owner, "tenant": tenant, "space": space,
                "acl": acl, "role": row_role(
                    {"owner": owner, "space": space,
                     "acl": json.dumps(acl)}, principal, store)}

    def share_record(self, tool, record_id, principal, role="reader"):
        """Grant one principal a role on one record (owner or space admin)."""
        role = str(role or "reader")
        principal = str(principal or "")
        tool, record_id = str(tool or ""), str(record_id or "")
        if not tool or not record_id:
            return {"ok": False, "code": "not_found",
                    "error": "no such record"}
        if role not in ACL_ROLES:
            return {"ok": False, "code": "invalid_role",
                    "error": "role must be reader, writer or admin"}
        if not valid_principal(principal):
            return {"ok": False, "code": "invalid_principal",
                    "error": "principal must be user:<uid>, org:<org>#member "
                             "or team:<org>:<name>#member"}
        rec = self._find_record_raw(tool, record_id)
        if rec is None:
            return {"ok": False, "code": "not_found", "error": "no such record"}
        owner, tenant, space, acl = effective_meta(
            rec, getattr(self, "user", "default"))
        target_space = str(principal).split("#", 1)[0]
        target_tenant = tenant_of_space(target_space)
        if target_tenant and target_tenant != tenant:
            # The ACL is evaluated inside the record's tenant store, so a
            # userset from another organisation's tenant could never match:
            # accepting it would be a share that silently grants nothing.
            return {"ok": False, "code": "invalid_principal",
                    "error": "%s belongs to %s, not this record's organisation"
                             % (target_space, target_tenant)}
        store = self._store(tenant)
        actor = self._actor_principal()
        row = {"owner": owner, "space": space, "acl": json.dumps(acl)}
        if not row_can(row, actor, "share", store):
            return {"ok": False, "code": "forbidden",
                    "error": "only the owner or a space admin may share it"}
        if space_type(space) == "personal" and principal != "user:%s" % owner:
            return {"ok": False, "code": "personal_record",
                    "error": "personal records stay in the personal store; "
                             "move it to a shared space to share it"}
        if principal == "user:%s" % owner:
            return {"ok": False, "code": "already_owner",
                    "error": "the owner already has every role"}
        acl = [a for a in acl if a.get("principal") != principal]
        acl.append({"principal": principal, "role": role})
        rec["acl"] = acl
        rec.setdefault("owner", owner)
        rec.setdefault("space", space)
        rec.setdefault("tenant", tenant)
        self._save_records_direct(tool, rec)
        self._acl_audit("record.share", "%s/%s" % (tool, record_id),
                        {"principal": principal, "role": role})
        return {"ok": True, "tool": tool, "id": str(record_id),
                "acl": acl, "shared": principal, "role": role}

    def unshare_record(self, tool, record_id, principal=None):
        tool, record_id = str(tool or ""), str(record_id or "")
        if not tool or not record_id:
            return {"ok": False, "code": "not_found",
                    "error": "no such record"}
        rec = self._find_record_raw(tool, record_id)
        if rec is None:
            return {"ok": False, "code": "not_found", "error": "no such record"}
        owner, tenant, space, acl = effective_meta(
            rec, getattr(self, "user", "default"))
        store = self._store(tenant)
        actor = self._actor_principal()
        row = {"owner": owner, "space": space, "acl": json.dumps(acl)}
        if not row_can(row, actor, "share", store):
            return {"ok": False, "code": "forbidden",
                    "error": "only the owner or a space admin may unshare it"}
        if principal is None:
            kept, gone = [], [a.get("principal") for a in acl]
        else:
            principal = str(principal)
            kept = [a for a in acl if a.get("principal") != principal]
            gone = [principal] if len(kept) != len(acl) else []
        rec["acl"] = kept
        self._save_records_direct(tool, rec)
        self._acl_audit("record.unshare", "%s/%s" % (tool, record_id),
                        {"principals": gone})
        return {"ok": True, "tool": tool, "id": str(record_id),
                "acl": kept, "unshared": gone}

    def _find_record_raw(self, tool, record_id):
        for rec in self._load_raw(tool):
            if str(rec.get("id")) == str(record_id):
                return rec
        return None

    def _save_records_direct(self, tool, rec):
        """Write one changed record back without dropping its neighbours."""
        records = self._load_raw(tool)
        for i, old in enumerate(records):
            if str(old.get("id")) == str(rec.get("id")):
                records[i] = rec
                break
        else:
            records.append(rec)
        self._save(tool, records)

    # -- migration and reporting --------------------------------------
    def acl_report(self):
        rows, spaces = [], set()
        for tool in sorted(getattr(self, "tools", {})):
            try:
                recs = self._load_raw(tool)
            except Exception:  # noqa: BLE001 - a report must still answer
                continue
            owned = sum(1 for r in recs if r.get("owner"))
            for rec in recs:
                _owner, _tenant, space, _acl = effective_meta(
                    rec, getattr(self, "user", "default"))
                spaces.add(space)
            rows.append({"tool": tool, "records": len(recs),
                         "with_owner": owned,
                         "legacy": len(recs) - owned})
        return {"ok": True, "workspace": getattr(self, "user", "default"),
                "actor": self._actor_uid(), "mode": acl_mode(),
                "tenant": self._workspace_tenant(),
                "spaces": sorted(spaces), "tools": rows}

    def acl_migrate(self, write=False):
        """Give legacy records their metadata and (re)build the ACL index.

        Dry run by default.  The metadata is the record's existing effective
        one - the migration only makes explicit what the read path already
        assumed, so it cannot widen visibility.  A write goes through the
        same ``_save`` as any mutation, and therefore through the ACL write
        check.
        """
        report = {"workspace": getattr(self, "user", "default"),
                  "write": bool(write), "tools": [], "records": 0,
                  "stamped": 0}
        for tool in sorted(getattr(self, "tools", {})):
            recs = self._load_raw(tool)
            changed = 0
            for rec in recs:
                if rec.get("owner") and rec.get("space") and rec.get("tenant"):
                    continue
                owner, tenant, space, acl = effective_meta(
                    rec, getattr(self, "user", "default"))
                changed += 1
                if write:
                    rec["owner"], rec["tenant"], rec["space"] = (
                        owner, tenant, space)
                    rec.setdefault("acl", acl)
            if write and changed:
                try:
                    self._save(tool, recs)
                except Exception as exc:  # noqa: BLE001 - one tool, one report
                    report["tools"].append(
                        {"tool": tool, "records": len(recs),
                         "legacy": changed, "refused": str(exc)})
                    report["records"] += len(recs)
                    report["stamped"] += changed
                    continue
            report["tools"].append({"tool": tool, "records": len(recs),
                                    "legacy": changed})
            report["records"] += len(recs)
            report["stamped"] += changed
        return {"ok": True, **report}

    def _acl_audit(self, event, target, detail):
        """One append-only row per ACL change; never record content."""
        try:
            base = tenant_dir(self._acl_root(), self._workspace_tenant())
            if base is None:
                return
            os.makedirs(base, mode=0o700, exist_ok=True)
            row = {"ts": _now(), "event": event, "actor": self._actor_uid(),
                   "target": str(target), "detail": detail or {}}
            fd = os.open(os.path.join(base, "acl_audit.jsonl"),
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, (json.dumps(row, sort_keys=True) + "\n").encode())
            finally:
                os.close(fd)
        except OSError:
            pass
