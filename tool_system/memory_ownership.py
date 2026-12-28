"""Who a mirrored Totem memory belongs to, and what a row without an owner means.

Every REBAR writer tags the rows it mirrors into the shared Totem project with
``user:<uid>`` and repeats it in ``metadata.rebar_user`` (see
``tools/crud.py`` in rebar-mcp). A row carrying neither predates that
agreement: it is *legacy*, and nothing on it says whose it is.

Reading a legacy row for every workspace is a cross-workspace disclosure: the
first person to ask would see another person's memories. Hiding it from
everyone forever is the opposite mistake, because in the single-workspace
deployment this store was written for, every legacy row is that one person's.
So the policy is explicit, first hit wins:

    REBAR_MEMORY_LEGACY_OWNER=<uid>  these rows belong to <uid> (explicit claim)
    REBAR_MULTI_TENANT=1            legacy rows are hidden from workspace reads
    REBAR_MULTI_TENANT=0            legacy rows belong to the one workspace
    unset                           inferred: REBAR_API_KEYS configured, or more
                                    than one workspace under the data root,
                                    means multi-tenant -> hidden; a single
                                    workspace (the normal install) owns them

Nothing is destroyed either way: ``claim`` below rewrites the rows with an
owner tag, so a legacy store becomes an ordinary owned one:

    python3 tool_system/memory_ownership.py status [--root DIR] [--store DIR]
    python3 tool_system/memory_ownership.py claim --owner alice --store DIR [--write]

``status`` prints counts and the resolved policy, never memory text.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import sys

LEGACY_OWNER_ENV = "REBAR_MEMORY_LEGACY_OWNER"
MULTI_TENANT_ENV = "REBAR_MULTI_TENANT"
CHAT_USER_ENV = "REBAR_CHAT_USER"
API_KEYS_ENV = "REBAR_API_KEYS"


def owner_of(hit):
    """The recorded owner of one memory row, or None when it predates owners."""
    if not isinstance(hit, dict):
        return None
    meta = hit.get("metadata")
    if isinstance(meta, dict) and meta.get("rebar_user"):
        return str(meta["rebar_user"])
    for tag in hit.get("tags") or []:
        tag = str(tag)
        if tag.startswith("user:") and len(tag) > 5:
            return tag[5:]
    return None


def _workspaces(root):
    """Workspace ids under a data root, read without creating anything."""
    if not root:
        return None
    base = os.path.join(root, "users")
    try:
        return sorted(n for n in os.listdir(base)
                      if not n.startswith(".")
                      and os.path.isdir(os.path.join(base, n)))
    except OSError:
        return None


def _api_keys(env):
    """Whether the configured API key map names any user, parsed not guessed.

    REBAR_API_KEYS is a JSON object or token=user pairs. A malformed value is
    the deployment's error and is treated as present (the safe direction: it
    can only hide legacy rows), while an explicitly empty map is absent.
    """
    raw = str(env.get(API_KEYS_ENV) or "").strip()
    if not raw:
        return False
    try:
        if raw.startswith("{"):
            return bool(json.loads(raw))
        return any("=" in part for part in raw.split(",") if part.strip())
    except ValueError:
        return True


def _multi_tenant(env, names, root):
    """The deployment's multi-tenant answer, one rule in one place.

    The canonical rules live in core_py.rebar_access.multi_tenant_mode when
    that module is importable (and only for the real environment, since that
    function reads os.environ itself). Otherwise the same precedence runs
    here: an explicit REBAR_MULTI_TENANT value, then the API key map, then the
    workspace count. An invalid explicit value raises rather than guessing.
    """
    if env is os.environ:
        try:
            from core_py.rebar_access import multi_tenant_mode
        except Exception:
            _fell_back()
            multi_tenant_mode = None
        if multi_tenant_mode is not None:
            # `root` is the data root, which holds users/ beside other
            # directories (orgs/, totem-runtime/, settings). Handing it to a
            # function that counts workspaces UNDER its argument read those
            # siblings as extra people: one owner with a scratch directory was
            # classified multi-tenant and their own legacy rows were hidden
            # from them. The workspace names are the ones under users/, the
            # same directory `_workspaces` just read.
            users_root = (os.path.join(root, "users")
                          if root and names is not None else None)
            try:
                return bool(multi_tenant_mode(
                    api_keys=env.get(API_KEYS_ENV) or None,
                    users_root=users_root))
            except TypeError:
                # a signature this checkout does not know: fall through to
                # the local copy of the same rules
                pass
    raw = env.get(MULTI_TENANT_ENV)
    if raw is not None and str(raw).strip() != "":
        value = str(raw).strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ValueError("%s must be 1/0, got %r" % (MULTI_TENANT_ENV, raw))
    if _api_keys(env):
        return True
    return bool(names is not None and len(names) > 1)


def multi_tenant_mode(root=None, env=None):
    """The deployment's multi-tenant answer, for callers outside this module."""
    env = os.environ if env is None else env
    return _multi_tenant(env, _workspaces(root), root)


def legacy_policy(root=None, chat_user=None, env=None):
    """{owner, mode, reason} for rows that carry no owner tag.

    owner is the uid those rows are read as, or None when they are hidden.
    Pure: reads the environment (or the mapping given) and the workspace
    names under `root`, and writes nothing.
    """
    env = os.environ if env is None else env
    chat = chat_user or env.get(CHAT_USER_ENV) or "default"
    explicit = str(env.get(LEGACY_OWNER_ENV) or "").strip()
    if explicit:
        return {"owner": explicit, "mode": "claimed",
                "reason": "%s names the owner" % LEGACY_OWNER_ENV}
    names = _workspaces(root)
    if _multi_tenant(env, names, root):
        return {"owner": None, "mode": "hidden",
                "reason": "multi-tenant deployment: unowned rows are hidden"}
    if names:
        # exactly one workspace: that is the deployment the legacy rows were
        # written for, and it is named by the directory, not assumed
        return {"owner": names[0], "mode": "single",
                "reason": "the only workspace is %s" % names[0]}
    return {"owner": chat, "mode": "single",
            "reason": "no workspace directory yet: the chat user owns them"}


def owned_by(hit, user, root=None):
    """Whether this workspace may read one memory row.

    An owned row belongs to its owner. A legacy row belongs to whoever the
    policy names - and to nobody when the policy hides it, which is the
    multi-tenant answer and never a guess.
    """
    owner = owner_of(hit)
    if owner is not None:
        return owner == str(user)
    claim = legacy_policy(root=root)["owner"]
    return claim is not None and claim == str(user)


def claim_hint(policy=None):
    """One sentence a person can act on when their legacy rows are hidden."""
    policy = policy or legacy_policy()
    if policy["owner"] is not None:
        return None
    return ("rows written before ownership tags are hidden in multi-tenant "
            "mode; run `python3 tool_system/memory_ownership.py claim "
            "--owner <you> --store <totem project> --write` to give them an "
            "owner, or set %s=<you>" % LEGACY_OWNER_ENV)


def claim_legacy(owner, store=None, write=False, client=None, limit=1000):
    """Give every legacy row an owner tag; returns a content-free report.

    Dry run by default. The update is the store's own memory update, so the
    statement, window, evidence and every other tag stay exactly as they
    were; only the two ownership fields are added. A row already owned is
    never touched, so running it twice adds nothing.
    """
    owner = str(owner or "").strip()
    if not owner:
        raise ValueError("claim needs an owner")
    if client is None:
        import totem_client
        client = totem_client.TotemClient(project=store)
    report = {"store": getattr(client, "project", store), "write": bool(write),
              "legacy": 0, "claimed": 0, "failed": 0, "owned": 0}
    hits = client.memory_search(query="", tags=["rebar"], limit=limit,
                                include_expired=True,
                                include_stale=True) or []
    for hit in hits:
        if owner_of(hit) is not None:
            report["owned"] += 1
            continue
        report["legacy"] += 1
        if not write:
            continue
        tags = [t for t in (hit.get("tags") or [])
                if not str(t).startswith("user:")] + ["user:" + owner]
        meta = hit.get("metadata")
        meta = dict(meta) if isinstance(meta, dict) else {}
        meta["rebar_user"] = owner
        try:
            client.memory_update(hit.get("id"), tags=tags, metadata=meta,
                                 reason="legacy memory claimed for %s" % owner)
            report["claimed"] += 1
        except Exception as exc:  # noqa: BLE001 - one row must not stop the rest
            report["failed"] += 1
            sys.stderr.write("claim failed for %s: %s\n"
                             % (hit.get("id"), exc))
    return report


def _arguments(argv):
    out = {"cmd": None, "root": None, "store": None, "owner": None,
           "write": False, "limit": 1000}
    rest = list(argv)
    if rest and not rest[0].startswith("-"):
        out["cmd"] = rest.pop(0)
    while rest:
        word = rest.pop(0)
        if word == "--write":
            out["write"] = True
        elif word in ("--root", "--store", "--owner", "--limit") and rest:
            value = rest.pop(0)
            out[word[2:]] = int(value) if word == "--limit" else value
        else:
            raise SystemExit("unknown argument %r" % word)
    return out


def main(argv=None):
    args = _arguments(argv if argv is not None else sys.argv[1:])
    if args["cmd"] == "status":
        policy = legacy_policy(root=args["root"])
        out = {"policy": policy, "hint": claim_hint(policy)}
        try:
            import totem_client
            client = totem_client.TotemClient(project=args["store"])
            rows = client.memory_search(query="", tags=["rebar"],
                                        limit=args["limit"],
                                        include_expired=True,
                                        include_stale=True) or []
            out["rows"] = len(rows)
            out["legacy"] = len([r for r in rows
                                 if owner_of(r) is None])
        except Exception as exc:  # noqa: BLE001 - status must still answer
            _fell_back()
            out["store_error"] = "%s: %s" % (type(exc).__name__, exc)
        print(json.dumps(out, indent=2))
        return 0
    if args["cmd"] == "claim":
        rep = claim_legacy(args["owner"], store=args["store"],
                           write=args["write"], limit=args["limit"])
        print(json.dumps(rep, indent=2))
        return 0 if not rep["failed"] else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
