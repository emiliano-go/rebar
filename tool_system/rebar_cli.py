"""Operator CLI: serve, doctor, backup, records, bench.

The bar for this file is that a person who has never seen the machine can
answer two questions from it: is this thing healthy, and what did I break. So
`doctor` checks the things that actually stop the organ (a missing key, an
unwritable data root, a bad registry, a port held by an old process) and says
what to do about each one, and `backup` is one word with a retention policy
instead of a tar command somebody has to remember.

  python -m rebar_cli doctor
  python -m rebar_cli backup --keep 7
  python -m rebar_cli records
  python -m rebar_cli consolidate --org acme --scan
  python -m rebar_cli serve
  python -m rebar_cli bench --turns 2000 --concurrency 100
"""
import argparse
import glob
import json
import os
import shutil
import socket
import sys
import tarfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PY = sys.executable


def _engine():
    """Import the engine, which is where the data root is actually defined."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rebartools.tool_ctl as tool_ctl
    return tool_ctl


def data_root():
    """The record root, derived exactly the way the engine derives it.

    ~/.rebar holds the Totem mirror and the key, NOT the records: tool data
    lives beside the engine in rebartools/tool_data unless REBAR_DATA_ROOT or
    REBAR_TOOL_DATA says otherwise. Guessing `~/.rebar` is how doctor once
    reported 0 records on a workspace holding 134, and created an empty
    shadow workspace while it was there.
    """
    if os.environ.get("REBAR_DATA_ROOT"):
        return os.environ["REBAR_DATA_ROOT"]
    if os.environ.get("REBAR_TOOL_DATA"):
        return os.environ["REBAR_TOOL_DATA"]
    try:
        return _engine().DATA
    except Exception:
        return os.path.expanduser("~/.rebar")


def backup_dir():
    """Backups live outside the repository, or they get committed."""
    return os.environ.get("REBAR_BACKUP_DIR") or os.path.join(
        os.path.expanduser("~/.rebar"), "backups")


def users_dir(user):
    return os.path.join(data_root(), "users", user)


def _verdict(ok, level="FAIL"):
    return "ok  " if ok else level


def unit_env():
    """Environment= and EnvironmentFile= from the user's rebar-api unit.

    The doctor runs in somebody's shell; the service runs with the unit's
    environment. Reporting "decoder off" because this shell lacks the variable
    is a false alarm on a perfectly healthy box, and a check that lies is worse
    than no check at all. The shell wins where it is set, since that is what a
    hand-started process would use.
    """
    out = {}
    unit = os.path.expanduser("~/.config/systemd/user/rebar-api.service")
    try:
        with open(unit) as fh:
            rows = fh.read().splitlines()
    except OSError:
        return out
    for row in rows:
        row = row.strip()
        if row.startswith("Environment="):
            for part in row.split("=", 1)[1].split():
                if "=" in part:
                    k, v = part.split("=", 1)
                    out[k.strip()] = v.strip().strip('"')
        elif row.startswith("EnvironmentFile="):
            path = os.path.expanduser(row.split("=", 1)[1].strip())
            try:
                with open(path) as fh:
                    for ln in fh:
                        ln = ln.strip()
                        if ln and not ln.startswith("#") and "=" in ln:
                            k, v = ln.split("=", 1)
                            out.setdefault(k.strip(), v.strip())
            except OSError:
                pass
    return out


def cmd_doctor(args):
    """Every check that has ever stopped a start, in one pass."""
    user = args.user
    fails = 0
    warns = 0
    svc = unit_env()

    def envv(name, default=""):
        return os.environ.get(name) or svc.get(name) or default

    port = int(envv("REBAR_API_PORT", "8791"))

    def line(ok, name, detail="", warn=False):
        nonlocal fails, warns
        if ok:
            print("[ok]   %-28s %s" % (name, detail))
        elif warn:
            warns += 1
            print("[warn] %-28s %s" % (name, detail))
        else:
            fails += 1
            print("[FAIL] %-28s %s" % (name, detail))

    line(sys.version_info >= (3, 9), "python", sys.version.split()[0])
    try:
        import torch  # noqa: F401
        line(True, "torch", torch.__version__)
    except Exception as e:
        line(False, "torch", "not importable (%s); rules-only is fine, the "
             "decoder is not" % str(e)[:60], warn=True)

    root = data_root()
    try:
        os.makedirs(root, exist_ok=True)
        probe = os.path.join(root, ".doctor.tmp")
        with open(probe, "w") as fh:
            fh.write("x")
        os.remove(probe)
        line(True, "data root writable", root)
    except Exception as e:
        line(False, "data root writable", "%s (%s)" % (root, e))

    ud = users_dir(user)

    try:
        c = _engine().ToolCtl(user=user, data=root)
        line(True, "registry loads", "%d tools" % len(c.tools))
    except Exception as e:
        line(False, "registry loads", str(e)[:160])
        c = None

    # the workspace is provisioned by the engine, so it is checked after the
    # load: asking before it exists used to fail on a perfectly healthy box
    line(os.path.isdir(ud), "user workspace",
         ud if os.path.isdir(ud) else "%s (will be created on first turn)" % ud)

    key = envv("REBAR_API_KEY", "")
    line(bool(key), "api key",
         "set" if key else "missing: the socket is loopback-only but any "
         "local page could write")

    # port state: an organ already serving is a pass, a foreign listener is not
    s = socket.socket()
    s.settimeout(0.3)
    busy = s.connect_ex(("127.0.0.1", port)) == 0
    s.close()
    if busy:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/healthz" % port,
                                        timeout=1.5) as resp:
                h = json.loads(resp.read())
            line(True, "port %d" % port, "a rebar-api answers (%s, rss %s MB)"
                 % (h.get("model"), h.get("rss_mb")))
        except Exception:
            line(False, "port %d" % port, "held by something that is not "
                 "rebar-api; stop it or set REBAR_API_PORT", warn=True)
    else:
        line(True, "port %d" % port, "free")

    ck = envv("REBAR_INTENT_CKPT", "")
    if ck:
        line(os.path.exists(ck), "intent checkpoint", ck)
    else:
        line(True, "intent checkpoint", "not set (rules-only, decoder off)",
             warn=True)

    # The decoder's own state. A cache that stays empty across a live service
    # means the decoder is never reached, which is worth knowing before
    # wondering why repairs stopped happening.
    if envv("REBAR_DECODER") == "1":
        line(True, "decoder", "on, cache %s entries"
             % envv("REBAR_DECODE_CACHE", "512"))
        if busy:
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:%d/metrics" % port)
                if key:
                    req.add_header("Authorization", "Bearer %s" % key)
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    text = resp.read().decode("utf-8", "replace")
                got = {}
                for row in text.splitlines():
                    if row.startswith("rebar_decoder_"):
                        nm, _, val = row.partition(" ")
                        got[nm] = val.strip()
                line(True, "decoder cache (live)",
                     "cached %s, hits %s, misses %s, loaded %s"
                     % (got.get("rebar_decoder_cached", "0"),
                        got.get("rebar_decoder_hits", "0"),
                        got.get("rebar_decoder_misses", "0"),
                        got.get("rebar_decoder_loaded", "0")))
            except Exception as e:
                line(False, "decoder cache (live)", str(e)[:90], warn=True)
    else:
        line(True, "decoder", "off (rules-only)", warn=True)

    try:
        du = shutil.disk_usage(root)
        free_gb = du.free / 1e9
        line(free_gb > 1.0, "disk free", "%.1f GB" % free_gb,
             warn=free_gb <= 1.0)
    except Exception:
        pass

    if c is not None:
        total = 0
        for name in c.tools:
            try:
                total += len(c._load(name))
            except Exception:
                pass
        line(True, "records", "%d across %d tools" % (total, len(c.tools)))
        # journals are capped now, so a workspace that keeps growing is
        # evidence that something writes outside them
        files = glob.glob(os.path.join(ud, "*.jsonl")) + \
            glob.glob(os.path.join(ud, "*.jsonl.1"))
        big = max((os.path.getsize(p) for p in files), default=0)
        line(True, "journals", "%d files, largest %.1f KB"
             % (len(files), big / 1024.0))

    print("\n%s" % ("DOCTOR-OK" if not fails else "DOCTOR-FAIL"))
    return 1 if fails else 0


def cmd_backup(args):
    """A timestamped copy of one user's workspace, with retention."""
    ud = users_dir(args.user)
    if not os.path.isdir(ud):
        print("no workspace at %s" % ud)
        return 1
    dest = backup_dir()
    os.makedirs(dest, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(dest, "rebar-%s-%s.tar.gz" % (args.user, stamp))
    with tarfile.open(path, "w:gz") as tar:
        tar.add(ud, arcname=os.path.join("users", args.user))
    size = os.path.getsize(path) / 1024.0
    print("wrote %s (%.1f KB)" % (path, size))
    have = sorted(glob.glob(os.path.join(dest, "rebar-%s-*.tar.gz" % args.user)))
    for old in have[:-int(args.keep)] if int(args.keep) > 0 else []:
        os.remove(old)
        print("pruned %s" % os.path.basename(old))
    return 0


def cmd_records(args):
    """What the organ currently holds, per tool."""
    c = _engine().ToolCtl(user=args.user, data=data_root())
    total = 0
    for name in sorted(c.tools):
        try:
            n = len(c._load(name))
        except Exception as e:
            print("%-14s unreadable (%s)" % (name, str(e)[:40]))
            continue
        total += n
        print("%-14s %d" % (name, n))
    print("%-14s %d" % ("total", total))
    return 0


def cmd_consolidate(args):
    """The organisation phrasing layer: scan, review, promote, revoke.

    Scanning writes proposals only, and promotion is a separate word, because
    a layer that rewrites itself is a layer nobody audits. Nothing here touches
    weights: the layer is read by the copy gate on the next turn.
    """
    c = _engine().ToolCtl(user=args.user, data=data_root())
    if args.org is not None:
        print(json.dumps({"org": c.set_org(args.org)}, indent=2))
    if args.accept:
        print(json.dumps(c.promote_word(args.accept), indent=2))
        return 0
    if args.revoke:
        print(json.dumps(c.revoke_word(args.revoke), indent=2))
        return 0
    if args.list:
        print(json.dumps(c.org_report(), indent=2))
        return 0
    rep = c.consolidate(journal=args.journal or None,
                        min_users=args.min_users, min_uses=args.min_uses)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_metrics(args):
    """Counts of what the workspace has learned. No request text leaves it."""
    c = _engine().ToolCtl(user=args.user, data=data_root())
    print(json.dumps(c.metrics(), indent=2, sort_keys=True))
    return 0


def _pipeline_ctl(args):
    return _engine().ToolCtl(user=args.user, data=data_root())


def _schedule_arg(raw):
    """A schedule from JSON or a phrase ("every day at 9", "0 9 * * 1-5")."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("{"):
        return json.loads(text)
    import pipeline as pl
    got = pl.parse_schedule(text)
    if got is None:
        raise SystemExit("cannot read schedule %r" % raw)
    return got


def _params_arg(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit("--param needs key=value, got %r" % pair)
        key, raw = pair.split("=", 1)
        try:
            out[key] = json.loads(raw)
        except ValueError:
            out[key] = raw
    return out


def _steps_arg(raw_steps):
    steps = []
    for raw in raw_steps or []:
        try:
            got = json.loads(raw)
        except ValueError:
            if ":" in raw:
                tool, action = raw.split(":", 1)
                got = {"tool": tool.strip(), "action": action.strip()}
            else:
                raise SystemExit("--step needs JSON or tool:action, got %r"
                                 % raw)
        if isinstance(got, str):
            got = {"tool": got}
        if not isinstance(got, dict):
            raise SystemExit("--step must be an object")
        steps.append(got)
    return steps


def cmd_pipeline(args):
    """Create, inspect, preview, run and version pipelines.

    One word per operation, and every answer is the pipeline module's own
    object: the CLI adds no rules, so what it accepts is what the API and the
    MCP surface accept.
    """
    import pipeline as pl
    ctl = _pipeline_ctl(args)
    op = args.pipecmd
    if op == "list":
        out = []
        for name in pl.list_pipelines(ctl):
            try:
                pipe = pl.load_pipeline(ctl, name)
                out.append({"name": name, "version": pipe.get("version"),
                            "steps": len(pipe.get("steps") or []),
                            "schedule": pipe.get("schedule")})
            except Exception as exc:
                out.append({"name": name, "error": str(exc)})
        value = {"pipelines": out}
    elif op == "templates":
        value = {"templates": pl.templates()}
    elif op == "show":
        pipe = pl.load_pipeline(ctl, args.name)
        value = {"pipeline": pipe,
                 "history": pl.pipeline_history(ctl, args.name)}
    elif op == "validate":
        pipe = pl.load_pipeline(ctl, args.name)
        value = pl.preview_pipeline(pipe, ctl=ctl)
    elif op == "preview":
        if args.name:
            pipe = pl.load_pipeline(ctl, args.name)
            value = pl.preview_pipeline(pipe, ctl=ctl)
        else:
            value = pl.create_pipeline(
                ctl, request=args.request,
                steps=_steps_arg(args.step) or None,
                template=args.template,
                params=_params_arg(args.param),
                name=args.name_opt, schedule=_schedule_arg(args.schedule),
                dry_run=True)
    elif op == "create":
        value = pl.create_pipeline(
            ctl, request=args.request,
            steps=_steps_arg(args.step) or None,
            template=args.template,
            params=_params_arg(args.param),
            name=args.name_opt, schedule=_schedule_arg(args.schedule),
            dry_run=args.dry_run)
    elif op == "duplicate":
        value = pl.duplicate_pipeline(ctl, args.name, args.new_name)
    elif op == "delete":
        value = {"deleted": pl.delete_pipeline(ctl, args.name,
                                              hard=args.hard)}
    elif op == "schedule":
        if args.clear:
            value = pl.set_pipeline_schedule(ctl, args.name, None)
        else:
            value = pl.set_pipeline_schedule(
                ctl, args.name, _schedule_arg(args.schedule))
    elif op == "run":
        pipe = pl.load_pipeline(ctl, args.name)
        value = pl.run_pipeline(
            ctl, pipe, approved=True if args.yes else None)
    elif op == "history":
        entries = [e for e in pl.load_journal(ctl)
                   if e.get("pipeline") == args.name]
        value = {"files": pl.pipeline_history(ctl, args.name),
                 "runs": entries[-50:]}
    else:                                   # pragma: no cover - parser covers
        raise SystemExit("unknown pipeline command %r" % op)
    print(json.dumps(value, indent=2, sort_keys=True, default=str))
    return 0 if not (isinstance(value, dict) and value.get("ok") is False) else 1


def _org_ctl(args):
    return _engine().ToolCtl(user=args.user, data=data_root())


def _print(value):
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0 if not (isinstance(value, dict) and value.get("ok") is False) else 1


def cmd_org(args):
    """Organisations and membership, on the same model the API serves.

    Every answer is the tool server's own dict: the CLI has no rules of its
    own, so a role that may not invite is refused here exactly as it is over
    HTTP. ``org accept`` is the join flow (a code), ``org join`` the open one.
    """
    c = _org_ctl(args)
    verb = args.orgcmd
    if verb == "list":
        return _print(c.org_list(all_orgs=bool(args.all)))
    if verb == "create":
        return _print(c.org_create(args.name, slug=args.slug))
    if verb == "show":
        return _print(c.org_get(args.org))
    if verb == "update":
        return _print(c.org_update(args.org, name=args.name,
                                   join_mode=args.join_mode))
    if verb == "delete":
        return _print(c.org_delete(args.org))
    if verb == "members":
        return _print(c.org_members(args.org))
    if verb == "add-member":
        return _print(c.org_member_add(args.org, args.member,
                                       role=args.role))
    if verb == "set-role":
        return _print(c.org_member_set_role(args.org, args.member,
                                            args.role))
    if verb == "remove-member":
        return _print(c.org_member_remove(args.org, args.member))
    if verb == "leave":
        return _print(c.org_leave(args.org))
    if verb == "invite":
        return _print(c.org_invite_create(
            args.org, role=args.role, email=args.email,
            expires_days=args.expires_days, max_uses=args.max_uses))
    if verb == "invites":
        return _print(c.org_invites(args.org))
    if verb == "revoke":
        return _print(c.org_invite_revoke(args.org, args.invite))
    if verb == "accept":
        return _print(c.org_invite_accept(args.code))
    if verb == "join":
        return _print(c.org_join(args.org, code=args.code))
    if verb == "settings":
        return _print(c.org_settings(args.org))
    if verb == "set-settings":
        patch = json.loads(args.json) if args.json else {}
        if args.cap:
            caps = dict(patch.get("caps") or {})
            for part in args.cap:
                if "=" not in part:
                    raise SystemExit("--cap needs name=value, got %r" % part)
                name, value = part.split("=", 1)
                caps[name.strip()] = value.strip()
            patch["caps"] = caps
        return _print(c.org_settings_set(args.org, patch))
    if verb == "audit":
        return _print(c.org_audit(args.org, limit=args.limit))
    if verb == "activity":
        return _print(c.org_activity(args.org, limit=args.limit))
    if verb == "quota":
        return _print(c.org_quota(args.org))
    if verb == "secret":
        if args.secretcmd == "list":
            return _print(c.org_secrets(args.org))
        if args.secretcmd == "delete":
            return _print(c.org_secret_delete(args.org, args.name))
        value = args.value
        if value is None:
            value = sys.stdin.readline().rstrip("\n")
        return _print(c.org_secret_set(args.org, args.name, value))
    raise SystemExit("unknown org command %r" % verb)


def cmd_server(args):
    """Deployment profile, server identity and discovery document.

    ``show`` prints what a remote client would see plus the operator-only
    warnings; ``init`` writes the identity file server mode uses; ``migrate``
    upgrades an older identity document (a dry run unless --apply).
    """
    import server_mode

    root = data_root()
    verb = args.servercmd
    if verb == "show":
        return _print({
            "mode": server_mode.mode(),
            "identity": server_mode.identity(root),
            "join_policy": server_mode.join_policy(),
            "allowed_origins": server_mode.allowed_origins(),
            "limits": server_mode.limits(),
            "warnings": server_mode.warnings(root),
            "metadata": server_mode.metadata(root),
        })
    if verb == "init":
        return _print(server_mode.ensure_identity(root, name=args.name))
    if verb == "migrate":
        return _print(server_mode.migrate(root, apply=bool(args.apply)))
    raise SystemExit("unknown server command %r" % verb)


def cmd_user(args):
    """The caller's own account profile and onboarding."""
    c = _org_ctl(args)
    if args.usercmd == "profile":
        if args.set:
            fields = {}
            allowed = {"display_name", "email", "locale", "timezone",
                       "onboarded"}
            for part in args.set:
                if "=" not in part:
                    raise SystemExit("--set needs name=value, got %r" % part)
                name, value = part.split("=", 1)
                if name.strip() not in allowed:
                    raise SystemExit("unknown profile field %r (one of %s)"
                                     % (name.strip(),
                                        ", ".join(sorted(allowed))))
                fields[name.strip()] = value.strip()
            return _print(c.profile_set(**fields))
        return _print(c.profile())
    if args.usercmd == "onboarding":
        return _print(c.onboarding())
    if args.usercmd == "onboard":
        return _print(c.onboarding_step(args.step, args.value))
    raise SystemExit("unknown user command %r" % args.usercmd)


def cmd_check(args):
    """Score the configured decoder at the moments your journal recorded.

    The engine replays every moment in a throwaway copy of the workspace, so a
    check never writes to the records it is judging. The candidate and the
    recorded proposal are replayed the same way, which makes this a comparison
    between two decisions of the same engine rather than between two pieces of
    prose. The replay is handed no Python callable: the engine on the other
    side of the MCP wire runs it, because a function cannot cross that wire.
    """
    # The journal is resolved BEFORE the env is cleared: its documented
    # default is REBAR_CAPTURE, and popping it first turned "no --journal"
    # into an empty path, so the check always found zero moments.
    journal = args.journal or os.environ.get("REBAR_CAPTURE") or ""
    os.environ.pop("REBAR_CAPTURE", None)  # scoring is not a capture turn
    root = data_root()
    c = _engine().ToolCtl(user=args.user, data=root)
    moments = c.moment_set(journal=journal or None,
                           limit=args.limit, per_text=args.per_text)
    if not moments:
        print(json.dumps({"decision": "refuse", "measured": 0,
                          "wins": 0, "losses": 0,
                          "reason": "no measurable moments in the journal",
                          "hint": "set REBAR_CAPTURE so turns are journalled"},
                         indent=2))
        return 0
    rep = c.moment_score(moments)
    rep["moments"] = len(moments)
    rep["decoder"] = os.environ.get("REBAR_INTENT_CKPT") or "default"
    if not os.environ.get("REBAR_DECODER"):
        rep["note"] = ("REBAR_DECODER is not set, so the candidate is the "
                       "rules path alone")
    print(json.dumps(rep, indent=2))
    return 0


def cmd_serve(args):
    from api_runtime import main
    main()
    return 0


def cmd_bench(args):
    import bench_load
    argv = ["--turns", str(args.turns), "--concurrency", str(args.concurrency)]
    if args.p95:
        argv += ["--p95", str(args.p95)]
    if args.key:
        argv += ["--key", args.key]
    if args.url:
        argv += ["--url", args.url]
    return bench_load.main(argv)


def cmd_image(args):
    """Read one attached image through the opt-in image organ.

    The organ lives in the top-level `organ` package, which this deployment
    script only sees once the repository root is on the path. It stays off
    unless REBAR_IMAGE_ORGAN is set; the subcommand is the CLI entry, not a
    second opt-in.
    """
    sys.path.insert(0, os.path.dirname(HERE))
    from organ import image_organ
    argv = ["--image", args.image]
    if args.text:
        argv += ["--text", args.text]
    if args.labels:
        argv += ["--labels", args.labels]
    if args.topk is not None:
        argv += ["--topk", str(args.topk)]
    if args.min_conf is not None:
        argv += ["--min-conf", str(args.min_conf)]
    if args.min_margin is not None:
        argv += ["--min-margin", str(args.min_margin)]
    if args.json:
        argv.append("--json")
    if args.require:
        argv.append("--require")
    return image_organ.main(argv)


def build_parser():
    """The one parser, so help, docs and tests read the same surface.

    gen_docs.py renders the command reference from this object instead of from
    a written list, which is the only way the page can be wrong in the same
    direction as the code.
    """
    ap = argparse.ArgumentParser(prog="rebar")
    ap.add_argument("--user", default=os.environ.get("REBAR_CHAT_USER", "default"),
                    help="workspace to act on, one per person")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="check everything that stops a start")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("backup", help="timestamped copy of a workspace")
    p.add_argument("--keep", default="7")
    p.set_defaults(fn=cmd_backup)

    p = sub.add_parser("records", help="counts per tool")
    p.set_defaults(fn=cmd_records)

    p = sub.add_parser("consolidate",
                       help="the organisation phrasing layer")
    p.add_argument("--org", default=None,
                   help="bind this workspace to an org (empty string clears)")
    p.add_argument("--scan", action="store_true",
                   help="count candidates from the journal (the default)")
    p.add_argument("--list", action="store_true", help="show the layer")
    p.add_argument("--accept", default="", help="promote a pending word")
    p.add_argument("--revoke", default="",
                   help="remove a word from the layer")
    p.add_argument("--journal", default="",
                   help="journal path, defaults to REBAR_CAPTURE")
    p.add_argument("--min-users", dest="min_users", default=None, type=int)
    p.add_argument("--min-uses", dest="min_uses", default=None, type=int)
    p.set_defaults(fn=cmd_consolidate)

    p = sub.add_parser("check", help="score the decoder at your own moments")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--per-text", dest="per_text", type=int, default=None)
    p.add_argument("--journal", default="",
                   help="journal path, defaults to REBAR_CAPTURE")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("metrics", help="counts of what has been learned")
    p.set_defaults(fn=cmd_metrics)

    p = sub.add_parser("serve", help="run the API in the foreground")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("server",
                       help="deployment profile, identity and discovery")
    server = p.add_subparsers(dest="servercmd", required=True)
    q = server.add_parser("show", help="profile, metadata and warnings")
    q.set_defaults(fn=cmd_server)
    q = server.add_parser("init", help="write the server identity file")
    q.add_argument("--name", default=None)
    q.set_defaults(fn=cmd_server)
    q = server.add_parser("migrate", help="upgrade an older identity document")
    q.add_argument("--apply", action="store_true",
                   help="write the migration (default: dry run)")
    q.set_defaults(fn=cmd_server)

    p = sub.add_parser("org", help="organisations, members, invites, settings")
    org = p.add_subparsers(dest="orgcmd", required=True)
    q = org.add_parser("list", help="organisations you belong to")
    q.add_argument("--all", action="store_true",
                   help="every organisation (installation admin)")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("create", help="create one; you become its owner")
    q.add_argument("name")
    q.add_argument("--slug", default=None)
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("show", help="one organisation")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("update", help="rename or change the join mode")
    q.add_argument("org")
    q.add_argument("--name", default=None)
    q.add_argument("--join-mode", dest="join_mode", default=None,
                   choices=["invite", "open", "closed"])
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("delete", help="soft-delete (owner)")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("members", help="members and roles")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("add-member", help="add an existing person (admin)")
    q.add_argument("org")
    q.add_argument("member")
    q.add_argument("--role", default="member",
                   choices=["viewer", "member", "admin"])
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("set-role", help="change a role (admin; owner to transfer)")
    q.add_argument("org")
    q.add_argument("member")
    q.add_argument("role", choices=["viewer", "member", "admin", "owner"])
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("remove-member", help="remove somebody (admin)")
    q.add_argument("org")
    q.add_argument("member")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("leave", help="leave an organisation")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("invite", help="mint an invite code (admin)")
    q.add_argument("org")
    q.add_argument("--role", default="member",
                   choices=["viewer", "member", "admin"])
    q.add_argument("--email", default=None)
    q.add_argument("--expires-days", dest="expires_days", type=int, default=7)
    q.add_argument("--max-uses", dest="max_uses", type=int, default=1)
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("invites", help="invites of one organisation (admin)")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("revoke", help="revoke an invite (admin)")
    q.add_argument("org")
    q.add_argument("invite")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("accept", help="redeem an invite code")
    q.add_argument("code")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("join", help="join an open organisation")
    q.add_argument("org")
    q.add_argument("--code", default=None)
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("settings", help="join mode, defaults, caps, quota")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("set-settings", help="change settings (admin)")
    q.add_argument("org")
    q.add_argument("--json", default=None, help="a settings object")
    q.add_argument("--cap", action="append", default=[],
                   help="a harness cap as name=value (repeatable)")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("audit", help="the organisation's audit trail (admin)")
    q.add_argument("org")
    q.add_argument("--limit", type=int, default=50)
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("activity", help="recent activity (members)")
    q.add_argument("org")
    q.add_argument("--limit", type=int, default=50)
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("quota", help="turn and member limits and their use")
    q.add_argument("org")
    q.set_defaults(fn=cmd_org)
    q = org.add_parser("secret", help="organisation secrets (admin)")
    secret = q.add_subparsers(dest="secretcmd", required=True)
    r = secret.add_parser("list", help="names only; values are write-only")
    r.add_argument("org")
    r.set_defaults(fn=cmd_org)
    r = secret.add_parser("set", help="set one (reads stdin without --value)")
    r.add_argument("org")
    r.add_argument("name")
    r.add_argument("--value", default=None)
    r.set_defaults(fn=cmd_org)
    r = secret.add_parser("delete", help="remove one")
    r.add_argument("org")
    r.add_argument("name")
    r.set_defaults(fn=cmd_org)

    p = sub.add_parser("pipeline",
                       help="create, preview, run and version pipelines")
    pp = p.add_subparsers(dest="pipecmd", required=True)
    q = pp.add_parser("list", help="saved pipelines with step counts")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("templates", help="reusable pipeline recipes")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("show", help="one pipeline and its saved versions")
    q.add_argument("name")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("validate", help="validate one saved pipeline")
    q.add_argument("name")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("preview", help="validate and summarise without running")
    q.add_argument("name", nargs="?")
    q.add_argument("--request", default=None,
                   help="a plain-language request to compose")
    q.add_argument("--template", default=None)
    q.add_argument("--param", action="append", default=[],
                   help="template parameter as key=value (repeatable)")
    q.add_argument("--step", action="append", default=[],
                   help="a step as JSON or tool:action (repeatable)")
    q.add_argument("--schedule", default=None)
    q.add_argument("--name", dest="name_opt", default=None)
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("create", help="create (and save) from a request, "
                                    "template or steps")
    q.add_argument("--request", default=None)
    q.add_argument("--template", default=None)
    q.add_argument("--param", action="append", default=[])
    q.add_argument("--step", action="append", default=[])
    q.add_argument("--schedule", default=None)
    q.add_argument("--name", dest="name_opt", default=None)
    q.add_argument("--dry-run", action="store_true")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("duplicate", help="copy a pipeline under a new name")
    q.add_argument("name")
    q.add_argument("new_name", nargs="?")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("delete", help="delete a pipeline (history is kept)")
    q.add_argument("name")
    q.add_argument("--hard", action="store_true",
                   help="also drop the saved history")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("schedule", help="set or clear a pipeline's schedule")
    q.add_argument("name")
    q.add_argument("schedule", nargs="?")
    q.add_argument("--clear", action="store_true")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("run", help="run one pipeline now")
    q.add_argument("name")
    q.add_argument("--yes", action="store_true",
                   help="approve steps that require confirmation")
    q.set_defaults(fn=cmd_pipeline)
    q = pp.add_parser("history", help="saved versions and recorded runs")
    q.add_argument("name")
    q.set_defaults(fn=cmd_pipeline)

    p = sub.add_parser("user", help="your profile and onboarding")
    user = p.add_subparsers(dest="usercmd", required=True)
    q = user.add_parser("profile", help="show or update your profile")
    q.add_argument("--set", action="append", default=[],
                   help="field=value (display_name, email, locale, timezone)")
    q.set_defaults(fn=cmd_user)
    q = user.add_parser("onboarding", help="what is still missing")
    q.set_defaults(fn=cmd_user)
    q = user.add_parser("onboard", help="answer one onboarding step")
    q.add_argument("step", choices=["profile", "org", "scope"])
    q.add_argument("--value", default=None)
    q.set_defaults(fn=cmd_user)

    p = sub.add_parser("bench", help="load the running API")
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--p95", type=float, default=0.0)
    p.add_argument("--key", default=os.environ.get("REBAR_API_KEY", ""))
    p.add_argument("--url", default="")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("image", help="read an attached image into a canonical command")
    p.add_argument("image", help="image file to read")
    p.add_argument("--text", default="",
                   help="source text the verifier may copy slot values from")
    p.add_argument("--labels", default=None, help="label registry JSON")
    p.add_argument("--topk", type=int, default=None)
    p.add_argument("--min-conf", dest="min_conf", type=float, default=None)
    p.add_argument("--min-margin", dest="min_margin", type=float, default=None)
    p.add_argument("--json", action="store_true", help="print the full result")
    p.add_argument("--require", action="store_true",
                   help="exit 1 when the organ does not return a command")
    p.set_defaults(fn=cmd_image)

    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
