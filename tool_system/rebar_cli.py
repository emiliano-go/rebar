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
import tempfile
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


def cmd_check(args):
    """Score the configured decoder at the moments your journal recorded.

    Every replay runs in a throwaway copy of the workspace, so a check never
    writes to the records it is judging. The candidate and the recorded
    proposal are replayed the same way, which makes this a comparison between
    two decisions of the same engine rather than between two pieces of prose.
    """
    os.environ.pop("REBAR_CAPTURE", None)
    c = _engine().ToolCtl(user=args.user, data=data_root())
    moments = c.moment_set(journal=args.journal or None,
                           limit=args.limit, per_text=args.per_text)
    if not moments:
        print(json.dumps({"decision": "refuse", "measured": 0,
                          "wins": 0, "losses": 0,
                          "reason": "no measurable moments in the journal",
                          "hint": "set REBAR_CAPTURE so turns are journalled"},
                         indent=2))
        return 0
    seed = c.root
    run = tempfile.mkdtemp(prefix="rebar_check_")

    def fresh():
        if os.path.isdir(run):
            shutil.rmtree(run)
        os.makedirs(run)
        for sub in ("users", "orgs"):
            src = os.path.join(seed, sub)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(run, sub))

    def replay(text):
        fresh()
        try:
            cc = _engine().ToolCtl(user=args.user, data=run)
            return cc.decision_key(cc.handle(text))
        except Exception as e:
            return ("error", type(e).__name__)

    rep = c.moment_score(moments, replay)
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

    p = sub.add_parser("bench", help="load the running API")
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--p95", type=float, default=0.0)
    p.add_argument("--key", default=os.environ.get("REBAR_API_KEY", ""))
    p.add_argument("--url", default="")
    p.set_defaults(fn=cmd_bench)

    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
