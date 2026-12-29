"""Server bootstrap for rebar_api: tick loop, server class, warmup, main.

Split out so rebar_api.py (<1k lines) holds the HTTP surface; the
bootstrap imports the handler and helpers back from rebar_api at call
time to avoid a cycle at import.
"""
from core_py.loud import fell_back as _fell_back
import os
import signal
from http.server import ThreadingHTTPServer
import sys
import threading
import time

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None


def _get_api():
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "Handler"):
        return main_mod
    import rebar_api
    return rebar_api


_api = _get_api()


# How the tick bounds itself. Every one is an operator knob because the right
# value depends on the deployment: a laptop with one workspace and a server
# with hundreds need different rounds.
_TICK_DEFAULT_INTERVAL = 60.0  # seconds between rounds
_TICK_DEFAULT_BUDGET = 30.0    # seconds one user may hold a round
_TICK_DEFAULT_DRAIN = 30.0     # seconds a stopping loop waits for running ticks
_TICK_DEFAULT_STUCK = 60.0     # age at which a running tick is called stuck
_TICK_DEFAULT_LOG_EVERY = 60.0  # repeat interval for the same status line

# Locks a tick can park on with no timeout of its own. Probing them
# non-blocking before dispatch is how the round avoids that park.
_TICK_LOCK_FILES = (".turn.lock", ".tick.lock", ".pipeline_run.lock")


def _env_seconds(name, default):
    try:
        value = float(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return default
    return max(0.05, value)


def _env_flag(name, default):
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _data_root():
    """The directory that holds users/ and orgs/, as ToolCtl resolves it."""
    root = os.environ.get("REBAR_DATA_ROOT")
    if root:
        return root
    root = os.environ.get("REBAR_TOOL_DATA")
    if root:
        return root
    from rebartools import tool_ctl as _tc
    return _tc.DATA


def _leader_enabled():
    """REBAR_TICK_LEADER=1 (default) elects one ticker per data root."""
    return _env_flag("REBAR_TICK_LEADER", True)


def _make_leader():
    """The LeaderLock for this data root, or None when election is off."""
    if not _leader_enabled():
        return None
    from leader import LeaderLock
    return LeaderLock(_data_root())


def _workspace_dir(user):
    """The directory a workspace's tick state lives in now.

    A person is users/<uid>. An organisation is the tenant orgs/<org>/data
    when it exists, and the legacy users/org-<org> tree during the dual-read
    window or after a rollback.
    """
    from core_py import tenant_store
    root = _data_root()
    org = tenant_store.org_of_workspace(user)
    if not org:
        return os.path.join(root, "users", user)
    tenant = tenant_store.tenant_data_dir(root, org)
    if os.path.isdir(tenant):
        return tenant
    return tenant_store.legacy_workspace_dir(root, org)


def _discover_users():
    """Workspace ids from the data root's users/ and orgs/ directories.

    The directories are the registry: ToolCtl provisions users/<uid>/ on
    first use and an organisation's tenant under orgs/<org>/data, so every
    workspace that has ever been touched has an entry in one of them. A
    missing or unreadable directory is no users, not a crash - the tick also
    always includes CHAT_USER.
    """
    from core_py import tenant_store
    root = _data_root()
    users_dir = os.path.join(root, "users")
    try:
        names = os.listdir(users_dir)
    except OSError:
        names = []
    found = {n for n in names
             if not n.startswith(".")
             and os.path.isdir(os.path.join(users_dir, n))}
    orgs_dir = os.path.join(root, "orgs")
    try:
        org_names = os.listdir(orgs_dir)
    except OSError:
        org_names = []
    for name in org_names:
        if tenant_store.valid_org(name) and os.path.isdir(
                os.path.join(orgs_dir, name, "data")):
            found.add("org-" + name)
    return sorted(found)


def _tick_users():
    """Which workspaces this loop is allowed to tick.

    REBAR_TICK_USERS bounds the fan-out so an operator can keep a big data
    root from making every round unbounded:
      all   (default) every discovered user, plus CHAT_USER
      chat  only CHAT_USER
      list  the comma separated names in REBAR_TICK_USER_LIST
      other treated as the comma separated list itself
    Explicit names are intersected with the discovered users (CHAT_USER is
    always known), so a typo cannot make a tick create a workspace.
    """
    raw = (os.environ.get("REBAR_TICK_USERS") or "all").strip()
    mode = raw.lower()
    chat = _api.CHAT_USER
    known = set(_discover_users())
    known.add(chat)
    if mode == "all":
        return sorted(known)
    if mode == "chat":
        return [chat]
    if mode == "list":
        raw = os.environ.get("REBAR_TICK_USER_LIST") or ""
    wanted = [u.strip() for u in raw.split(",") if u.strip()]
    return [u for u in wanted if u in known]


def _log_tick(summary):
    """One line per workspace per round: the outcome, not just the failure."""
    errs = summary.get("errors") or ()
    sys.stderr.write(
        "tick user=%s jobs=%d proactive=%d ms=%d%s\n"
        % (summary.get("user"), summary.get("jobs", 0),
           summary.get("actions", 0), summary.get("ms", 0),
           " errors=" + "; ".join(errs) if errs else ""))


def _lock_free(path):
    """True if nothing holds an flock on path; never creates the file.

    A missing file cannot be locked, so it is free by definition - and
    probing must not create it, or a skipped user would leave lock files
    behind that a later probe then has to open.
    """
    if fcntl is None or not os.path.exists(path):
        return True
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return True
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return True
    finally:
        os.close(fd)


def _held_lock(user):
    """The first tick-path lock someone else holds for user, or None."""
    base = _workspace_dir(user)
    for name in _TICK_LOCK_FILES:
        if not _lock_free(os.path.join(base, name)):
            return name
    return None


def _tick_user(user):
    """One workspace's due standing jobs and proactive pass.

    A failure is contained here, per stage, so the caller's worker thread
    always ends with a summary: a bad archive in one workspace must be a
    log line and the other workspaces' ticks, never the end of the loop.
    """
    t0 = time.monotonic()
    summary = {"user": user, "jobs": 0, "actions": 0, "errors": []}
    try:
        c = _api.ctl(user)
    except Exception as e:
        # One controller per user is the unit of work: without it neither
        # stage can run, but the round still has to hear about it and move on.
        _fell_back()
        summary["errors"].append("ctl %s: %s" % (type(e).__name__, e))
        summary["ms"] = int((time.monotonic() - t0) * 1000)
        return summary
    try:
        runs = c.run_due_jobs()
    except Exception as e:
        _fell_back()
        summary["errors"].append("jobs %s: %s" % (type(e).__name__, e))
        runs = {}
    for r in runs.get("runs", []) if isinstance(runs, dict) else []:
        summary["jobs"] += 1
        sys.stderr.write("job tick user=%s %s %s -> %s\n"
                         % (user, r.get("job"), r.get("kind"),
                            r.get("status")))
    if isinstance(runs, dict) and runs.get("runs"):
        try:
            import proactive as _proactive
            _proactive.record_job_runs(c, runs)
        except Exception as e:
            summary["errors"].append("record %s: %s" % (type(e).__name__, e))
    try:
        import proactive as _proactive
        import api_memory_review
        if api_memory_review.enabled():
            api_memory_review.review_user(c.data, user)
        result = _proactive.tick(c)
        for action in result.get("actions", []):
            summary["actions"] += 1
            sys.stderr.write(
                "proactive tick user=%s %s %s -> %s\n"
                % (user, action.get("id"), action.get("action"),
                   action.get("status") or action.get("valid")))
    except Exception as e:
        _fell_back()
        summary["errors"].append("proactive %s: %s" % (type(e).__name__, e))
    summary["ms"] = int((time.monotonic() - t0) * 1000)
    return summary


def _tick_worker(user, inflight, lock):
    """Run one user's tick in its own thread and always report it."""
    try:
        _log_tick(_tick_user(user))
    except BaseException as e:  # noqa: BLE001 - a worker must report, not vanish
        sys.stderr.write("tick user=%s failed: %s: %s\n"
                         % (user, type(e).__name__, e))
    finally:
        with lock:
            entry = inflight.get(user)
            if entry is not None and entry["thread"] is threading.current_thread():
                del inflight[user]


def _join_budget(thread, budget, stop):
    """Wait up to budget for a tick, but hand over early when stopping.

    Returns done, timeout or draining. A timeout never kills the thread -
    Python cannot - it only stops the round waiting for it, and the loop
    skips that user while it is still in flight.
    """
    deadline = time.monotonic() + budget
    while thread.is_alive():
        if stop.is_set():
            return "draining"
        left = deadline - time.monotonic()
        if left <= 0:
            return "timeout"
        thread.join(min(0.1, left))
    return "done"


def _log_stuck(inflight, lock, warn_after, repeat=_TICK_DEFAULT_LOG_EVERY,
               now=None):
    """Report ticks that outlived warn_after with their age; return them.

    A tick blocked in a C call or an flock cannot be killed, so the honest
    bound is visibility: the operator sees which workspace is stuck and for
    how long, and the round keeps ticking the others. Repeats are throttled
    so a long block is one line per workspace per repeat interval, not one
    per round.
    """
    now = time.monotonic() if now is None else now
    stuck = []
    with lock:
        live = [(user, entry, now - entry["started"])
                for user, entry in inflight.items()
                if entry["thread"].is_alive()]
        for user, entry, age in sorted(live, key=lambda item: -item[2]):
            if age < warn_after or now - entry.get("logged", 0.0) < repeat:
                continue
            entry["logged"] = now
            stuck.append((user, age, entry["thread"].name))
    for user, age, name in stuck:
        sys.stderr.write("tick user=%s stuck age=%ds thread=%s\n"
                         % (user, int(age), name))
    return [(user, age) for user, age, _ in stuck]


def _tick_round(inflight, lock, cursor, stop, budget):
    """Tick every allowed user once, starting at cursor; (next, outcomes).

    Starting at a rotating cursor is the fairness rule: when a round can
    outlast its interval, whoever is always first would be the only one that
    runs, so the first slot moves one user each round.
    """
    users = _tick_users()
    n = len(users)
    if not n:
        return 0, []
    start = cursor % n
    outcomes = []
    for user in users[start:] + users[:start]:
        if stop.is_set():
            outcomes.append((user, "stopped"))
            continue
        with lock:
            busy = user in inflight
        if busy:
            outcomes.append((user, "busy"))
            continue
        held = _held_lock(user)
        if held:
            # The flock behind it has no timeout: dispatching would park this
            # thread until the holder finishes, possibly forever. Skipping is
            # the only bound available without changing the lock's owner.
            outcomes.append((user, "locked:%s" % held))
            continue
        thread = threading.Thread(target=_tick_worker,
                                  args=(user, inflight, lock),
                                  name="rebar-tick-%s" % user, daemon=True)
        with lock:
            inflight[user] = {"thread": thread, "started": time.monotonic(),
                              "logged": 0.0}
        thread.start()
        outcomes.append((user, _join_budget(thread, budget, stop)))
    return (start + 1) % n, outcomes


def _tick_drain(inflight, lock, grace):
    """Wait up to grace; (how many are left, [(user, age)] abandoned)."""
    deadline = time.monotonic() + grace
    while True:
        now = time.monotonic()
        with lock:
            live = [(user, entry["thread"], now - entry["started"])
                    for user, entry in inflight.items()
                    if entry["thread"].is_alive()]
        if not live:
            return 0, []
        left = deadline - now
        if left <= 0:
            return len(live), [(user, age) for user, _, age in live]
        for _, thread, _ in live:
            thread.join(min(left, max(0.0, deadline - time.monotonic())))


def _drain_report(pending, left, abandoned):
    """The drain line plus one line per workspace left behind."""
    shown = ",".join("%s(%ds)" % (user, int(age))
                     for user, age in abandoned) or "-"
    sys.stderr.write("tick drain inflight=%d left=%d abandoned=%s\n"
                     % (pending, left, shown))
    for user, age in abandoned:
        sys.stderr.write("tick user=%s abandoned age=%ds\n"
                         % (user, int(age)))


def _tick_loop(stop=None):
    """Every workspace's standing jobs and proactive pass, until stopped.

    The wait is an Event, not a sleep, so SIGTERM wakes the loop instead of
    waiting out the interval. On stop no new user starts, ticks already
    running are given REBAR_TICK_DRAIN seconds to finish, and a tick still
    running after that is reported and left to process exit (the threads are
    daemons) rather than killed.

    One process per data root ticks: the leader holds leader.lock for the
    loop's lifetime, a follower retries once a round and takes over when the
    leader exits, and REBAR_TICK_LEADER=0 disables the election.
    """
    stop = stop or threading.Event()
    lock = threading.Lock()
    inflight = {}
    cursor = 0
    interval = _env_seconds("REBAR_TICK_SECONDS", _TICK_DEFAULT_INTERVAL)
    budget = _env_seconds("REBAR_TICK_BUDGET", _TICK_DEFAULT_BUDGET)
    grace = _env_seconds("REBAR_TICK_DRAIN", _TICK_DEFAULT_DRAIN)
    warn = _env_seconds("REBAR_TICK_STUCK", _TICK_DEFAULT_STUCK)
    repeat = _env_seconds("REBAR_TICK_STUCK_LOG", _TICK_DEFAULT_LOG_EVERY)
    log_every = _env_seconds("REBAR_TICK_LOG_EVERY", _TICK_DEFAULT_LOG_EVERY)
    leader = _make_leader()
    role = None
    last_log = {}
    try:
        while not stop.wait(interval):
            if leader is not None and not leader.held and not leader.acquire():
                if role != "follower":
                    role = "follower"
                    sys.stderr.write(
                        "tick role=follower leader=%s path=%s\n"
                        % (leader.owner() or "?", leader.path))
                continue
            if leader is not None and role != "leader":
                role = "leader"
                sys.stderr.write("tick role=leader pid=%d path=%s\n"
                                 % (os.getpid(), leader.path))
            try:
                cursor, outcomes = _tick_round(inflight, lock, cursor, stop,
                                               budget)
            except Exception as e:
                sys.stderr.write("tick round failed: %s: %s\n"
                                 % (type(e).__name__, e))
                continue
            now = time.monotonic()
            for user, status in outcomes:
                if status == "done":
                    continue
                key = (user, status)
                if now - last_log.get(key, 0.0) >= log_every:
                    last_log[key] = now
                    sys.stderr.write("tick user=%s %s\n" % (user, status))
            _log_stuck(inflight, lock, warn, repeat)
    finally:
        if leader is not None:
            leader.release()
        with lock:
            pending = len(inflight)
        left, abandoned = _tick_drain(inflight, lock, grace)
        _drain_report(pending, left, abandoned)
        sys.stderr.write("tick stopped\n")


class Server(ThreadingHTTPServer):
    """The listen backlog has to be a class attribute.

    socketserver binds and calls listen() inside __init__, so setting
    request_queue_size on the instance afterwards is inert: with the default 64
    and 100 concurrent clients the kernel resets the overflow, and the caller
    sees "connection reset by peer" with no answer at all, which is the worst
    failure shape available. 256 accepts a burst; the turn lock is what bounds
    the actual work.
    """

    request_queue_size = 256
    daemon_threads = True

    def handle_error(self, request, client_address):
        """A client that disconnects is not a server error.

        socketserver prints a full traceback for every reset connection, so a
        browser tab closed mid-answer looked like a crash in the log. The
        request thread is already gone; there is nothing to repair.
        """
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError)):
            host = (client_address[0] if isinstance(client_address, tuple)
                    else client_address) or "-"
            sys.stderr.write("rebar-api client %s went away: %s\n"
                             % (host, type(exc).__name__))
            return
        return super().handle_error(request, client_address)


def missing_models() -> list:
    """Every file the document, memory and web readers load, that is not on disk."""
    from model.rust_encoder import LIBRARY, MODELS, ONNX_ROOT
    VERIFIER = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded.choose', 'VERIFIER')
    ENABLED = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded.concept', 'ENABLED')
    MEANING = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounded.concept', 'MODELS')
    web_passage_reranker = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'web_passage_reranker')

    folders = [MODELS / "reader", MODELS / "ranker", VERIFIER, *(MEANING[n]() for n in ENABLED)]
    if os.environ.get("REBAR_WEB_FIND_CE", "1") != "0":
        folders.append(MODELS / web_passage_reranker.MODEL_NAME)
    wanted = [LIBRARY]
    for folder in folders:
        wanted += [folder / "tokenizer.json", ONNX_ROOT / folder.name / "model.onnx"]
    return [p for p in wanted if not p.is_file()]


def warm_models() -> None:
    """Load the models before the port opens (REBAR_WARM=0: on first use instead). A model
    that cannot load stops the start."""
    if os.environ.get("REBAR_WARM", "1") == "0":
        return
    import api_graph_assistant
    import api_graph_reason
    from organ.graph import assistant_turn

    if api_graph_assistant.enabled():
        assistant_turn.classify("warm")
    if api_graph_reason.enabled():
        api_graph_reason.head()
    _api.ctl().warm_models()


def main():
    import server_mode

    # Resolve the deployment profile before the socket exists: an invalid
    # mode, an unwritable identity directory or a public bind with no
    # authentication is a startup error, not a half-open server.
    try:
        identity = server_mode.ensure_identity()
    except (server_mode.ServerConfigError, OSError) as exc:
        sys.stderr.write("rebar-api: %s\n" % exc)
        raise SystemExit(2)
    host = server_mode.bind_host()
    problem = server_mode.exposure_problem(host)
    if problem:
        sys.stderr.write("rebar-api: %s\n" % problem)
        raise SystemExit(2)
    import api_graph_assistant
    from organ.graph.assistant_turn import FOLDER as intent_model
    if api_graph_assistant.enabled() and not (intent_model / "model.safetensors").is_file():
        sys.stderr.write("rebar-api: missing %s (export it: python -m scripts.export_assistant_intent_rust, "
                         "or set REBAR_GRAPH_ASSISTANT=0)\n" % intent_model)
        raise SystemExit(2)
    import api_input_shadow
    import api_input_act
    if (api_input_shadow.enabled() or api_input_act.enabled()) and api_input_shadow.missing():
        sys.stderr.write("rebar-api: %s\n" % api_input_shadow.missing())
        raise SystemExit(2)
    absent = missing_models()
    if absent:      # or every turn that needs one fails after the port is open
        sys.stderr.write("rebar-api: missing model files:\n  %s\n" % "\n  ".join(map(str, absent)))
        raise SystemExit(2)
    warm_models()
    stop = threading.Event()
    ticker = None
    if os.environ.get("REBAR_TICK", "1") == "1":
        ticker = threading.Thread(target=_tick_loop, args=(stop,),
                                  name="rebar-tick", daemon=True)
        ticker.start()
    srv = Server((host, _api.PORT), _api.Handler)
    try:
        from rebartools import mcp_client as _mcp_warm
        _mcp_warm.client().prewarm()
    except Exception as exc:
        sys.stderr.write("rebar-api: could not start tool server: %s\n" % exc)
        raise SystemExit(2)

    def _drain(signum, frame):
        """Stop accepting, let running turns finish, exit non-zero never.

        shutdown() blocks until serve_forever returns, so it cannot run on
        the thread that is serving; the helper thread is what makes a
        systemd restart clean instead of a truncated turn.
        """
        stop.set()
        _api.rebar_ops.log(event="drain", signal=int(signum),
                      inflight=_api._INFLIGHT[0])
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _drain)
        except Exception:
            _fell_back()
            pass
    _api.rebar_ops.log(event="serve", model=_api.MODEL_ID, port=_api.PORT, user=_api.CHAT_USER,
                  max_body=_api.MAX_BODY, rate_per_min=_api.RATE_PER_MIN)
    sys.stderr.write(
        "rebar-api serving model %s on %s:%d (mode %s, server %s, user %s, "
        "totem %s)\n"
        % (_api.MODEL_ID, host, _api.PORT, server_mode.mode(),
           identity.get("id"), _api.CHAT_USER,
           os.environ.get("REBAR_TOTEM")))
    try:
        srv.serve_forever()
    finally:
        stop.set()
        if ticker is not None:
            # The tick drains its own in-flight users first; this join is what
            # keeps the process alive until that bounded drain is over.
            ticker.join(_env_seconds("REBAR_TICK_DRAIN", _TICK_DEFAULT_DRAIN)
                        + 1)
        srv.server_close()
        _api.rebar_ops.log(event="stopped")


if __name__ == "__main__":
    main()
