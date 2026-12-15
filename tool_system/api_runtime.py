"""Server bootstrap for rebar_api: tick loop, server class, warmup, main.

Split out so rebar_api.py (<1k lines) holds the HTTP surface; the
bootstrap imports the handler and helpers back from rebar_api at call
time to avoid a cycle at import.
"""
import os
import signal
from http.server import ThreadingHTTPServer
import sys
import threading
import time

def _get_api():
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "Handler"):
        return main_mod
    import rebar_api
    return rebar_api


_api = _get_api()


def _tick_loop():
    """Standing jobs and proactive pipelines: fire due work every 60s.
    Failures degrade to a log line - the tick must never kill the API."""
    while True:
        time.sleep(60)
        try:
            runs = _api.ctl().run_due_jobs()
            for r in runs.get("runs", []):
                sys.stderr.write("job tick %s %s -> %s\n"
                                 % (r.get("job"), r.get("kind"),
                                    r.get("status")))
            if runs.get("runs"):
                import proactive as _proactive
                _proactive.record_job_runs(_api.ctl(), runs)
        except Exception as e:
            # The type and the consequence, because the line this replaced
            # read `job tick failed: 'schedule'` for a day: it named neither
            # what broke nor that nothing had run, and six job-application
            # records had stopped every standing job in silence.
            sys.stderr.write("job tick failed: %s: %s - no job ran this "
                             "minute\n" % (type(e).__name__, e))
        try:
            import proactive as _proactive
            result = _proactive.tick(_api.ctl())
            for action in result.get("actions", []):
                sys.stderr.write(
                    "proactive tick %s %s -> %s\n"
                    % (action.get("id"), action.get("action"),
                       action.get("status") or action.get("valid")))
        except Exception as e:
            sys.stderr.write("proactive tick failed: %s: %s\n"
                             % (type(e).__name__, e))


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


def _warm_decoder():
    """Load the intent model off the request path.

    A cold service otherwise pays for the torch import, the checkpoint load and
    the first kernel selection inside the first abstain turn, with a person
    waiting on it. Warming in a thread means /healthz answers immediately and
    the model is ready before anyone asks anything hard.
    """
    try:
        import intent_decoder
        ms = intent_decoder.warm()
        if ms is not None:
            _api.rebar_ops.log(event="warm", decoder_ms=ms)
            sys.stderr.write("rebar decoder warm in %.0f ms\n" % ms)
    except Exception as e:
        sys.stderr.write("rebar decoder warm failed: %s\n" % e)


def main():
    if os.environ.get("REBAR_TICK", "1") == "1":
        threading.Thread(target=_tick_loop, daemon=True).start()
    if os.environ.get("REBAR_DECODER") == "1":
        threading.Thread(target=_warm_decoder, daemon=True).start()
    srv = Server(("127.0.0.1", _api.PORT), _api.Handler)

    def _drain(signum, frame):
        """Stop accepting, let running turns finish, exit non-zero never.

        shutdown() blocks until serve_forever returns, so it cannot run on
        the thread that is serving; the helper thread is what makes a
        systemd restart clean instead of a truncated turn.
        """
        _api.rebar_ops.log(event="drain", signal=int(signum),
                      inflight=_api._INFLIGHT[0])
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _drain)
        except Exception:
            pass
    _api.rebar_ops.log(event="serve", model=_api.MODEL_ID, port=_api.PORT, user=_api.CHAT_USER,
                  max_body=_api.MAX_BODY, rate_per_min=_api.RATE_PER_MIN)
    sys.stderr.write("rebar-api serving model %s on 127.0.0.1:%d (user %s, totem %s)\n"
                     % (_api.MODEL_ID, _api.PORT, _api.CHAT_USER, os.environ.get("REBAR_TOTEM")))
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        _api.rebar_ops.log(event="stopped")


if __name__ == "__main__":
    main()
