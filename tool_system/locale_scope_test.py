#!/usr/bin/env python3
"""Per-session language scope: isolation, no leakage, shared retrieval.

One server can host a Spanish-speaking member and an English-speaking one at
the same time while both search the same organisation archive. These gates
prove:

  A. the locale is per-context state, not a process global: two threads with
     different locales never read each other's choice;
  B. nested scopes restore exactly and nothing survives the outer scope;
  C. a request's locale is parsed from the header or body and invalid values
     are ignored instead of failing the request;
  D. the session store keeps one locale per user, and one user's session can
     never report another's;
  E. retrieval is shared and multilingual: the same archive searched from an
     English scope and a Spanish scope returns the same hits for the same
     query, a Spanish query reaches an English document and an English query
     reaches a Spanish one (the organ's multilingual matching). The locale
     changes the agent's wording, never what the archive returns.

The retrieval gates need the rebar-organ binary (REBAR_ORGAN_RS_BIN or the
repo build output) and are skipped, not failed, when it is absent.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.setdefault("REBAR_ORGAN", "0")
BASE = tempfile.mkdtemp(prefix="rebar_locale_")
os.environ["REBAR_DATA_ROOT"] = os.path.join(BASE, "data")
os.environ["REBAR_AUTH_DIR"] = os.path.join(BASE, "auth")
os.environ["REBAR_SESSION_SECRET"] = "unit-test-secret-0123456789abcdef"
os.environ["TMPDIR"] = os.environ.get("TMPDIR") or BASE

import identity  # noqa: E402
import locale_scope  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]),
          flush=True)
    if not cond:
        FAILS.append(name)


def section(title):
    print("\n--- %s ---" % title, flush=True)


# ---------------------------------------------------------------- A threads
def concurrent_isolation():
    section("A concurrent sessions")
    barrier = threading.Barrier(2)
    seen = {}

    def worker(code):
        with locale_scope.scoped(code):
            barrier.wait()          # both scopes are live at the same time
            seen[code] = [locale_scope.effective() for _ in range(200)]
            barrier.wait()
            seen[code + "-inside-after"] = locale_scope.effective()
        seen[code + "-after"] = locale_scope.current()

    threads = [threading.Thread(target=worker, args=(c,)) for c in ("es", "en")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate("A each thread reads its own locale for the whole overlap",
         seen["es"] == ["es"] * 200 and seen["en"] == ["en"] * 200,
         (seen.get("es", [])[:1], seen.get("en", [])[:1]))
    gate("A the locale survives until the scope exits",
         seen.get("es-inside-after") == "es" and seen.get("en-inside-after") == "en")
    gate("A nothing survives the scope",
         seen.get("es-after") is None and seen.get("en-after") is None,
         (seen.get("es-after"), seen.get("en-after")))


# ----------------------------------------------------------------- B nesting
def nesting_restores():
    section("B nesting and reset")
    with locale_scope.scoped("es"):
        gate("B the outer scope is es", locale_scope.effective() == "es")
        with locale_scope.scoped("en"):
            gate("B the inner scope is en", locale_scope.effective() == "en")
        gate("B the inner exit restores the outer",
             locale_scope.effective() == "es")
    gate("B the outer exit restores the default", locale_scope.current() is None)
    token = locale_scope.use("es")
    locale_scope.reset(token)
    gate("B an explicit token resets", locale_scope.current() is None)
    locale_scope.reset(None)
    gate("B resetting nothing is harmless", locale_scope.current() is None)


# ---------------------------------------------------------------- C parsing
def request_parsing():
    section("C request locale")
    H = {"X-Rebar-Locale": "es-UY"}
    gate("C a regional header names its language",
         locale_scope.from_request(H) == "es")
    gate("C case and underscores are accepted",
         locale_scope.from_request({"x-rebar-locale": "ES_uy"}) == "es")
    gate("C an unsupported language is ignored",
         locale_scope.from_request({"X-Rebar-Locale": "zz"}) is None)
    gate("C the body is the fallback",
         locale_scope.from_request({}, {"locale": "es"}) == "es")
    gate("C the header wins over the body",
         locale_scope.from_request({"X-Rebar-Locale": "en"},
                                   {"locale": "es"}) == "en")
    gate("C no request value means no scope",
         locale_scope.from_request({}, {}) is None)


# ------------------------------------------------------------- D session store
def session_store():
    section("D one locale per user")
    store = identity.session_store()
    alice, _ = store.issue("alice", locale="es")
    bob, _ = store.issue("bob", locale="en")
    gate("D alice's session carries es", store.verify(alice)["locale"] == "es")
    gate("D bob's session carries en", store.verify(bob)["locale"] == "en")
    gate("D re-verification keeps the locale",
         store.verify(alice)["locale"] == "es")
    listed = store.list("alice")
    gate("D alice's listing never shows bob",
         listed and all(row["user"] == "alice" for row in listed), listed)
    gate("D the listing shows the locale",
         [row["locale"] for row in listed] == ["es"], listed)
    plain, _ = store.issue("carol")
    gate("D no locale is no claim", store.verify(plain)["locale"] == "")
    gate("D the signed payload still carries no locale",
         set(store.issue("dave", locale="es")[1]) ==
         {"v", "sid", "sub", "m", "iat", "exp"})
    p = identity.principal("alice", "session", session_id="s", locale="es")
    gate("D the principal carries the locale", p["locale"] == "es")
    gate("D a principal without one is empty, not someone else's",
         identity.principal("bob", "session", session_id="s")["locale"] == "")


# ------------------------------------------------------ E API wiring and organ
def api_wiring():
    section("E request wiring")
    import rebar_api

    class H:
        headers = {}
        client_address = ("127.0.0.1", 4242)
        _locale_token = None
        _principal = {"method": "session", "session_id": "s", "locale": "es"}
        _auth_user = lambda self: "alice"  # noqa: E731
        _is_admin = lambda self: False  # noqa: E731

        def _json(self, code, obj, headers=None):
            return code, obj

    H._set_principal = rebar_api.Handler._set_principal
    H._client_ip = rebar_api.Handler._client_ip
    h = H()
    h._set_principal("alice", "session", "s", locale="es")
    gate("E a session locale scopes the turn",
         locale_scope.effective() == "es")
    gate("E the principal records it", h._principal.get("locale") == "es")
    locale_scope.reset(h._locale_token)
    code, body = rebar_api.Handler._auth_me_get(H())
    gate("E /auth/me reports the turn's locale",
         code == 200 and body["auth"]["locale"] == "es", (code, body))


def organ_binary():
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env:
        return env if os.path.exists(env) else None
    cand = os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")
    return cand if os.path.exists(cand) else None


def shared_retrieval():
    section("E shared multilingual retrieval")
    binary = organ_binary()
    if not binary:
        print("SKIP E retrieval: rebar-organ not built "
              "(set REBAR_ORGAN_RS_BIN)", flush=True)
        return
    work = tempfile.mkdtemp(prefix="org_shared_", dir=BASE)
    docs = {
        "en-heater": ("The solar water heater has a flat collector and a "
                      "magnesium anode that should be checked every two "
                      "years. The invoice was USD 1,234.56 on 15 January 2026."),
        "es-calentador": ("El calentador solar tiene un colector plano y un "
                          "ánodo de magnesio que se revisa cada dos años. "
                          "La factura fue 1.234,56 € el 15 de enero de 2026."),
        "en-garden": "The tomatoes in the garden need regular watering.",
    }
    paths = []
    for doc_id, text in docs.items():
        path = os.path.join(work, doc_id + ".md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# " + doc_id + "\n" + text + "\n")
        paths.append(path)
    archive = os.path.join(work, "archive")
    subprocess.run([binary, "init", archive, "--shards", "2"],
                   check=True, capture_output=True)
    subprocess.run([binary, "ingest", archive] + paths,
                   check=True, capture_output=True)

    def search(query):
        out = subprocess.run([binary, "search", archive, query, "--k", "5",
                              "--json"], check=True, capture_output=True,
                             text=True).stdout
        return [hit.get("doc_id") for hit in json.loads(out)]

    query = "mantenimiento del calentador solar"
    with locale_scope.scoped("es"):
        from_es = search(query)
    with locale_scope.scoped("en"):
        from_en = search(query)
    gate("E the locale does not change what the archive returns",
         from_es == from_en, (from_es, from_en))
    gate("E a Spanish query finds the Spanish document",
         "es-calentador" in from_es, from_es)
    gate("E a Spanish query reaches the English document",
         "en-heater" in search("ánodo de magnesio"), search("ánodo de magnesio"))
    gate("E an English query reaches the Spanish document",
         "es-calentador" in search("magnesium anode maintenance"),
         search("magnesium anode maintenance"))
    gate("E a number written in either locale meets the other",
         "en-heater" in search("1.234,56 euros")
         and "es-calentador" in search("1,234.56 USD"),
         (search("1.234,56 euros"), search("1,234.56 USD")))
    gate("E an unrelated topic still finds its own document",
         search("watering tomatoes")[:1] == ["en-garden"],
         search("watering tomatoes"))


def main():
    concurrent_isolation()
    nesting_restores()
    request_parsing()
    session_store()
    api_wiring()
    shared_retrieval()
    print("\n%d gate(s) failed" % len(FAILS))
    print("LOCALE-%s" % ("OK" if not FAILS else "FAILED"))
    shutil.rmtree(BASE, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
