"""Adapter from the Rust rebar-organ to the consumer's span shape.

ranked_spans() in consumer_text returns [(text, filename)]. This adapter
either spawns the Rust binary per call (fallback) or, preferably, keeps
a long-lived `serve` daemon holding the archive open (one JSON object
per line in each direction) so per-query cost is search-only, not
spawn + sidecar load. The archive is built/maintained with the
rebar-organ CLI/daemon; this module never builds the in-memory monolith.

Wiring: ingest_files attaches a RustOrgan to ctx["rust"] when
REBAR_ORGAN_RS=1 (or REBAR_ORGAN_RS_ARCHIVE is set) and every input is a
plain-text file; ranked_spans then serves retrieval from Rust and
falls back to the Python indexes on any Rust failure. attach also
pre-populates ctx["_stemvocab"] from the Rust py_stems op, so
stemvocab() never rescans the in-memory doc in wired mode.
Binary: env REBAR_ORGAN_RS_BIN, else <repo>/organ-rs/target/release/rebar-organ.
Archive: env REBAR_ORGAN_RS_ARCHIVE, else ~/.local/share/rebar/organ.
Re-ingesting identical content is a no-op in the Rust store (fingerprint
dedup), so repeated ingest_files calls do not pile up versions.
"""
import json
import os
import subprocess
import sys
import threading

_TEXT_EXTS = {".md", ".markdown", ".txt", ".text", ".rst", ".py", ".rs",
              ".json", ".log", ".org"}


def _repo_root():
    # organ/consumer/rust_organ.py -> repo root is two levels up
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def find_binary():
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env:
        return env if os.path.exists(env) else None
    cand = os.path.join(_repo_root(), "organ-rs", "target", "release", "rebar-organ")
    return cand if os.path.exists(cand) else None


def default_archive():
    env = os.environ.get("REBAR_ORGAN_RS_ARCHIVE")
    if env:
        return env
    return os.path.expanduser("~/.local/share/rebar/organ")


def enabled():
    return (os.environ.get("REBAR_ORGAN_RS", "").lower() in ("1", "true", "yes")
            or bool(os.environ.get("REBAR_ORGAN_RS_ARCHIVE")))


class RustOrgan:
    def __init__(self, binary, archive):
        self.binary = binary
        self.archive = archive
        self._proc = None
        self._lock = threading.Lock()
        self._daemon_failed = False

    @classmethod
    def from_env(cls):
        b = find_binary()
        if not b:
            return None
        return cls(b, default_archive())

    # -- daemon plumbing -------------------------------------------------
    def _daemon(self):
        if self._proc is not None:
            return self._proc
        if self._daemon_failed:
            return None
        try:
            self.ensure()
            p = subprocess.Popen([self.binary, "serve", self.archive],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 text=True, bufsize=1)
            p.stdin.write(json.dumps({"op": "ping"}) + "\n")
            p.stdin.flush()
            if "ok" not in p.stdout.readline():
                raise RuntimeError("daemon ping failed")
            self._proc = p
            return p
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
            self._daemon_failed = True
            return None

    def _call(self, obj):
        """Daemon request -> parsed response, or None to use CLI fallback."""
        with self._lock:
            p = self._daemon()
            if p is None:
                return None
            try:
                p.stdin.write(json.dumps(obj) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("daemon closed")
                resp = json.loads(line)
                if isinstance(resp, dict) and "error" in resp:
                    raise RuntimeError(resp["error"])
                return resp
            except Exception:
                self._daemon_failed = True
                try:
                    p.kill()
                except Exception:
                    pass
                self._proc = None
                return None

    # -- operations --------------------------------------------------------
    def ensure(self):
        if not os.path.exists(os.path.join(self.archive, "manifest.tsv")):
            subprocess.run([self.binary, "init", self.archive],
                           check=True, capture_output=True, text=True)

    def search_hits(self, query, k=10):
        resp = self._call({"op": "search", "query": query, "k": k})
        if resp is not None:
            return resp
        r = subprocess.run(
            [self.binary, "search", self.archive, query, "--k", str(k), "--json"],
            check=True, capture_output=True, text=True)
        return json.loads(r.stdout)

    def ranked_spans(self, query, k=10):
        """[(text, doc_id)] — same shape as consumer_text.ranked_spans,
        except the second element is the archive doc_id (the Rust slug),
        not a filesystem path."""
        return [(h["text"], h["doc_id"]) for h in self.search_hits(query, k=k)]

    def ingest(self, *paths):
        resp = self._call({"op": "ingest", "paths": [str(p) for p in paths]})
        if resp is not None:
            return resp.get("ingested", [])
        self.ensure()
        r = subprocess.run(
            [self.binary, "ingest", self.archive, *[str(p) for p in paths]],
            check=True, capture_output=True, text=True)
        return r.stdout.strip().splitlines()

    def py_stems(self):
        """Set of Python-compatible stems over the whole archive."""
        resp = self._call({"op": "py_stems"})
        if resp is not None:
            return set(resp.get("stems", []))
        r = subprocess.run([self.binary, "py-stems", self.archive],
                           check=True, capture_output=True, text=True)
        return set(json.loads(r.stdout))

    def find_definition(self, name):
        """{doc_id, version, section, text} of the section defining
        `name` (def/class), or None."""
        resp = self._call({"op": "find_definition", "name": name})
        if resp is None:
            r = subprocess.run([self.binary, "find-definition", self.archive, name],
                               check=True, capture_output=True, text=True)
            resp = json.loads(r.stdout)
        return resp if resp.get("found") else None

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def attach_to_ctx(ctx, paths, strip=None):
    """Ingest `paths` into the Rust archive and attach ctx["rust"] +
    ctx["rust_filemap"] {doc_id: basename} + ctx["_stemvocab"] (from
    Rust). Only when enabled, the binary exists, no strip transform is
    in play, and every path is a plain-text file (decoded formats keep
    the Python retrieval path). Returns True when attached; failures
    leave ctx on the Python path.
    """
    if strip is not None or not enabled():
        return False
    if not paths or not all(os.path.splitext(str(p))[1].lower() in _TEXT_EXTS
                             for p in paths):
        return False
    organ = RustOrgan.from_env()
    if organ is None:
        return False
    try:
        organ.ingest(*[str(p) for p in paths])
    except Exception as e:  # never break serving for the fast path
        print(f"rust_organ: ingest failed ({e}); Python path retained",
              file=sys.stderr)
        return False
    ctx["rust"] = organ
    ctx["rust_filemap"] = {}
    for p in paths:
        slug = os.path.splitext(os.path.basename(str(p)))[0].lower()
        # mirror Rust slugify closely enough for the common cases
        slug = "".join(c if (c.isalnum() or c in "-_") else "-" for c in slug)
        while "--" in slug:
            slug = slug.replace("--", "-")
        ctx["rust_filemap"][slug.strip("-") or "doc"] = os.path.basename(str(p))
    try:
        ctx["_stemvocab"] = organ.py_stems()
    except Exception:
        pass
    return True
