"""Harness caps are real bounds, settings round-trip, and the API embeds.

The owner asked for the document context window and the memory stores to be
capable and settable from the harness, with hardware-aware defaults and an
abstracted model API for integrating Rebar elsewhere. A setting that is only
stored is not a cap: this suite holds both halves.

1. the schema is well formed and every cap resolves inside its range;
2. auto defaults follow the machine (32k document window, 128/256 MiB
   serving cache) and an explicit choice wins;
3. values round-trip through settings.json, bad values are refused without
   writing a partial batch, and env vars are clamped rather than trusted;
4. the bounds are enforced: span admission drops and counts, session turns
   and sessions are evicted, imprint capacity forgets with a reason, and the
   shared serving ceiling scales the cache budgets;
5. the stable model API (tool_system/model_api.py) embeds in process and
   answers through the same caps.

Every path is a scratch directory: no live workspace, settings file or
archive is read or written.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

SCRATCH = tempfile.mkdtemp(prefix="harness_caps_")
os.environ["REBAR_SETTINGS_FILE"] = os.path.join(SCRATCH, "settings.json")
os.environ["REBAR_DATA_ROOT"] = os.path.join(SCRATCH, "data")
os.environ["REBAR_SESSION_STORE"] = os.path.join(SCRATCH, "session.json")
os.environ["REBAR_IMPRINT_STORE"] = os.path.join(SCRATCH, "imprint")
os.environ["REBAR_TOTEM"] = "0"
for _name in ("REBAR_DOC_CONTEXT_WINDOW", "REBAR_RETRIEVAL_K",
              "REBAR_ATTENTION_WINDOW", "REBAR_WINDOW", "REBAR_WINDOW_PROFILE",
              "REBAR_ALLOW_EXTRAPOLATED_WINDOW", "REBAR_CKPT_2K",
              "REBAR_DUMP_2K",
              "REBAR_REASON_CONTEXT_BUDGET", "REBAR_SESSION_MAX_TURNS",
              "REBAR_SESSION_MAX_SESSIONS", "REBAR_IMPRINT_MAX_ENTRIES",
              "REBAR_IMPRINT_MAX_PER_DOCUMENT", "REBAR_IMPRINT_MAX_SCAN_CHARS",
              "REBAR_IMPRINT_MAX_SEEN", "REBAR_IMPRINT_RETENTION_DAYS",
              "REBAR_SERVING_CACHE_BYTES", "REBAR_CTL_CACHE",
              "REBAR_ORGAN_CHUNK_CACHE_BYTES", "REBAR_ORGAN_DOC_CACHE_BYTES",
              "REBAR_ORGAN_FETCH_CACHE_BYTES"):
    os.environ.pop(_name, None)

from core_py import harness_caps  # noqa: E402
from core_py import rebar_window  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


def fresh_settings():
    try:
        os.unlink(os.environ["REBAR_SETTINGS_FILE"])
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 1. schema
# ---------------------------------------------------------------------------
names = [cap.name for cap in harness_caps.CAPS]
gate("schema: names are unique", len(names) == len(set(names)))
gate("schema: every cap carries an env name and a group",
     all(cap.env.startswith("REBAR_") and cap.group for cap in harness_caps.CAPS))
gate("schema: ranges are sane",
     all(cap.minimum < cap.maximum for cap in harness_caps.CAPS))
gate("schema: defaults are in range or auto",
     all(cap.default == harness_caps.AUTO
         or cap.minimum <= cap.default <= cap.maximum
         for cap in harness_caps.CAPS))
spec = harness_caps.schema()
gate("schema: documented version", spec["version"] == harness_caps.SCHEMA_VERSION,
     spec["version"])
gate("schema: the two windows are separate caps",
     "doc_context_window" in harness_caps.BY_NAME
     and "window" not in harness_caps.BY_NAME)
gate("schema: attention_window is a cap beside doc_context_window",
     "attention_window" in harness_caps.BY_NAME
     and harness_caps.BY_NAME["attention_window"].group == "attention")
fresh_settings()
gate("default: attention is the trained 2k profile",
     harness_caps.get("attention_window") == 2048,
     harness_caps.effective("attention_window"))
gate("default: document context is 32k",
     harness_caps.get("doc_context_window") == 32768)
os.environ["REBAR_CKPT_2K"] = os.path.join(SCRATCH, "absent-2k.pt")
_row = harness_caps.effective("attention_window")
gate("no fallback: a missing 2k arm is reported as 2k unavailable",
     _row["value"] == 2048 and _row["available"] is False
     and "no checkpoint" in _row["error"], _row)
os.environ.pop("REBAR_CKPT_2K", None)
wins = harness_caps.windows()
gate("windows: attention carries source and default",
     wins["attention"]["window"] == 2048
     and wins["attention"]["source"] == "default"
     and wins["attention"]["default"] == 2048
     and wins["document"]["window"] == 32768, wins["attention"])
ok, out = harness_caps.set_caps({"attention_window": 128,
                                "doc_context_window": 16384})
gate("round-trip: one batch sets both windows",
     ok and harness_caps.get("attention_window") == 128
     and harness_caps.get("doc_context_window") == 16384, out)
with open(os.environ["REBAR_SETTINGS_FILE"]) as _fh:
    _stored = json.load(_fh)
gate("round-trip: attention persists under the profile keys",
     _stored.get("attention_window") == 128
     and _stored.get("window") == 128
     and "attention_window" not in (_stored.get("harness_caps") or {}),
     _stored)
ok, out = harness_caps.set_caps({"attention_window": 4096})
gate("validation: an untrained attention window is refused",
     not ok and "trained" in out.get("error", ""), out)
os.environ["REBAR_ALLOW_EXTRAPOLATED_WINDOW"] = "1"
ok, out = harness_caps.set_caps({"attention_window": 4096})
gate("validation: an explicit experiment is accepted and labelled",
     ok and out["caps"]["attention_window"]["value"] == 4096
     and out["caps"]["attention_window"]["extrapolated"] is True, out)
os.environ.pop("REBAR_ALLOW_EXTRAPOLATED_WINDOW", None)
ok, out = harness_caps.reset_caps(["attention_window"])
gate("round-trip: reset returns attention to 2k",
     ok and harness_caps.get("attention_window") == 2048
     and harness_caps.get("doc_context_window") == 16384, out)
harness_caps.reset_caps(["doc_context_window"])

# ---------------------------------------------------------------------------
# 2. hardware-aware defaults
# ---------------------------------------------------------------------------
small = harness_caps.effective("doc_context_window", memory_bytes=4 * GIB)
big = harness_caps.effective("doc_context_window", memory_bytes=32 * GIB)
gate("auto: 32k document window is the only default (4 GiB machine)",
     small["value"] == 32768, small)
gate("auto: 32k document window on a 32 GiB machine", big["value"] == 32768,
     big)
gate("auto: source says it was a default",
     small["source"] == "default (auto)", small["source"])
gate("auto: serving cache follows the machine",
     harness_caps.effective("serving_cache_bytes",
                            memory_bytes=4 * GIB)["value"] == 128 * MIB
     and harness_caps.effective("serving_cache_bytes",
                                memory_bytes=32 * GIB)["value"] == 256 * MIB)
gate("hardware: unknown memory is the conservative default",
     harness_caps.effective("doc_context_window",
                            memory_bytes=None)["value"] in (16384, 32768))

# ---------------------------------------------------------------------------
# 3. precedence, validation and round-trip
# ---------------------------------------------------------------------------
fresh_settings()
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "8k"
gate("precedence: env names the value and the source",
     harness_caps.get("doc_context_window") == 8192
     and harness_caps.effective("doc_context_window")["source"]
     == "env:REBAR_DOC_CONTEXT_WINDOW")
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "999999"
gate("precedence: a bad env value is clamped, never trusted",
     harness_caps.get("doc_context_window") == harness_caps.BY_NAME[
         "doc_context_window"].maximum)
del os.environ["REBAR_DOC_CONTEXT_WINDOW"]

ok, out = harness_caps.set_caps({"doc_context_window": "16k",
                                 "retrieval_k": 8})
gate("round-trip: a valid batch saves", ok and
     harness_caps.get("doc_context_window") == 16384 and
     harness_caps.get("retrieval_k") == 8, out.get("saved"))
stored = harness_caps.load_settings()
gate("round-trip: settings.json holds the harness block",
     stored.get(harness_caps.SETTINGS_KEY, {}).get("doc_context_window") == 16384,
     stored)
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "32k"
gate("precedence: env still outranks settings",
     harness_caps.get("doc_context_window") == 32768)
del os.environ["REBAR_DOC_CONTEXT_WINDOW"]

ok, out = harness_caps.set_caps({"doc_context_window": 1})
gate("validation: out of range is refused", not ok and "between" in out["error"],
     out)
gate("validation: a refused batch wrote nothing",
     harness_caps.get("doc_context_window") == 16384)
ok, out = harness_caps.set_caps({"no_such_cap": 1})
gate("validation: unknown name is refused", not ok and "unknown cap" in out["error"])
ok, out = harness_caps.set_caps({"retrieval_k": "auto"})
gate("validation: auto only where the cap has one",
     not ok and "no auto value" in out["error"], out)
ok, out = harness_caps.set_caps({"retrieval_k": "many"})
gate("validation: non-number is refused", not ok, out)

ok, out = harness_caps.reset_caps(["doc_context_window"])
gate("round-trip: reset returns to the auto default",
     ok and harness_caps.effective("doc_context_window")["source"]
     == "default (auto)", out.get("removed"))

# ---------------------------------------------------------------------------
# 4. enforcement
# ---------------------------------------------------------------------------
kept, used, dropped = harness_caps.truncate(["a" * 100, "b" * 100, "c" * 100],
                                           150)
gate("budget: only what fits is admitted",
     len(kept) == 1 and used == 100 and dropped == 2, (len(kept), used, dropped))
kept, used, dropped = harness_caps.truncate(["x" * 500], 10)
gate("budget: the first item always fits (floor), and is counted",
     len(kept) == 1 and dropped == 0, (len(kept), used))

# the shared serving ceiling is a ceiling, not a suggestion
harness_caps.set_caps({"serving_cache_bytes": 16 * MIB})
budgets = harness_caps.cache_budgets()
gate("serving: individual budgets are scaled under the shared cap",
     budgets["trimmed"] and budgets["effective_bytes"] <= 16 * MIB
     and budgets["scale"] < 1.0, budgets)
gate("serving: every byte cache got a share (none starved to zero)",
     all(v > 0 for v in budgets["budgets"].values()), budgets["budgets"])
harness_caps.reset_caps(["serving_cache_bytes"])
budgets = harness_caps.cache_budgets()
gate("serving: the default split fits",
     budgets["effective_bytes"] <= budgets["cap_bytes"], budgets)

# the document window bounds both the reasoning envelope and an explicit ask
harness_caps.set_caps({"doc_context_window": 2048,
                       "reason_context_budget": 1200})
gate("document: the reasoning envelope is at most half the window",
     harness_caps.reason_budget() == 1024, harness_caps.reason_budget())
from core_py import reason_context  # noqa: E402
os.environ["REBAR_REASON_CONTEXT_BUDGET"] = "5000"
gate("document: an explicit envelope budget is still bounded",
     reason_context.budget() == 1024, reason_context.budget())
del os.environ["REBAR_REASON_CONTEXT_BUDGET"]
harness_caps.set_caps({"doc_context_window": 16384})
gate("document: a 16k window leaves the normal 1200",
     reason_context.budget() == 1200, reason_context.budget())

# session store: turns per conversation and conversations retained
from tool_system import session_context  # noqa: E402
harness_caps.set_caps({"session_max_turns": 3, "session_max_sessions": 2})
for i in range(6):
    session_context.record_turn("conv-a", "q%d" % i, "a%d" % i, user="u1")
gate("session: turns per conversation are capped",
     len(session_context.recent_rows("conv-a", user="u1")) == 3,
     len(session_context.recent_rows("conv-a", user="u1")))
for sid in ("conv-b", "conv-c"):
    session_context.record_turn(sid, "hello", "hi", user="u1")
stats = session_context.stats("u1")
gate("session: conversations are evicted past the cap",
     stats["sessions"] == 2 and stats["evicted_sessions"] >= 1, stats)
gate("session: usage reports the caps it enforces",
     stats["max_turns"] == 3 and stats["max_sessions"] == 2, stats)
harness_caps.reset_caps(["session_max_turns", "session_max_sessions"])

# imprint store: capacity forgets the lowest score with a reason
from core_py import memory_imprint  # noqa: E402
harness_caps.set_caps({"imprint_max_entries": 2})
now = 1000.0
data = {"entries": [
    {"id": "a", "owner": "u1", "status": "active", "kind": "fact",
     "importance": 0.9, "asserted_at": now - 10, "last_seen": now - 10},
    {"id": "b", "owner": "u1", "status": "active", "kind": "fact",
     "importance": 0.1, "asserted_at": now - 10, "last_seen": now - 10},
    {"id": "c", "owner": "u1", "status": "active", "kind": "fact",
     "importance": 0.5, "asserted_at": now - 10, "last_seen": now - 10},
]}
forgotten = memory_imprint._cap(data, "u1", now)
statuses = {e["id"]: e.get("status") for e in data["entries"]}
gate("imprint: capacity forgets exactly the excess",
     forgotten == 1 and statuses["b"] == "forgotten", (forgotten, statuses))
gate("imprint: a capacity forget says why",
     [e for e in data["entries"] if e["id"] == "b"][0].get("forgotten_reason")
     == "capacity")
usage = memory_imprint.usage("u1")
gate("imprint: usage reports the cap it enforces",
     usage["max_entries"] == 2, usage)
harness_caps.reset_caps(["imprint_max_entries"])

# ---------------------------------------------------------------------------
# 5. the stable model API, embedded in process
# ---------------------------------------------------------------------------
try:
    from model_api import ModelAPI, api_info
    model = ModelAPI(user="probe")
except Exception as exc:  # no organ or no rebar-mcp is a skip, not a failure
    print("SKIP model API embedding: %s: %s" % (type(exc).__name__, exc))
else:
    try:
        info = api_info()
        gate("api: versioned and stable",
             info["version"] == "1.0" and info["stability"] == "stable", info)
        for method in ("ask", "turn", "ingest", "records", "memory", "retrieve",
                       "document_context", "window", "set_window",
                       "set_document_window", "profile", "caps", "set_caps",
                       "health", "metrics"):
            gate("api: exposes %s" % method, method in info["methods"])
        health = model.health()
        gate("api: health names both windows",
             health["ok"] and health["windows"]["document"]["window"] > 0
             and health["windows"]["attention"]["window"] > 0, health["windows"])
        model.set_document_window(8192)
        gate("api: document window round-trips",
             model.window()["document"]["window"] == 8192,
             model.window()["document"]["window"])
        gate("api: caps report the stored source",
             model.caps()["caps"]["doc_context_window"]["source"]
             == "settings:harness_caps")
        answer = model.ask("hello")
        gate("api: a turn answers through the engine",
             isinstance(answer, dict) and bool(answer.get("status")), answer)
        metrics = model.metrics()
        gate("api: metrics carry the version and the budget",
             metrics["api_version"] == "1.0"
             and metrics["document_context_bytes"] == 8192)
        gate("api: records and memory are readable",
             isinstance(model.records(), dict)
             and isinstance(model.memory(), dict))
        gate("api: profile selection is exposed",
             "active" in model.profile())
    finally:
        model.close()

# ---------------------------------------------------------------------------
# 6. the feature switch view: defaults, and the environment read live
# ---------------------------------------------------------------------------
from tool_system import harness_status  # noqa: E402

feat = harness_status.features()
gate("features: the default-on switches say so",
     all(feat[name] == {"default": True, "enabled": True}
         for name in ("REBAR_IMPRINT", "REBAR_MCP_PARALLEL")), feat)
gate("features: the reasoning lane stays opt-in",
     feat["REBAR_REASON_CONTEXT"] == {"default": False, "enabled": False},
     feat)
gate("features: parallel writes stay opt-in",
     feat["REBAR_MCP_PARALLEL_WRITES"] == {"default": False,
                                          "enabled": False}, feat)
_saved_imp = os.environ.get("REBAR_IMPRINT")
try:
    os.environ["REBAR_IMPRINT"] = "0"
    gate("features: the view reads the environment live",
         harness_status.features()["REBAR_IMPRINT"]["enabled"] is False)
finally:
    if _saved_imp is None:
        os.environ.pop("REBAR_IMPRINT", None)
    else:
        os.environ["REBAR_IMPRINT"] = _saved_imp

print("HARNESS-CAPS-DONE fails=%d" % fails)
sys.exit(0 if fails == 0 else 1)
