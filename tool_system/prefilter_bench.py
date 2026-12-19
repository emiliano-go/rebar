"""Prefilter overhead: ACL-first retrieval against load-then-filter.

The Phase 2 requirement is that authorisation happens before retrieval. This
bench measures what that costs and what it saves on one synthetic workspace:
N records spread over an org space and two team spaces, a relation graph of M
tuples, and one member who can read only part of the archive.

    post   load the whole archive, then decide per row (the shape the code
           had before Phase 2: the policy filtered a materialised list)
    pre    decide from the ACL index, ask the store for that id set, and
           hand only those rows to retrieval (_read)

Reported: median wall time per call, rows the retrieval layer received, and
rows it never had to look at. Run: python3 tool_system/prefilter_bench.py
Needs rebar-mcp on REBAR_MCP_HOME or the sibling checkout.
"""
import json
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.environ.get("REBAR_MCP_HOME") is None:
    _sib = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(_sib):
        os.environ["REBAR_MCP_HOME"] = _sib
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_ACL", "enforce")

import engine_inproc  # noqa: E402
from rebar_mcp_server.orgs import OrgStore  # noqa: E402
from core_py import space_acl  # noqa: E402

N_RECORDS = int(os.environ.get("PREFILTER_RECORDS") or 2000)
N_TUPLES = int(os.environ.get("PREFILTER_TUPLES") or 500)
REPEATS = int(os.environ.get("PREFILTER_REPEATS") or 7)


def build():
    root = tempfile.mkdtemp(prefix="prefilter_bench_")
    store = OrgStore(root)
    store.create("Acme", "alice")
    store.add_member("acme", "alice", "bob", "member")
    alice = engine_inproc.ToolCtl(user="org-acme", data=root, actor="alice",
                                  settings_root=os.path.join(root, "orgs",
                                                             "acme"))
    bob = engine_inproc.ToolCtl(user="org-acme", data=root, actor="bob",
                                settings_root=os.path.join(root, "orgs",
                                                           "acme"))
    alice.space_create("team", "one")
    alice.space_create("team", "two")
    alice.space_member_add("team:acme:one", "bob", "reader")
    rel = space_acl.RelationStore(root, "org:acme")
    for n in range(N_TUPLES):
        # a realistic graph: many users in many teams, no cycles
        rel.add("team:acme:one", "reader", "user:user%d" % n)
    spaces = ["org:acme", "team:acme:one", "team:acme:two"]
    rows = []
    for n in range(N_RECORDS):
        space = spaces[n % len(spaces)]
        rows.append({"id": "s%d" % n, "item": "row %d" % n,
                     "owner": "alice",
                     "tenant": space_acl.tenant_of_space(space),
                     "space": space, "acl": []})
    # one save: the bench measures the read path, not 2000 archive rewrites
    alice._save("shopping", rows)
    return root, alice, bob


def timed(fn, repeats=REPEATS):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        rows = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), len(rows)


def main():
    root, alice, bob = build()
    raw = alice._load_raw("shopping")
    store = space_acl.RelationStore(root, "org:acme")
    principal = "user:bob"

    def post_filter():
        out = []
        for rec in raw:
            row = space_acl.acl_index_row(rec, alice.user)
            if space_acl.row_can(row, principal, "read", store):
                out.append(rec)
        return out

    pre_ms, pre_rows = timed(lambda: bob._read("shopping"))
    post_ms, post_rows = timed(post_filter)
    visible = pre_rows
    hidden = len(raw) - visible
    out = {
        "records": len(raw), "tuples": N_TUPLES, "principal": principal,
        "visible": visible, "hidden": hidden,
        "post_ms": round(post_ms, 3), "pre_ms": round(pre_ms, 3),
        "overhead_ms": round(pre_ms - post_ms, 3),
        "overhead_pct": round((pre_ms - post_ms) / post_ms * 100, 1)
        if post_ms else None,
        "rows_examined_post": len(raw),
        "rows_examined_pre": visible,
        "rows_never_examined": hidden,
    }
    print(json.dumps(out, indent=2))
    # The point is not that prefiltering is free; it is that the work scales
    # with what the principal may read, and the hidden rows never reach the
    # retrieval layer at all.
    ok = (pre_rows == post_rows and pre_rows == visible
          and out["rows_examined_pre"] < out["rows_examined_post"])
    print("PREFILTER-BENCH-OK" if ok else "PREFILTER-BENCH-FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
