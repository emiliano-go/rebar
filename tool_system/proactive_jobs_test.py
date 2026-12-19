#!/usr/bin/env python3
"""Durable proactive job plane: idempotency, leases, fencing, recovery.

Hermetic: every gate opens its own SQLite file under a temp directory and
uses a fixed clock, so lease expiry and backoff are exact rather than slept
through. The kill-a-worker end-to-end lives in proactive_durable_e2e_test.py.
"""
import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


import proactive_jobs as pj  # noqa: E402

NOW = 1_800_000_000.0
ROOT = tempfile.mkdtemp(prefix="proactive_jobs_")


def store(name="jobs.db", tenant="alice", **kw):
    opts = {"jitter": 0.0, "base_backoff": 10.0, "max_backoff": 100.0}
    opts.update(kw)
    return pj.DurableJobStore(os.path.join(ROOT, name), tenant=tenant, **opts)


# --- idempotency ----------------------------------------------------------
s = store()
first = s.enqueue("task", "task:t1:s1", {"n": 1})
second = s.enqueue("task", "task:t1:s1", {"n": 2})
check("the same idempotency key is one job",
      first["created"] and not second["created"]
      and first["job"]["id"] == second["job"]["id"]
      and second["job"]["payload"] == {"n": 1}, second)
try:
    s.enqueue("task", "")
    empty_refused = False
except ValueError:
    empty_refused = True
check("an empty key is refused", empty_refused)

# --- leases and fencing ---------------------------------------------------
claimed = s.claim("w1", 1, lease_seconds=60, now=NOW)
check("a pending job is claimed once",
      len(claimed) == 1 and claimed[0]["lease_owner"] == "w1"
      and claimed[0]["fence"] == 1 and claimed[0]["attempts"] == 1, claimed)
check("a second worker gets nothing while the lease is live",
      s.claim("w2", 1, now=NOW + 1) == [])
job = claimed[0]
stale = s.complete(job["id"], "not-the-token", job["fence"], {"ok": True},
                   now=NOW + 2)
check("a wrong token cannot complete", not stale["ok"]
      and stale["reason"] == "stale_lease", stale)
check("the job is still leased after a rejected write",
      s.get_job(job["id"])["state"] == pj.LEASED)

# --- expiry recovery and fencing after reclaim ----------------------------
recovered = s.recover_expired(now=NOW + 61)
check("an expired lease is recovered",
      len(recovered) == 1 and recovered[0]["state"] == pj.PENDING,
      recovered)
reclaimed = s.claim("w2", 1, lease_seconds=60, now=NOW + 62)
check("the recovered job is claimed by a new worker with a higher fence",
      len(reclaimed) == 1 and reclaimed[0]["fence"] == job["fence"] + 1
      and reclaimed[0]["lease_owner"] == "w2", reclaimed)
late = s.complete(job["id"], job["lease_token"], job["fence"], {"ok": True},
                  now=NOW + 63)
check("the old worker's late completion is fenced out",
      not late["ok"] and late["reason"] == "stale_lease", late)
check("the new worker still owns the job",
      s.get_job(job["id"])["lease_owner"] == "w2")
check("the new worker completes normally",
      s.complete(reclaimed[0]["id"], reclaimed[0]["lease_token"],
                 reclaimed[0]["fence"], {"ok": True}, now=NOW + 64)["ok"])

# --- retry, backoff, dead letter ------------------------------------------
retry = store("retry.db", max_attempts=2)
j = retry.enqueue("task", "retry:1", {})["job"]
a = retry.claim("w", 1, now=NOW)[0]
failed = retry.fail(a["id"], a["lease_token"], a["fence"], "boom",
                    now=NOW + 1)
check("a failed attempt is retried with exponential backoff",
      failed["state"] == pj.PENDING
      and abs(failed["job"]["available_at"] - (NOW + 11)) < 0.01,
      failed)
b = retry.claim("w", 1, now=NOW + 11)[0]
check("a retry keeps the same job and raises its attempt count",
      b["id"] == a["id"] and b["attempts"] == 2, b)
dead = retry.fail(b["id"], b["lease_token"], b["fence"], "boom again",
                  now=NOW + 12)
check("the last allowed attempt dead-letters",
      dead["state"] == pj.DEAD and dead["job"]["completed_at"], dead)
check("a dead job is not claimed again",
      retry.claim("w", 1, now=NOW + 10_000) == [])

# --- approvals ------------------------------------------------------------
appr = store("approval.db")
j = appr.enqueue("task", "approval:1", {"x": 1}, subject="task:t9")["job"]
got = appr.ensure_approval("task:t9", "approval:1", title="Approve?",
                          job_id=j["id"], now=NOW)
check("an approval object is created and gates the job",
      got["created"] and appr.get_job(j["id"])["state"]
      == pj.AWAITING_APPROVAL
      and appr.get_job(j["id"])["approval_id"] == got["approval"]["id"], got)
check("a gated job is not claimed",
      appr.claim("w", 1, now=NOW + 1) == [])
again = appr.ensure_approval("task:t9", "approval:1", job_id=j["id"],
                            now=NOW + 2)
check("the same approval key is one object", not again["created"]
      and again["approval"]["id"] == got["approval"]["id"], again)
decided = appr.decide_approval(got["approval"]["id"], True,
                              decided_by="owner", now=NOW + 3)
check("approval releases the job",
      decided["status"] == pj.APPROVAL_APPROVED
      and appr.get_job(j["id"])["state"] == pj.PENDING, decided)
check("the released job is claimable",
      len(appr.claim("w", 1, now=NOW + 4)) == 1)
check("a decided approval does not silently approve a new job",
      appr.ensure_approval("task:t9", "approval:2", job_id=None,
                           now=NOW + 5)["approval"]["status"]
      == pj.APPROVAL_PENDING)

deny = store("deny.db")
j = deny.enqueue("task", "deny:1", {})["job"]
ap = deny.ensure_approval("task:t8", "deny:1", job_id=j["id"],
                         now=NOW)["approval"]
deny.decide_approval(ap["id"], False, now=NOW + 1)
check("denial cancels the gated job",
      deny.get_job(j["id"])["state"] == pj.CANCELLED)

# --- cancellation and version supersede -----------------------------------
can = store("cancel.db")
j = can.enqueue("task", "cancel:1", {}, subject="task:t1",
                entity_version=1)["job"]
check("an explicit cancel removes queued work",
      can.cancel(job_id=j["id"], reason="deleted") == 1
      and can.get_job(j["id"])["state"] == pj.CANCELLED)
j2 = can.enqueue("task", "cancel:2", {}, subject="task:t1",
                 entity_version=1)["job"]
j3 = can.enqueue("task", "cancel:3", {}, subject="task:t1",
                 entity_version=3)["job"]
check("a newer key supersedes older queued jobs",
      can.cancel_other_keys("task:t1", j3["dedupe_key"]) == 1
      and can.get_job(j2["id"])["state"] == pj.CANCELLED
      and can.get_job(j3["id"])["state"] == pj.PENDING)
leased = can.claim("w", 1, now=NOW)[0]
can.cancel(job_id=leased["id"], include_running=True)
out = can.complete(leased["id"], leased["lease_token"], leased["fence"],
                   {"late": True}, now=NOW + 1)
check("a cancelled running job cannot commit its result",
      not out["ok"] and out["reason"] == "cancelled"
      and can.get_job(leased["id"])["state"] == pj.CANCELLED, out)

# --- outbox ---------------------------------------------------------------
ob = store("outbox.db")
j = ob.enqueue("task", "outbox:1", {})["job"]
c = ob.claim("w", 1, now=NOW)[0]
done = ob.complete(c["id"], c["lease_token"], c["fence"], {"ok": True},
                   outbox=[{"topic": "notification",
                            "dedupe_key": "note:1",
                            "payload": {"title": "hi"}}], now=NOW + 1)
check("a completion and its outbox event commit together",
      done["ok"] and len(ob.outbox_rows()) == 1, done)
check("the same outbox key is not duplicated",
      pj.DurableJobStore(ob.path, tenant="alice").emit(
          "notification", "note:1", {"title": "again"}) is None)
claimed_o = ob.claim_outbox("d1", 10, now=NOW + 2)
check("an outbox event is claimed by one deliverer",
      len(claimed_o) == 1 and claimed_o[0]["dedupe_key"] == "note:1"
      and ob.claim_outbox("d2", 10, now=NOW + 2) == [], claimed_o)
check("the deliverer marks it delivered",
      ob.outbox_done(claimed_o[0]["id"], claimed_o[0]["lease_token"],
                     now=NOW + 3)
      and ob.outbox_rows()[0]["state"] == pj.OUTBOX_DELIVERED)
check("a wrong delivery token cannot mark it",
      not ob.outbox_done(claimed_o[0]["id"], "nope", now=NOW + 4))

# --- side-effect ledger ---------------------------------------------------
eff = store("effects.db")
j = eff.enqueue("task", "effect:1", {})["job"]
c = eff.claim("w", 1, now=NOW)[0]
state, _ = eff.effect_begin(c["id"], c["fence"], "write:record:1", now=NOW + 1)
check("a new side effect is reserved to run", state == "run", state)
eff.effect_resolve("write:record:1", c["fence"], True, detail="record r1",
                   now=NOW + 2)
state, detail = eff.effect_begin(c["id"], c["fence"], "write:record:1",
                                now=NOW + 3)
check("an applied side effect is never run twice",
      state == "done" and detail == "record r1", (state, detail))
eff.effect_resolve("write:record:1", c["fence"], False)
check("a proved-not-applied effect is released",
      eff.effect_state("write:record:1") is None)

eff.enqueue("task", "effect:2", {})
c2 = eff.claim("w", 1, lease_seconds=1, now=NOW + 10)[0]
eff.effect_begin(c2["id"], c2["fence"], "write:record:2", now=NOW + 11)
eff.recover_expired(now=NOW + 12)
c3 = eff.claim("w", 1, now=NOW + 13)[0]
state, _ = eff.effect_begin(c3["id"], c3["fence"], "write:record:2",
                           now=NOW + 14)
check("a reclaimed worker sees a prior intent as uncertain",
      state == "uncertain", state)
check("reconciliation can take the effect over",
      eff.effect_takeover("write:record:2", c2["fence"], c3["fence"])
      and eff.effect_resolve("write:record:2", c3["fence"], False))
state, _ = eff.effect_begin(c3["id"], c3["fence"], "write:record:2",
                           now=NOW + 15)
check("after a not-applied verdict the new worker may run it",
      state == "run", state)

# --- per-tenant isolation and quotas --------------------------------------
iso = store("iso.db", tenant="alice")
iso.enqueue("task", "shared-key", {"who": "alice"})
bob = pj.DurableJobStore(iso.path, tenant="bob", jitter=0)
bob.enqueue("task", "shared-key", {"who": "bob"})
check("the same key in two tenants is two jobs",
      iso.get_by_key("shared-key")["payload"]["who"] == "alice"
      and bob.get_by_key("shared-key")["payload"]["who"] == "bob")
check("one tenant cannot claim another's job",
      all(j["tenant"] == "alice" for j in iso.claim("w", 10, now=NOW))
      and bob.claim("w", 10, now=NOW)[0]["payload"]["who"] == "bob")

quota = store("quota.db", quotas={"max_active_jobs": 1})
quota.enqueue("task", "q:1", {})
try:
    quota.enqueue("task", "q:2", {})
    quota_hit = None
except pj.QuotaExceeded as exc:
    quota_hit = exc
check("the tenant's active-job quota is enforced", quota_hit is not None,
      quota_hit)
check("the same key is never a quota failure",
      quota.enqueue("task", "q:1", {})["created"] is False)
zero = store("quota-zero.db", quotas={"max_active_jobs": 0})
try:
    zero.enqueue("task", "z:1", {})
    zero_hit = None
except pj.QuotaExceeded as exc:
    zero_hit = exc
check("a configured quota of zero means no work, not no limit",
      zero_hit is not None, zero_hit)

# --- worker + concurrent claims ------------------------------------------
conc = store("concurrent.db")
TOTAL = 60
for i in range(TOTAL):
    conc.enqueue("task", "c:%d" % i, {"i": i})
ran = []
ran_lock = threading.Lock()


def handler(job):
    with ran_lock:
        ran.append(job["payload"]["i"])
    return {"ok": True}


def worker_loop():
    w = pj.DurableWorker(conc, handler, lease_seconds=30)
    while w.run_once(now=NOW) is not None:
        pass


threads = [threading.Thread(target=worker_loop) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("concurrent workers run every job exactly once",
      sorted(ran) == list(range(TOTAL)) and len(ran) == TOTAL,
      (len(ran), len(set(ran))))
check("a drained queue has no active rows",
      conc.stats()["jobs"].get(pj.SUCCEEDED) == TOTAL,
      conc.stats())

# --- WAL survives a second process handle --------------------------------
other = pj.DurableJobStore(conc.path, tenant="alice")
check("a second handle reads the committed rows",
      other.stats()["jobs"].get(pj.SUCCEEDED) == TOTAL, other.stats())
for table in ("jobs", "approvals", "outbox", "effects", "counters"):
    cols = [r[1] for r in other._conn.execute(
        "PRAGMA table_info(%s)" % table).fetchall()]
    check("table %s carries its tenant" % table,
          "tenant" in cols, cols)

# --- bounded history ------------------------------------------------------
pr = store("prune.db")
j = pr.enqueue("task", "prune:1", {})["job"]
c = pr.claim("w", 1, now=NOW)[0]
pr.complete(c["id"], c["lease_token"], c["fence"], {}, now=NOW)
pr.prune(now=NOW + 10)
check("recent terminal history is kept",
      pr.get_job(j["id"]) is not None)
check("pruning is rate-limited", pr.prune(now=NOW + 11).get("skipped"))
removed = pr.prune(now=NOW + 31 * 86400)
check("terminal history older than the retention window is pruned",
      removed.get("jobs") == 1 and pr.get_job(j["id"]) is None, removed)

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
