"""The personal-memory family: what a person told it, said back, and unsaid.

The recall suite proves individual answers. This measures the thing a person
actually judges: taught in one wording, asked back in another; a fact never
taught refused rather than guessed; a correction that the old value stops
answering for; a forgotten fact that stops answering at all; and a store that is
a file, so a second process over the same data root still knows the person.

Every claim is scored on its own line, and a miss prints what happened instead,
because "6/9" with three named misses is worth more than a percentage.

    python tool_system/personal_memory_bench.py
"""

import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(os.path.dirname(ROOT), "rebar-mcp"), os.path.join(ROOT, "model")):
    if p not in sys.path:
        sys.path.insert(0, p)

import rebartools.tool_ctl as tool_ctl

ok = True
ran = 0
failed = 0


def check(name, cond, note=""):
    global ok, ran, failed
    ran += 1
    failed += 0 if cond else 1
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    ok = ok and bool(cond)


SCRATCH = os.path.join(tempfile.gettempdir(), "rebar_bench", "personal_memory")

# taught once, each in the shape a person would use, asked back in another
FACTS = [("wifi", "net5"), ("locker code", "4417"), ("bike lock", "7712"),
         ("garage door", "up then left"), ("storage unit", "bay four")]


def teach(ctl, topic, value):
    return ctl.handle("Remember that my %s is %s" % (topic, value))


def ask(ctl, q):
    """The value a person would read back, from the record the answer carries."""
    r = ctl.handle(q)
    rows = r.get("records") or []
    return r, str((rows[0].get("value") if rows else "") or "")


def main():
    global ok
    shutil.rmtree(SCRATCH, ignore_errors=True)
    os.makedirs(SCRATCH, exist_ok=True)
    ctl = tool_ctl.ToolCtl(user="bench", data=SCRATCH)

    # --- 1. teaching is a write -------------------------------------------------
    taught = [teach(ctl, t, v) for t, v in FACTS]
    check("every fact teaches",
          all(r.get("status") == "done" for r in taught),
          [r.get("status") for r in taught])

    # --- 2. recall in the wording it was taught in ------------------------------
    back = [(t, ask(ctl, "What is my %s?" % t)) for t, _v in FACTS]
    check("the canonical question recalls every fact",
          all(v == val for (t, (r, v)), (_t, val) in zip(back, FACTS)),
          [(t, v) for t, (r, v) in back])

    # --- 3. recall in a wording it was never taught in --------------------------
    # this is the property a person feels: asking differently is not a new question
    other = [(t, ask(ctl, "Do you remember my %s?" % t)) for t, _v in FACTS]
    check("a reworded question recalls the same facts",
          all(v == val for (t, (r, v)), (_t, val) in zip(other, FACTS)),
          [(t, v) for t, (r, v) in other])

    # --- 4. a fact nobody taught is refused, never guessed ----------------------
    strangers = ["blood type", "passport number", "hotel booking"]
    stranger = [(t, ask(ctl, "What is my %s?" % t)) for t in strangers]
    check("an untaught fact is refused rather than invented",
          all(v == "" for _t, (r, v) in stranger),
          [(t, v or r.get("status")) for t, (r, v) in stranger])

    # --- 5. a correction replaces the value without losing the old one ----------
    ctl.handle("change my wifi to net9")
    ctl.handle("confirm")
    r, now = ask(ctl, "What is my wifi?")
    check("a correction answers with the new value", now == "net9", now)
    check("a plain question is not read as a question about the past",
          "past" not in r, sorted(r))
    # the store kept the replaced value all along; the question used to be
    # planned as an ordinary query, so it answered with today's value and the
    # history rode along as payload
    hist = ctl.handle("what was my wifi before?")
    past = (hist.get("past") or [{}])[0]
    check("a past-tense question is answered with the earlier value",
          past.get("was") == "net5",
          "%s %s" % (hist.get("status"), past))
    check("the past answer says the window the old value held",
          bool(past.get("since")) and past.get("now") == "net9",
          "since %s, now %r" % (str(past.get("since"))[:19], past.get("now")))
    check("the past answer keeps a citation the archive can reproduce",
          bool((hist.get("evidence") or [{}])[0].get("digest")),
          str(hist.get("evidence"))[:60])
    # a topic that routes and was never corrected: the past tense is refused
    # with a reason a person can act on, rather than answered with today's value
    ctl.handle("remember that my allergies is penicillin")
    never = ctl.handle("what was my allergies before?")
    check("a value nobody replaced refuses the past tense",
          never.get("status") == "abstain" and never.get("reason") == "no_history",
          "%s %s" % (never.get("status"), never.get("reason")))
    # a multiword title stops routing once the question carries "before", and it
    # stops the same way in the present tense, so the limit is the router rather
    # than the past answer. It declines instead of inventing a history, which is
    # the property worth holding; the routing gap is measured and left visible
    hard = ctl.handle("what was my locker code before?")
    check("an unroutable past question declines instead of inventing history",
          hard.get("status") == "abstain" and not hard.get("past"),
          "%s %s tool=%s" % (hard.get("status"), hard.get("reason"),
                             hard.get("tool")))

    # --- 6. forgetting stops the answer ----------------------------------------
    ctl.handle("forget my bike lock")
    ctl.handle("confirm")
    r, gone = ask(ctl, "What is my bike lock?")
    check("a forgotten fact stops answering", gone == "",
          "%s %s" % (r.get("status"), gone))
    r, kept = ask(ctl, "What is my locker code?")
    check("forgetting one fact leaves the others", kept == "4417", kept)

    # --- 7. the store is a file, not this process ------------------------------
    # a second controller is how a different process, or the next boot, sees it
    again = tool_ctl.ToolCtl(user="bench", data=SCRATCH)
    r, v = ask(again, "What is my garage door?")
    check("a fresh process over the same data root knows the person",
          v == "up then left", v)

    # --- 8. the mirror answers when the local record is gone --------------------
    # The served organ turns the mirror on; these benches do not. This is the one
    # section that does, against a scratch store of its own, because the reason
    # the mirror exists is a local record that is no longer there.
    if shutil.which(os.environ.get("REBAR_TOTEM_CMD", "totem-mcp")):
        os.environ["REBAR_TOTEM"] = "1"
        os.environ["REBAR_TOTEM_PROJECT"] = tempfile.mkdtemp(
            prefix="rebar_bench_mirror_")
        # The engine runs in an MCP server child that read its environment
        # when it started, long before this section turned the mirror on.
        # Restarting the client is what makes the setting reach it; without
        # the restart the section measured the local store and called it the
        # mirror.
        import rebartools.mcp_client as mcp_client
        mcp_client.client().close()
        mirror_data = tempfile.mkdtemp(prefix="rebar_bench_mdata_")
        m = tool_ctl.ToolCtl(user="bench", data=mirror_data)
        m.handle("remember that my wifi is net7")
        m.handle("change my wifi to net9")
        m.handle("confirm")
        r, _ = ask(m, "What is my allergies?")
        check("a topic nobody taught is not answered with a neighbour's value",
              r.get("status") == "abstain" and not r.get("records"),
              "%s %s" % (r.get("status"), r.get("reason")))
        # The local archive is gone: a fresh store is what a new process, a
        # wiped disk or the next boot sees. Deleting facts*.json no longer
        # models that - the archive is SQLite now, so the file was never the
        # record and the running controller still answered from its cache.
        gone = tool_ctl.ToolCtl(
            user="bench",
            data=tempfile.mkdtemp(prefix="rebar_bench_lost_"))
        r, v = ask(gone, "What is my wifi?")
        check("a deleted local archive is answered from the mirror",
              r.get("status") == "done" and r.get("source") == "totem",
              "%s %s" % (r.get("status"), r.get("source")))
        check("the mirror answer is the current value, said once",
              v == "net9" and len(r.get("records") or []) == 1,
              "%r x%d" % (v, len(r.get("records") or [])))
        ev = (r.get("evidence") or [{}])[0]
        check("a mirror answer cites the memory, not an archive digest",
              ev.get("source") == "totem" and bool(ev.get("memory"))
              and "digest" not in ev, str(ev)[:90])
        os.environ.pop("REBAR_TOTEM", None)
        os.environ.pop("REBAR_TOTEM_PROJECT", None)
        mcp_client.client().close()
    else:
        print("SKIP the mirror is not installed here")

    print("\nPERSONAL-MEMORY-BENCH %d/%d" % (ran - failed, ran))
    print("PERSONAL-MEMORY-DONE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
