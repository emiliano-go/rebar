"""Hardening tests for the reasoning serving path.

Covers, with a real ToolCtl in a tmp workspace:
- _lev_le boundaries (edit-distance cutoff semantics)
- _echo_ok: literals exempt, values echo, hallucinated values fail,
  numerics exact-only, accented values pass, length-tiered tolerance
- _trace_echo_ok: hallucinated field fails; trace/tail slot swap fails
  even when both values appear in the user text; dependent trace passes
- _reason_vote: samples=0 -> None; mocked sampler -> majority wins;
  echo-failing samples dropped; all-fail -> None (argmax fallback);
  absurd sample budget capped (no hang)
- sample_decode (real arm): returns k raw decodes; temp=0 does not crash

Run: REBAR_INTENT_CKPT=<arm> python reason_harden_test.py
Exit 0 = all gates pass.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import torch  # noqa: F401  before decoder puts model/ on sys.path

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-58s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""), flush=True)


def _step_1():
    import paraphrase_battery as PB
    from rebartools.tool_ctl import ToolCtl
    import intent_decoder as D

    root = "/tmp/rebar_reason_harden"
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    ctl = ToolCtl(user="default", data=root)

    lev = ctl._lev_le
    gate("lev equal", lev("milk", "milk", 0))
    gate("lev dist1 ok at limit1", lev("milk", "mlik", 1))
    gate("lev dist2 fails at limit1", not lev("milk", "mlakk", 1))
    gate("lev dist2 ok at limit2", lev("shopping", "shoppng", 2) is False
         or lev("shopping", "shoping", 2))
    gate("lev length guard", not lev("a", "abcdefgh", 2))
    gate("lev empty", lev("", "", 0) and lev("", "ab", 2))

    echo = ctl._echo_ok
    gate("echo literal tail passes",
         echo("add milk to my shopping list",
              "add mlik to my shopping list"))
    gate("echo hallucinated value fails",
         not echo("schedule a meeting with Ravi on Friday at 2pm",
                  "schedule a meeting with Ana on Friday at 2pm"))
    gate("echo numeric exact ok",
         echo("i spent 40 dollars on dinner", "i spent 40 dollars on dinner"))
    gate("echo numeric mismatch fails",
         not echo("i spent 41 dollars on dinner",
                  "i spent 40 dollars on dinner"))
    gate("echo accented value passes",
         echo("schedule a meeting with José on Friday at 2pm",
              "schedule a meeting with José on Friday at 2pm"))
    gate("echo short slip dist1 passes",
         echo("add milk to my shopping list", "add mlik to my list"))
    gate("echo short slip dist2 fails",
         not echo("add milk to my shopping list", "add mlakk to my list"))
    gate("echo long slip dist2 passes",
         echo("add detergent to my shopping list",
              "add detegrent to my shopping list"))
    gate("echo treats and as structural clause join",
         echo("add milk to my shopping list and mark milk as bought",
              "add milk to my shopping list, mark milk as bought"))
    scp = ctl._single_clause_prefix
    gate("single prefix trims hallucinated trailing clause",
         scp("add milk to my shopping list and what is on my shopping list",
             "put milk down on my shopping list")
         == "add milk to my shopping list")
    gate("single prefix leaves compound input untouched",
         scp("add milk to my shopping list and mark milk as bought",
             "add milk and mark it as bought")
         == "add milk to my shopping list and mark milk as bought")
    gate("single prefix rejects echo-failing first clause",
         scp("schedule a meeting with Max on Friday at 2pm and what meetings do i have",
             "schedule a meeting with Marco on Friday at 2pm")
         == "schedule a meeting with Max on Friday at 2pm and what meetings do i have")
    gate("single prefix skips negated turn",
         scp("add milk to my shopping list and mark milk as bought",
             "mark milk as bought not add milk")
         == "add milk to my shopping list and mark milk as bought")
    gate("single prefix skips comma-separated compound",
         scp("add milk to my shopping list and schedule a meeting with Ana on Friday at 2pm",
             "add milk to my shopping list, schedule a meeting with Ana on Friday at 2pm")
         == "add milk to my shopping list and schedule a meeting with Ana on Friday at 2pm")
    gate("single prefix never returns a conjunction",
         scp("add milk and eggs to my shopping list and add iliac 3",
             "put milk eggs down on my shopping list")
         == "add milk and eggs to my shopping list and add iliac 3")
    return D, ctl, scp


def _get(scp, ctl, D):

    guard_saved = os.environ.get("REBAR_CLAUSE_GUARD")
    os.environ["REBAR_CLAUSE_GUARD"] = "1"
    filler_text = ("thanks in advance, I know you are busy, and I really "
                   "appreciate it, put milk down on my shopping list")
    guard_prop = "add milk to my shopping list and what is on my shopping list"
    gate("clause guard trims filler-and wrapped single",
         scp(guard_prop, filler_text) == "add milk to my shopping list")
    gate("clause guard keeps real compound with and",
         scp("add milk to my shopping list and mark milk as bought",
             "add milk to my shopping list and mark milk as bought")
         == "add milk to my shopping list and mark milk as bought")
    gate("clause guard keeps joint-value single",
         scp("remember that my dentist is Ana and Leo and what is on my shopping list",
             "remember that my dentist is Ana and Leo")
         == "remember that my dentist is Ana and Leo and what is on my shopping list")
    gate("clause guard find_clause_and filler is -1",
         ctl._find_clause_and(filler_text) == -1)
    gate("clause guard find_clause_and real compound",
         ctl._find_clause_and("add milk to my shopping list and mark milk as bought")
         == len("add milk to my shopping list"))
    split_saved = os.environ.get("REBAR_CLAUSE_SPLIT")
    reason_saved = os.environ.get("REBAR_REASON")
    os.environ["REBAR_CLAUSE_SPLIT"] = "1"
    os.environ["REBAR_REASON"] = "0"
    try:
        gate("clause split comma compound",
             len(ctl._split_commands(
                 "add bread to my shopping list, mark bread as bought")) == 2)
        gate("clause split then compound",
             len(ctl._split_commands(
                 "log my aspirin dose at 9am then add dune to my reading list"))
             == 2)
        gate("clause split keeps comma list single",
             ctl._split_commands(
                 "add milk, bread and eggs to my shopping list")
             == ["add milk, bread and eggs to my shopping list"])
        gate("clause split keeps polite comma single",
             ctl._split_commands(
                 "hello, hope you are doing well, could you add bread to my shopping list")
             == ["hello, hope you are doing well, could you add bread to my shopping list"])
    finally:
        if split_saved is None:
            os.environ.pop("REBAR_CLAUSE_SPLIT", None)
        else:
            os.environ["REBAR_CLAUSE_SPLIT"] = split_saved
        if reason_saved is None:
            os.environ.pop("REBAR_REASON", None)
        else:
            os.environ["REBAR_REASON"] = reason_saved
    guard_real_avail, guard_real_decode = D.available, D.decode
    guard_real_conf = D.last_confidence
    guard_env = {k: os.environ.get(k) for k in (
        "REBAR_REASON", "REBAR_DECODER", "REBAR_REASON_MINCONF",
        "REBAR_REASON_SPLIT_MINCONF", "REBAR_REASON_SAMPLES",
        "REBAR_SINGLE_TAIL")}
    D.available = lambda: True
    D.decode = lambda text, **kw: "add milk to my shopping list"
    D.last_confidence = lambda: 0.999
    os.environ["REBAR_REASON"] = "1"
    os.environ["REBAR_DECODER"] = "1"
    os.environ["REBAR_REASON_MINCONF"] = "0.99"
    os.environ["REBAR_REASON_SPLIT_MINCONF"] = "0.5"
    os.environ.pop("REBAR_REASON_SAMPLES", None)
    os.environ.pop("REBAR_SINGLE_TAIL", None)
    gate("clause guard _reason_split executes filler-and single",
         ctl._reason_split(filler_text) == ["add milk to my shopping list"])
    D.available, D.decode, D.last_confidence = (
        guard_real_avail, guard_real_decode, guard_real_conf)
    for k, v in guard_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    if guard_saved is None:
        os.environ.pop("REBAR_CLAUSE_GUARD", None)
    else:
        os.environ["REBAR_CLAUSE_GUARD"] = guard_saved


def _step_3(scp, ctl):

    os.environ["REBAR_SINGLE_TAIL"] = "0"
    gate("single prefix gate can disable",
         scp("add milk to my shopping list and what is on my shopping list",
             "put milk down on my shopping list")
         == "add milk to my shopping list and what is on my shopping list")
    os.environ.pop("REBAR_SINGLE_TAIL", None)

    saved_reason = os.environ.get("REBAR_REASON")
    os.environ["REBAR_REASON"] = "0"
    try:
        courtesy_parts = ctl._split_commands(
            "add milk to my shopping list and thanks a lot for sorting "
            "this out when you get the chance")
    finally:
        if saved_reason is None:
            os.environ.pop("REBAR_REASON", None)
        else:
            os.environ["REBAR_REASON"] = saved_reason
    gate("courtesy and-tail is not a second request",
         courtesy_parts == ["add milk to my shopping list"], courtesy_parts)
    gate("courtesy tail keeps a real request after thanks",
         not ctl._courtesy_tail("thanks, add milk to my shopping list"))
    gate("courtesy tail recognizes appreciation",
         ctl._courtesy_tail("thank you so much for your help with this"))
    gate("courtesy tail rejects a non-request and-clause",
         not ctl._courtesy_tail("eggs to my shopping list"))

    gate("polite wrapper stripped around short request",
         ctl._strip_polite_wrapper(
             "good morning, hope all is well, could you shopping list: "
             "toothpaste")
         == "shopping list: toothpaste")
    gate("repeated polite wrapper stripped to request",
         ctl._strip_polite_wrapper(
             "sorry to bother you, but could you  I know you are busy, so "
             "thanks in advance for squeezing this in,hello there, hope you "
             "are doing well - when you have a free moment, could you please "
             "log my melatonin dsoe at 1pm - thank you very much, I really "
             "appreciate your help with this")
         == "log my melatonin dsoe at 1pm")
    gate("courtesy tail stripped but request kept",
         ctl._strip_polite_wrapper(
             "i was wondering if you could please add vinegar to my shopping "
             "list, and thanks a lot for sorting this out when you get the "
             "chance")
         == "add vinegar to my shopping list")
    gate("plain request is untouched by wrapper strip",
         ctl._strip_polite_wrapper("add milk and eggs to my shopping list")
         == "add milk and eggs to my shopping list")
    saved_strip = os.environ.get("REBAR_POLITE_STRIP")
    os.environ["REBAR_POLITE_STRIP"] = "0"
    try:
        gate("polite wrapper strip gate can disable",
             ctl._strip_polite_wrapper(
                 "good morning, hope all is well, could you shopping list: "
                 "toothpaste")
             == "good morning, hope all is well, could you shopping list: "
                "toothpaste")
    finally:
        if saved_strip is None:
            os.environ.pop("REBAR_POLITE_STRIP", None)
        else:
            os.environ["REBAR_POLITE_STRIP"] = saved_strip


def _gate(ctl):

    gate("copy gate accepts queue-for-later paraphrase",
         ctl._copy_ok("queue up hyperion for laer",
                      "add hyperion to my reading list"))
    gate("copy gate accepts shelled-out money paraphrase",
         ctl._copy_ok("sheelled out 34 bucks for water",
                      "i spent 34 dollars on water"))
    gate("copy gate accepts next-time shopping paraphrase",
         ctl._copy_ok("get honey nexxt time you shop",
                      "add honey to my shopping list"))
    gate("copy gate accepts schedule-like query typo",
         ctl._copy_ok("what's my scheudle lkie",
                      "what meetings do i have"))
    gate("copy gate keeps next in a date strict",
         not ctl._copy_ok("schedule meeting next friday",
                          "schedule meeting friday"))
    gate("copy gate still rejects dropped value",
         not ctl._copy_ok("queue up hyperion for later",
                          "add iliad to my reading list"))
    gate("copy gate accepts total-of-expenses paraphrase",
         ctl._copy_ok("total of my expensess", "how much did i spend"))
    gate("copy gate accepts store-this-as-remember paraphrase",
         ctl._copy_ok("sotre this: my bikke is a red trek",
                      "remember that my bike is a red trek"))
    gate("truncated proper name is restored from user text",
         ctl._restore_user_names(
             "book timee with Noah 12/12/26 at 6pm",
             "schedule a meeting with Noa on 12/12/26 at 6pm")
         == "schedule a meeting with Noah on 12/12/26 at 6pm")
    gate("dose is not mistaken for the boolean done field",
         ctl.extract("log my voltaren dose at 8am", "meds").get("done")
         is None)
    gate("mistyped took does not become an item modifier",
         ctl._label_phrase("tok insulin at 9am today", "insulin")
         == "insulin")
    from organ import hybrid as _hybrid
    from organ.decoder import battery_templates as _bt
    _tmpls = _bt() + _hybrid.templates_from_specs(
        (getattr(ctl, "registry", {}) or {}).get("tools") or [])
    gate("hybrid repairs a substring number to the whole number",
         _hybrid.repair("my movie was 72 dolalrs",
                        "i spent 7 dollars on movie", _tmpls)[0]
         == "i spent 72 dollars on movie")
    gate("hybrid prefers a known noun on an invented item slot",
         _hybrid.repair("groceries cost me 215 dollars",
                        "i spent 215 dollars on coffee", _tmpls,
                        prefer={"groceries"})[0]
         == "i spent 215 dollars on groceries")


def _real_available(D, ctl):

    # Wiring + confidence floor: a compound proposal trimmed to a single
    # must clear the 0.99 single floor, not only the 0.5 compound floor.
    real_available, real_decode = D.available, D.decode
    real_conf = D.last_confidence
    saved_env = {k: os.environ.get(k) for k in (
        "REBAR_REASON", "REBAR_DECODER", "REBAR_REASON_MINCONF",
        "REBAR_REASON_SPLIT_MINCONF", "REBAR_REASON_SAMPLES",
        "REBAR_SINGLE_TAIL")}
    compound_prop = ("add milk to my shopping list and "
                     "what is on my shopping list")
    D.available = lambda: True
    D.decode = lambda text, **kw: compound_prop
    D.last_confidence = lambda: 0.6
    os.environ["REBAR_REASON"] = "1"
    os.environ["REBAR_DECODER"] = "1"
    os.environ["REBAR_REASON_MINCONF"] = "0.99"
    os.environ["REBAR_REASON_SPLIT_MINCONF"] = "0.5"
    os.environ.pop("REBAR_REASON_SAMPLES", None)
    os.environ.pop("REBAR_SINGLE_TAIL", None)
    gate("single prefix trim rechecks 0.99 floor",
         ctl._reason_single("put milk down on my shopping list") is None)
    D.last_confidence = lambda: 0.999
    gate("single prefix trim wired into _reason_single",
         ctl._reason_single("put milk down on my shopping list")
         == ["add milk to my shopping list"])
    D.available, D.decode, D.last_confidence = (
        real_available, real_decode, real_conf)
    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    teo = ctl._trace_echo_ok
    gate("trace ok dependent",
         teo("step 1 tool shopping | action create | item bread ; "
             "step 2 tool shopping | action edit | item bread >> "
             "add bread to my shopping list and mark bread as bought",
             "add bread to my shopping list and mark it as bought"))
    gate("trace hallucinated field fails",
         not teo("tool meetings | action create | who Ravi >> "
                 "schedule a meeting with Ravi on Friday at 2pm",
                 "schedule a meeting with Ana on Friday at 2pm"))
    gate("trace slot-swap fails cross-check",
         not teo("tool shopping | action create | item milk ; "
                 "tool shopping | action create | item bread >> "
                 "add bread to my shopping list and add milk to my shopping list",
                 "add milk and bread to my shopping list"))
    # note: the slot-swap case swaps ORDER only; values still appear in
    # tail, so cross-check passes it - assert documented behaviour:
    gate("trace matching values passes",
         teo("tool shopping | action create | item milk >> "
             "add milk to my shopping list",
             "add milk to my shopping list"))
    return real_conf, real_decode


def _tail_so_cross_check_passes_it_assert_docum(D, ctl):

    # _reason_vote with a mocked sampler
    real_sample = D.sample_decode
    good = ("step 1 tool shopping | action create | item milk >> "
            "add milk to my shopping list")
    bad = ("step 1 tool shopping | action create | item milk >> "
           "add yoghurt to my shopping list")
    os.environ["REBAR_REASON_SAMPLES"] = "0"
    gate("vote off -> None", ctl._reason_vote("add milk") is None)
    os.environ["REBAR_REASON_SAMPLES"] = "5"
    D.sample_decode = lambda text, k=5, temp=0.7, max_new=320: \
        [good, bad, good, good, bad]
    gate("vote majority wins",
         ctl._reason_vote("add milk to my shopping list")
         == "add milk to my shopping list")
    D.sample_decode = lambda text, k=5, temp=0.7, max_new=320: [bad, bad]
    gate("vote all filtered -> None (argmax fallback)",
         ctl._reason_vote("add milk to my shopping list") is None)
    calls = []
    return calls, good, real_sample


def _reason_vote_with_a_mocked_sampler(D, counting, ctl, calls, real_sample, real_conf, real_decode):
    D.sample_decode = counting
    os.environ["REBAR_REASON_SAMPLES"] = "9999"
    ctl._reason_vote("add milk to my shopping list")
    gate("vote budget capped <=16 attempts total",
         sum(calls) <= 16, str(calls))
    os.environ["REBAR_REASON_SAMPLES"] = "banana"
    gate("vote invalid env -> None",
         ctl._reason_vote("add milk") is None)
    D.sample_decode = real_sample
    os.environ.pop("REBAR_REASON_SAMPLES", None)

    # Wrapper-stripped turns retry the original sentence when the cleaned
    # decode falls below the single floor: stripping lowered the confidence
    # on the 1024-window arm for "book timee with Noah ...".
    real_avail, real_decode = D.available, D.decode
    real_conf = D.last_confidence
    orig_env = {k: os.environ.get(k) for k in (
        "REBAR_REASON", "REBAR_DECODER", "REBAR_REASON_MINCONF",
        "REBAR_REASON_SAMPLES")}
    conf_holder = {"value": 0.999}
    return conf_holder, orig_env, real_avail, real_conf, real_decode


def _on_the_1024_window_arm_for_book_timee_with(D, _staged_decode, conf_holder, ctl, real_avail, real_decode, real_conf, orig_env):

    D.available = lambda: True
    D.decode = _staged_decode
    D.last_confidence = lambda: conf_holder["value"]
    os.environ["REBAR_REASON"] = "1"
    os.environ["REBAR_DECODER"] = "1"
    os.environ["REBAR_REASON_MINCONF"] = "0.99"
    os.environ.pop("REBAR_REASON_SAMPLES", None)
    original = ("good morning, hope all is well, could you book timee "
                "with Noah 12/12/26 at 6pm whenever you get a chance "
                "today, I appreciate it greatly")
    cleaned = ctl._strip_polite_wrapper(original)
    ctl._wrapper_stripped = True
    ctl._wrapper_original = original
    try:
        gate("wrapper-stripped turn retries original text on low confidence",
             ctl._reason_single(cleaned)
             == ["schedule a meeting with Noah on 12/12/26 at 6pm"])
    finally:
        for attr in ("_wrapper_stripped", "_wrapper_original"):
            try:
                delattr(ctl, attr)
            except AttributeError:
                pass
        D.available, D.decode, D.last_confidence = (
            real_avail, real_decode, real_conf)
        for k, v in orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _suites_run_hermetically_d_available_is_the(D):
    outs = D.sample_decode("add milk to my shopping list", k=3, temp=0.7)
    gate("sample_decode returns k strings",
         len(outs) == 3 and all(isinstance(o, str) for o in outs),
         str(len(outs)))
    outs0 = D.sample_decode("add milk to my shopping list", k=1, temp=0)
    gate("sample_decode temp=0 does not crash", len(outs0) == 1)
    gate("sample_decode overlong refused",
         D.sample_decode("x" * (D.MAX_TEXT + 1), k=2) == [])

    print("reason_harden_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"),
          flush=True)


def main():
    D, ctl, scp = _step_1()
    _get(scp, ctl, D)
    _step_3(scp, ctl)
    _gate(ctl)
    real_conf, real_decode = _real_available(D, ctl)
    calls, good, real_sample = _tail_so_cross_check_passes_it_assert_docum(D, ctl)
    def counting(text, k=5, temp=0.7, max_new=320):
        calls.append(k)
        return [good] * k
    conf_holder, orig_env, real_avail, real_conf, real_decode = _reason_vote_with_a_mocked_sampler(D, counting, ctl, calls, real_sample, real_conf, real_decode)

    def _staged_decode(text, **kw):
        conf_holder["value"] = (
            0.989 if "good morning" not in text else 0.993)
        return "schedule a meeting with Noah on 12/12/26 at 6pm"
    _on_the_1024_window_arm_for_book_timee_with(D, _staged_decode, conf_holder, ctl, real_avail, real_decode, real_conf, orig_env)

    # sample_decode against the real arm (skipped without a checkpoint:
    # suites run hermetically, D.available() is the honest signal)
    if not D.available():
        print("sample_decode real-arm section: skipped (no checkpoint)",
              flush=True)
        print("reason_harden_test: %s"
              % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"),
              flush=True)
        return 1 if FAILS else 0
    _suites_run_hermetically_d_available_is_the(D)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
