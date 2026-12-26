#!/usr/bin/env python3
"""Gates for the central answer head (M0): card parity, gates, fallback."""
from __future__ import annotations

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.answer_packet import from_web_result  # noqa: E402
from organ.web_answer_packet import (  # noqa: E402
    build_answer_packet,
    render_answer_card,
    render_answer_sources,
)

fails = 0


def gate(name, cond, detail=""):
    global fails
    if cond:
        print("PASS %s" % name)
    else:
        fails += 1
        print("FAIL %s %s" % (name, detail))


def sample(answer="1897"):
    return {
        "final_question": "In which year was Zhejiang University founded?",
        "answer": answer,
        "kind": "date",
        "confidence": "high",
        "evidence": [{
            "text": "Zhejiang University was founded in 1897 and has "
                    "campuses in Hangzhou.",
            "citation": "S1",
            "url": "https://example.org/zju",
            "title": "Zhejiang University",
        }],
        "sources": [{
            "index": 1,
            "title": "Zhejiang University",
            "url": "https://example.org/zju",
        }],
    }


def test_card_parity():
    from organ.answer_head import compose_web_result
    result = sample()
    ours = compose_web_result(result, style="explain", backend="card")
    ref = render_answer_card(result, style="explain")
    gate("card backend byte-identical to web card", ours.prose == ref,
         repr(ours.prose)[:200] + " != " + repr(ref)[:200])
    gate("card source is card_fallback", ours.source == "card_fallback", ours.source)


def test_generator_parity_and_gates():
    import organ.web_answer_generator as gen
    from organ.answer_packet import from_web_result
    from organ.answer_head import compose_web_result
    from organ.answer_verify import generated_ok, copy_quote_issue
    result = sample()
    good = "The answer is **1897** [S1]. The evidence says it was founded in 1897."
    old_generate = gen.generate
    try:
        gen.generate = lambda q, a, ev: good
        os.environ["REBAR_ANSWER_BACKEND"] = "auto"
        os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "1"
        ours = compose_web_result(result, style="explain")
        expected = good + "\n\n" + render_answer_sources(result)
        gate("generator accepted text matches legacy output", ours.prose == expected,
             repr(ours.prose)[:160] + " != " + repr(expected)[:160])
        gate("generator source is generator", ours.source == "generator", ours.source)
        gen.generate = lambda q, a, ev: "The answer is **1900** [S1]. Wrong."
        ours2 = compose_web_result(result, style="explain")
        gate("wrong answer falls back to card",
             ours2.source == "card_fallback" and ours2.prose == render_answer_card(result),
             ours2.source)
        packet = from_web_result(result, style="explain")
        ok, reason = generated_ok("The answer is **1897** [S1]. It was founded in 1900.", packet)
        gate("invented number rejected", (not ok) and "number" in reason, reason)
        gate("copy gate flags invented name",
             "name" in copy_quote_issue("The answer is **1897** [S1]. Barack Obama said so.", packet),
             copy_quote_issue("The answer is **1897** [S1]. Barack Obama said so.", packet))
    finally:
        gen.generate = old_generate
        os.environ.pop("REBAR_ANSWER_BACKEND", None)
        os.environ.pop("REBAR_WEB_ANSWER_GENERATOR", None)


def test_flag_off_still_legacy():
    import organ.web_ircot as WI
    os.environ["REBAR_ANSWER_HEAD"] = "0"
    os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "0"
    try:
        out = WI._render_result_value(sample())
        gate("explicit flag off uses legacy card path", out == render_answer_card(sample()))
    finally:
        os.environ.pop("REBAR_ANSWER_HEAD", None)
        os.environ.pop("REBAR_WEB_ANSWER_GENERATOR", None)


def test_default_is_on():
    from organ.answer_head import enabled
    os.environ.pop("REBAR_ANSWER_HEAD", None)
    gate("answer head default is on", enabled())


def test_flag_on_uses_head():
    import organ.web_ircot as WI
    os.environ["REBAR_ANSWER_HEAD"] = "1"
    os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "0"
    try:
        out = WI._render_result_value(sample())
        gate("flag on renders through composer", out == render_answer_card(sample()),
             repr(out)[:120])
    finally:
        os.environ.pop("REBAR_ANSWER_HEAD", None)
        os.environ.pop("REBAR_WEB_ANSWER_GENERATOR", None)


def test_looped_backend():
    import organ.web_cpu_runtime as rt
    from organ.answer_packet import from_web_result, loops_for_length, serialize_prompt
    from organ.answer_head import compose_web_result
    result = sample()
    packet = from_web_result(result, style="explain")
    good = "The answer is **1897** [S1]. The evidence says it was founded in 1897."
    old = rt.generate_looped
    calls = []

    def fake(src, loops=2):
        calls.append((src, loops))
        return good

    rt.generate_looped = fake
    os.environ["REBAR_ANSWER_BACKEND"] = "looped"
    try:
        out = compose_web_result(result, style="explain")
        expected = good + "\n\n" + render_answer_sources(result)
        gate("looped backend returns prose + sources", out.prose == expected and out.source == "looped",
             (out.source, repr(out.prose)[:120]))
        gate("looped prompt = packet serialization, loops from length",
             bool(calls) and calls[0][0] == serialize_prompt(packet)
             and calls[0][1] == loops_for_length(packet.length), calls[:1])

        rt.generate_looped = lambda src, loops=2: "The answer is **1900** [S1]. Wrong."
        out2 = compose_web_result(result, style="explain")
        gate("looped gate failure falls back to card",
             out2.source == "card_fallback" and out2.prose == render_answer_card(result),
             out2.source)

        def boom(src, loops=2):
            raise FileNotFoundError("missing weights")

        rt.generate_looped = boom
        out3 = compose_web_result(result, style="explain")
        gate("looped unavailable falls back to card",
             out3.source == "card_fallback" and "unavailable" in (out3.fallback_reason or ""),
             out3.fallback_reason)
    finally:
        rt.generate_looped = old
        os.environ.pop("REBAR_ANSWER_BACKEND", None)


def test_centralization_imports():
    allowed = {
        "answer_head.py", "answer_verify.py", "web_ircot.py",
        "web_answer_generator.py",
    }
    offenders = []
    for name in sorted(os.listdir(HERE)):
        if not name.endswith(".py") or name.endswith("_test.py") or name in allowed:
            continue
        text = open(os.path.join(HERE, name), encoding="utf-8").read()
        if re.search(r"^\s*(?:from|import)\s+organ\.web_answer_generator\b"
                     r"|^\s*from\s+\.web_answer_generator\b", text, re.M):
            offenders.append(name)
    gate("no generator imports outside answer head/legacy adapter", not offenders, offenders)


def test_no_torch_import_on_card_path():
    code = (
        "import sys; sys.path.insert(0, %r);"
        "from organ.answer_head import compose_web_result;"
        "r = {'answer':'1897','final_question':'q','confidence':'high',"
        "'evidence':[{'text':'founded in 1897','citation':'S1','title':'t','url':'u'}],"
        "'sources':[{'index':1,'title':'t','url':'u'}]};"
        "out = compose_web_result(r, backend='card');"
        "print('TORCH', 'torch' in sys.modules, bool(out.prose))" % ROOT
    )
    env = dict(os.environ)
    env["REBAR_ANSWER_HEAD"] = "1"
    env["REBAR_WEB_ANSWER_GENERATOR"] = "0"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    out = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    gate("card path loads no torch", out == "TORCH False True", out)


if __name__ == "__main__":
    test_card_parity()
    test_generator_parity_and_gates()
    test_flag_off_still_legacy()
    test_default_is_on()
    test_flag_on_uses_head()
    test_looped_backend()
    test_centralization_imports()
    test_no_torch_import_on_card_path()
    print("ANSWER-HEAD-TESTS %s fails=%d" % ("PASS" if not fails else "FAIL", fails))
    sys.exit(1 if fails else 0)
