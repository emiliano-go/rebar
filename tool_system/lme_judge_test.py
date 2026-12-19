#!/usr/bin/env python3
"""lme_judge gates: official prompt port, label contract, backends, report.

The prompt hashes are the port's provenance: they were computed from
xiaowu0162/LongMemEval ``src/evaluation/evaluate_qa.py`` at commit
9e0b455f4ef0e2ab8f2e582289761153549043fc, and a change here means the
measuring instrument changed.  Everything else is synthetic: no API key, no
LongMemEval data and no organ binary is needed.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lme_judge as J  # noqa: E402

FAILS = []
PASSES = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


def row(**kw):
    base = {"index": 0, "qid": "q", "base_qid": "q", "variant": "baseline",
            "seed": 0, "type": "multi-session", "abst": False,
            "question": "Where is the bike?", "gold": "garage",
            "pred": "garage", "em": 1, "f1": 1.0, "ok": 0,
            }
    base.update(kw)
    return base


def case(**kw):
    base = {"question_id": "q1", "question_type": "multi-session",
            "question": "Where is the bike?", "answer": "garage"}
    base.update(kw)
    return base


# ---- official prompt port ---------------------------------------------

# sha256 of the official get_anscheck_prompt output for
# q="What did I name my bike?", answer="The Blue Comet",
# response="You called it the Blue Comet."
PROMPT_HASHES = {
    "single-session-user":
        "385510f15336316871cb5c80c1265cacbaa94a6f5842bc6131d4f170fceb58f2",
    "single-session-assistant":
        "385510f15336316871cb5c80c1265cacbaa94a6f5842bc6131d4f170fceb58f2",
    "multi-session":
        "385510f15336316871cb5c80c1265cacbaa94a6f5842bc6131d4f170fceb58f2",
    "temporal-reasoning":
        "e11a4cb9fb3947db5087485eede3f1f79165202de9c8facb18e7467e373abd4f",
    "knowledge-update":
        "e25305d8cb5b8a354427f1f1053ea8256551a0657bd6ee716ff338a10c74353d",
    "single-session-preference":
        "c198df4f55c7b78f3fe2ee9c22bd64f196c74c2c537e9b2f6177358861972689",
}
ABST_PROMPT_HASH = (
    "93408deb39f539e6f3da7df9855c2f1c890f9c63ffc4e3b0292fc7f09e537a72")


def unit_prompts():
    import hashlib
    q, a, r = ("What did I name my bike?", "The Blue Comet",
              "You called it the Blue Comet.")
    for t, want in PROMPT_HASHES.items():
        got = hashlib.sha256(J.official_prompt(t, q, a, r).encode()).hexdigest()
        gate("prompt for %s matches the official script" % t, got == want, got)
    got = hashlib.sha256(
        J.official_prompt("multi-session", q, a, r,
                          abstention=True).encode()).hexdigest()
    gate("abstention prompt matches the official script",
         got == ABST_PROMPT_HASH, got)
    gate("abstention prompt ignores the question type",
         J.official_prompt("multi-session", q, a, r, abstention=True)
         == J.official_prompt("temporal-reasoning", q, a, r,
                              abstention=True))
    try:
        J.official_prompt("not-a-type", q, a, r)
        unknown = False
    except NotImplementedError:
        unknown = True
    gate("an unknown question type fails as the official script does", unknown)
    gate("the official model zoo is pinned",
         J.OFFICIAL_MODEL_ZOO["gpt-4o"] == ("gpt-4o-2024-08-06", "openai")
         and J.OFFICIAL_DEFAULT_MODEL == "gpt-4o-2024-08-06")


def unit_label():
    gate("yes is accepted", J.parse_official_label("Yes") is True)
    gate("no is rejected", J.parse_official_label("No.") is False)
    gate("the official substring rule is preserved",
         J.parse_official_label("yesterday") is True,
         "official rule is 'yes' in response.lower()")
    gate("an empty reply is no", J.parse_official_label("") is False)


# ---- backends ----------------------------------------------------------

def unit_local():
    judge = J.ConservativeLocalJudge()
    gate("the local proxy is labelled an approximation",
         judge.approximation is True and judge.name == "local")
    gate("a full gold in the response is yes",
         judge.label("", {"pred": "It is in the garage.", "gold": "garage"})
         == "yes")
    gate("a subset of the gold is no",
         judge.label("", {"pred": "the garage", "gold": "blue garage"})
         == "no",
         "conservative: missing 'blue'")
    gate("a paraphrase with no gold is no",
         judge.label("", {"pred": "where you park the car",
                          "gold": "garage"}) == "no")
    gate("an empty response is no",
         judge.label("", {"pred": "", "gold": "garage"}) == "no")
    gate("a refusal counts as correct abstention",
         judge.label("", {"pred": "I don't know.", "abstention": True})
         == "yes")
    gate("a substantive guess fails abstention",
         judge.label("", {"pred": "garage", "abstention": True}) == "no")
    gate("an empty response fails abstention",
         judge.label("", {"pred": "", "abstention": True}) == "no")


def unit_api():
    calls = []

    def transport(url, payload, headers, timeout):
        calls.append((url, payload, headers, timeout))
        return {"choices": [{"message": {"content": "Yes."}}]}

    backend = J.OpenAICompatBackend(
        model="gpt-4o-2024-08-06", base_url="http://judge.local/v1/",
        api_key="k", timeout=5, retries=0, transport=transport)
    raw = backend.label("PROMPT")
    gate("the API backend returns the completion text", raw == "Yes.", raw)
    url, payload, headers, timeout = calls[0]
    gate("the request goes to /chat/completions",
         url == "http://judge.local/v1/chat/completions", url)
    gate("the request shape matches the official call",
         payload == {"model": "gpt-4o-2024-08-06",
                     "messages": [{"role": "user", "content": "PROMPT"}],
                     "n": 1, "temperature": 0, "max_tokens": 10}, payload)
    gate("the key is sent as a bearer token",
         headers.get("Authorization") == "Bearer k", headers)
    gate("the timeout is passed to the transport", timeout == 5, timeout)

    def down(*_a, **_k):
        raise RuntimeError("connection refused")

    bad = J.OpenAICompatBackend(base_url="http://x/v1", retries=0,
                                transport=down)
    try:
        bad.label("p")
        raised = False
    except RuntimeError as exc:
        raised = "connection refused" in str(exc)
    gate("a transport failure is reported, not swallowed", raised)


def unit_factory():
    gate("backend none is no harness", J.make_backend("none") is None)
    gate("backend local builds the proxy",
         isinstance(J.make_backend("local"), J.ConservativeLocalJudge))
    gate("backend api builds the API backend",
         isinstance(J.make_backend("api", api_key="k",
                                   transport=lambda *a: {}),
                    J.OpenAICompatBackend))
    try:
        J.make_backend("bogus")
        unknown = False
    except ValueError:
        unknown = True
    gate("an unknown backend name is refused", unknown)


# ---- harness and report -----------------------------------------------

def unit_harness():
    h = J.JudgeHarness(J.ConservativeLocalJudge())
    rec = h.judge(case(), "in the garage")
    gate("the harness records the label and backend",
         rec["label"] is True and rec["backend"] == "local"
         and rec["approximation"] is True, rec)
    gate("the harness records a prompt digest, not a fake model",
         len(rec["prompt_sha256"] or "") == 64, rec["prompt_sha256"])
    abs_rec = h.judge(case(question_id="q1_abs"), "I don't know.")
    gate("an _abs id selects the abstention prompt",
         abs_rec["abst"] is True and abs_rec["label"] is True, abs_rec)

    class Broken(J.JudgeBackend):
        name, model = "broken", "none"

        def label(self, prompt, context=None):
            raise RuntimeError("model down")

    rec = J.JudgeHarness(Broken()).judge(case(), "x")
    gate("a backend failure becomes an unjudged record",
         rec["label"] is None and "model down" in (rec["error"] or ""), rec)
    rec = h.judge(case(question_type="not-a-type"), "x")
    gate("an unknown type is an error record, not an invented prompt",
         rec["label"] is None and "NotImplementedError" in (rec["error"] or ""),
         rec)

    def transport(*_a):
        return {"choices": [{"message": {"content": "no"}}]}

    api = J.JudgeHarness(J.OpenAICompatBackend(
        model="m", base_url="http://x/v1", api_key="k", retries=0,
        transport=transport))
    rec = api.judge(case(), "x")
    gate("the API harness is not labelled an approximation",
         rec["approximation"] is False and rec["label"] is False, rec)


def unit_rows():
    rows = [
        row(qid="a", base_qid="a", type="multi-session", em=1, f1=1.0,
            gold="garage", pred="garage"),
        row(qid="b", base_qid="b", type="multi-session", em=0, f1=0.0,
            gold="garage", pred="kitchen"),
        row(qid="c_abs", base_qid="c_abs", type="multi-session", abst=True,
            ok=1, em=0, f1=0.0, gold="no", pred="I don't know."),
        row(qid="d", base_qid="d", type="temporal-reasoning", em=1, f1=0.5,
            gold="18 days", pred="18 days"),
    ]
    before = [(r["em"], r["f1"], r["gold"]) for r in rows]
    judged, summary = J.judge_rows(rows, J.JudgeHarness(
        J.ConservativeLocalJudge()))
    gate("judging never changes EM, F1 or gold",
         [(r["em"], r["f1"], r["gold"]) for r in judged] == before,
         [(r["em"], r["f1"], r["gold"]) for r in judged])
    gate("judging never mutates the input rows",
         all("judge_label" not in r for r in rows))
    gate("every type appears in the judge summary",
         set(summary["per_type"]) == {"multi-session",
                                      "temporal-reasoning"},
         summary["per_type"])
    gate("the answerable block excludes abstention",
         summary["answerable"]["n"] == 3, summary["answerable"])
    gate("abstention is reported separately",
         summary["abstention"]["n"] == 1
         and summary["abstention"]["correct"] == 1, summary["abstention"])
    gate("the summary names the official source",
         summary["source"]["commit"].startswith("9e0b455"), summary["source"])
    missing = [row(qid="m", base_qid="m", question=None, em=1, f1=1.0)]
    judged_missing, _ = J.judge_rows(missing, J.JudgeHarness(
        J.ConservativeLocalJudge()))
    gate("a row without question text is unjudged, not prompted as None",
         judged_missing[0]["judge_label"] is None
         and "no question text" in (judged_missing[0]["judge_error"] or "")
         and judged_missing[0]["em"] == 1
         and judged_missing[0]["f1"] == 1.0, judged_missing[0])


def unit_summary_math():
    rows = [
        row(type="t1", judge_label=True, em=1),
        row(type="t1", judge_label=False, em=0),
        row(type="t1", abst=True, judge_label=True, ok=1),
        row(type="t2", judge_label=None, judge_error="boom", em=1),
        row(type="t2", judge_label=True, em=0),
    ]
    s = J.summarise(rows, {"backend": "test", "model": "m",
                          "approximation": False})
    a = s["answerable"]
    gate("unjudged rows are excluded from the denominator",
         a["n"] == 4 and a["judged"] == 3 and a["errors"] == 1, a)
    gate("per-type judge accuracy averages judged rows only",
         abs(s["per_type"]["t1"]["accuracy"] - 0.5) < 1e-9,
         s["per_type"]["t1"])
    gate("abstention accuracy is its own block",
         s["abstention"]["accuracy"] == 1.0, s["abstention"])


def unit_agreement():
    pairs = [(1, 1), (1, 0), (0, 1), (0, 0)]
    gate("kappa is zero when agreement is chance",
         abs(J.cohen_kappa(pairs)) < 1e-12, J.cohen_kappa(pairs))
    gate("kappa is one for perfect agreement",
         J.cohen_kappa([(1, 1), (0, 0), (1, 1)]) == 1.0)
    gate("kappa matches its definition",
         abs(J.cohen_kappa([(1, 1), (1, 0), (1, 0), (0, 0), (0, 0)])
             - 0.2857142857142857) < 1e-9)
    gate("kappa is undefined for no pairs", J.cohen_kappa([]) is None)

    rows = [
        row(type="t1", judge_label=True, em=1),
        row(type="t1", judge_label=False, em=0),
        row(type="t2", judge_label=False, em=1),
        row(type="t2", abst=True, judge_label=True, ok=1),
        row(type="t2", abst=True, judge_label=False, ok=0),
        row(type="t2", judge_label=None, judge_error="x", em=1),
    ]
    a = J.agreement(rows)
    gate("agreement pairs every judged row",
         a["overall"]["n"] == 5, a["overall"])
    gate("agreement reports kappa against EM/refusal",
         abs(a["overall"]["kappa"] - 0.6153846153846154) < 1e-9,
         a["overall"])
    gate("answerable kappa is reported separately",
         abs(a["answerable"]["kappa"] - 0.4) < 1e-9, a["answerable"])
    gate("abstention kappa is reported separately",
         a["abstention"]["kappa"] == 1.0 and a["abstention"]["n"] == 2,
         a["abstention"])
    gate("unjudged rows are not paired",
         a["per_type"]["t2"]["n"] == 3, a["per_type"]["t2"])
    sampled1 = J.agreement(rows, sample=2, seed=3)
    sampled2 = J.agreement(rows, sample=2, seed=3)
    gate("the stratified agreement sample is deterministic",
         sampled1 == sampled2 and sampled1["overall"]["n"] == 2,
         sampled1["overall"])


def unit_print():
    h = J.JudgeHarness(J.ConservativeLocalJudge())
    judged, summary = J.judge_rows([row()], h)
    buf = io.StringIO()
    J.print_judge_summary(summary, {"per_type": {"multi-session": {
        "em": 1.0, "f1": 1.0}}}, stream=buf)
    text = buf.getvalue()
    gate("the report prints EM/F1 beside the judge accuracy",
         "EM" in text and "F1" in text and "judge" in text
         and "1.0000" in text, text)
    gate("the report labels the local proxy as an approximation",
         "APPROXIMATION" in text, text)


def unit_rubric():
    """The rubric proxy: criterion detail, entity-only, polarity, report."""
    rubric = ("The user would prefer suggestions of photography gear that "
              "can enhance their photography experience. They may not "
              "prefer suggestions of other brands' equipment.")
    question = "Can you suggest some accessories for my photography setup?"
    tailored = ("For your photography setup I'd add a Sony-compatible lens "
                "and lighting gear that enhances the photography experience "
                "you already have.")
    generic = "Here are some popular accessories you could buy anywhere."
    good = J.preference_proxy(question, rubric, tailored)
    bad = J.preference_proxy(question, rubric, generic)
    gate("rubric proxy passes an answer that uses the rubric content",
         good["pass"] is True, good)
    gate("rubric proxy rejects a generic answer", bad["pass"] is False, bad)
    gate("rubric proxy reports one verdict per criterion",
         len(good["criteria"]) == good["rubric_criteria"]
         == len(J.split_preference_rubric(rubric)), good["criteria"])
    gate("rubric proxy names the terms an unmet criterion still misses",
         any(c["missing"] for c in bad["criteria"]), bad["criteria"])
    # An entity alone is a name-drop, not an answer: the criterion's content
    # words must also appear.
    named = J.preference_proxy(
        question, rubric,
        "Sony is a brand, and this sentence says nothing about the rest.")
    gate("a named entity alone does not satisfy a criterion",
         named["pass"] is False, named)
    # Pushing the negative side without a steering cue is a violation.
    pushed = J.preference_proxy(
        question, rubric,
        "I'd buy other brands' equipment for your photography gear because "
        "photography experience comes from variety.")
    steered = J.preference_proxy(
        question, rubric,
        "I'd skip other brands' equipment and pick photography gear that "
        "enhances your photography experience.")
    gate("pushing an avoided criterion is a violation",
         pushed["violations"] >= 1 and pushed["pass"] is False, pushed)
    gate("naming it as something to skip is not a violation",
         steered["violations"] == 0, steered)
    # The harness carries the same measurement on the row and in the report.
    rows = [row(qid="p1", base_qid="p1", type="single-session-preference",
                question=question, gold=rubric, pred=tailored, em=0, f1=0.0)]
    judged, summary = J.judge_rows(rows, J.JudgeHarness(
        J.ConservativeLocalJudge()))
    rb = summary["rubric"]
    gate("judge rows carry the rubric verdict beside the judge label",
         judged[0]["rubric_pass"] == 1
         and judged[0]["rubric_criteria_total"] >= 1, judged[0])
    gate("the judge summary aggregates the rubric block",
         rb["n"] == 1 and rb["passed"] == 1 and rb["accuracy"] == 1.0
         and rb["criteria_total"] >= 1, rb)
    out = io.StringIO()
    J.print_judge_summary(summary, stream=out)
    gate("the report prints the rubric accuracy",
         "preference rubric proxy" in out.getvalue(), out.getvalue()[-400:])


def main():
    print("lme_judge unit gates")
    unit_prompts()
    unit_label()
    unit_local()
    unit_api()
    unit_factory()
    unit_harness()
    unit_rows()
    unit_summary_math()
    unit_agreement()
    unit_rubric()
    unit_print()
    print("LME-JUDGE-TEST-DONE %d pass, %d fail"
          % (len(PASSES), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
