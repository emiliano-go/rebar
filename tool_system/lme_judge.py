#!/usr/bin/env python3
"""LongMemEval judge harness: official prompts, pluggable backend, proxy fallback.

The official LongMemEval evaluation is an LLM judge, not exact match
(``src/evaluation/evaluate_qa.py`` in xiaowu0162/LongMemEval, pinned at
commit 9e0b455f4ef0e2ab8f2e582289761153549043fc).  This module ports that
script's per-type answer-check prompts and its yes/no contract verbatim, and
adds the pieces the official script leaves to the caller:

* a backend interface, so the judge can be an OpenAI-compatible API (the
  official gpt-4o path, or a local vLLM/Ollama server) or a deterministic
  local proxy;
* a conservative local proxy for machines with no judge model available.
  It is an approximation, never presented as the official judge: it says
  yes only when the gold answer appears in the response (or, for an
  abstention case, when the response is an explicit refusal);
* per-type accuracy beside the EM/F1 summary, plus Cohen's kappa against
  the deterministic EM/abstention labels on a stratified sample, so the
  proxy's agreement is measured instead of assumed.

The official judge model is not bundled.  Without ``OPENAI_API_KEY`` (or a
local OpenAI-compatible server) only the proxy can run, and every report it
produces says so.

Config (environment):
  REBAR_LME_JUDGE_BACKEND   none | local | api        (default none)
  REBAR_LME_JUDGE_MODEL     judge model id           (default gpt-4o-2024-08-06)
  REBAR_LME_JUDGE_BASE_URL  OpenAI-compatible root   (default https://api.openai.com/v1)
  REBAR_LME_JUDGE_API_KEY   key; falls back to OPENAI_API_KEY
  REBAR_LME_JUDGE_TIMEOUT   request timeout seconds   (default 60)
  REBAR_LME_JUDGE_RETRIES   retries on transport error (default 2)

The CLI integration lives in ``qa_bench.py``:
  python3 qa_bench.py --judge local
  python3 qa_bench.py --judge api --judge-model gpt-4o-2024-08-06
"""
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

# The official source this port was taken from.  Kept in the result so a
# report can name what it is reproducing instead of "the judge".
OFFICIAL_SOURCE = {
    "repo": "https://github.com/xiaowu0162/LongMemEval",
    "file": "src/evaluation/evaluate_qa.py",
    "commit": "9e0b455f4ef0e2ab8f2e582289761153549043fc",
}

# model_zoo from the official script: short name -> (model id, source).
OFFICIAL_MODEL_ZOO = {
    "llama-3.1-70b-instruct": ("meta-llama/Meta-Llama-3.1-70B-Instruct", "local"),
    "gpt-4o-mini": ("gpt-4o-mini-2024-07-18", "openai"),
    "gpt-4o": ("gpt-4o-2024-08-06", "openai"),
}
OFFICIAL_DEFAULT_MODEL = OFFICIAL_MODEL_ZOO["gpt-4o"][0]

# Verbatim from evaluate_qa.py.  Do not "improve" the wording: the judge is
# the measuring instrument and a paraphrase is a different instrument.
_PROMPT_GENERIC = (
    "I will give you a question, a correct answer, and a response from a "
    "model. Please answer yes if the response contains the correct answer. "
    "Otherwise, answer no. If the response is equivalent to the correct "
    "answer or contains all the intermediate steps to get the correct "
    "answer, you should also answer yes. If the response only contains a "
    "subset of the information required by the answer, answer no. \n\n"
    "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_PROMPT_TEMPORAL = (
    "I will give you a question, a correct answer, and a response from a "
    "model. Please answer yes if the response contains the correct answer. "
    "Otherwise, answer no. If the response is equivalent to the correct "
    "answer or contains all the intermediate steps to get the correct "
    "answer, you should also answer yes. If the response only contains a "
    "subset of the information required by the answer, answer no. In "
    "addition, do not penalize off-by-one errors for the number of days. If "
    "the question asks for the number of days/weeks/months, etc., and the "
    "model makes off-by-one errors (e.g., predicting 19 days when the answer "
    "is 18), the model's response is still correct. \n\n"
    "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_PROMPT_KNOWLEDGE_UPDATE = (
    "I will give you a question, a correct answer, and a response from a "
    "model. Please answer yes if the response contains the correct answer. "
    "Otherwise, answer no. If the response contains some previous "
    "information along with an updated answer, the response should be "
    "considered as correct as long as the updated answer is the required "
    "answer.\n\n"
    "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_PROMPT_PREFERENCE = (
    "I will give you a question, a rubric for desired personalized response, "
    "and a response from a model. Please answer yes if the response "
    "satisfies the desired response. Otherwise, answer no. The model does "
    "not need to reflect all the points in the rubric. The response is "
    "correct as long as it recalls and utilizes the user's personal "
    "information correctly.\n\n"
    "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_PROMPT_ABSTENTION = (
    "I will give you an unanswerable question, an explanation, and a "
    "response from a model. Please answer yes if the model correctly "
    "identifies the question as unanswerable. The model could say that the "
    "information is incomplete, or some other information is given but the "
    "asked information is not.\n\n"
    "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? "
    "Answer yes or no only."
)

# question type -> prompt template, exactly the official branches.
PROMPTS = {
    "single-session-user": _PROMPT_GENERIC,
    "single-session-assistant": _PROMPT_GENERIC,
    "multi-session": _PROMPT_GENERIC,
    "temporal-reasoning": _PROMPT_TEMPORAL,
    "knowledge-update": _PROMPT_KNOWLEDGE_UPDATE,
    "single-session-preference": _PROMPT_PREFERENCE,
}


def official_prompt(task, question, answer, response, abstention=False):
    """The official get_anscheck_prompt contract, including its failures.

    Unknown question types raise ``NotImplementedError`` exactly as the
    official script does; a harness that silently invented a prompt for a
    new type would be measuring something else.
    """
    if abstention:
        return _PROMPT_ABSTENTION.format(question, answer, response)
    if task not in PROMPTS:
        raise NotImplementedError(task)
    return PROMPTS[task].format(question, answer, response)


def parse_official_label(text):
    """The official label rule: ``'yes' in response.lower()``.

    The substring rule is kept as-is (including its quirk that "yesterday"
    contains "yes"); a stricter parser would be a different judge.
    """
    return "yes" in str(text or "").lower()


# ---- preference proxy --------------------------------------------------
#
# The official preference judge is an LLM given the gold rubric. The
# conservative local judge below compares the gold answer as a substring,
# which for a preference case is the whole rubric - a contract no honest
# answer can meet. So preference gets its own deterministic approximation:
# split the rubric into criteria and keep their polarity, drop the rubric's
# framing words, and require the answer to cover enough of a positive
# criterion's content terms while not pushing an avoided one without a
# steering cue. It is an approximation exactly like the rest of the local
# judge, and it says so through the same approximation flag.

_PREF_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Framing words of a rubric sentence, not its content: "the user would
# prefer responses that ..." says nothing about what is preferred.
_PREF_BOILER = frozenset("""
user users response responses prefer prefers preferred preferring would might
may could should appreciate interested suggestion suggestions suggest please
answer correct rubric model information personal personalized utilize utilizes
utilizing mention mentions mentioned previous existing recent recently account
specific specifically particular particularly especially generally generic
vague related relation relevant take takes taking build builds building
highlight highlights incorporate incorporates consider considers providing
provide provides focus focuses focusing aspect aspects element elements
feature features detail details thing things idea ideas way ways helpful
useful based them they their there this that these those with from into
about your you it its is are be been being was were will can not no
of or the as such to have has had which for while her his she he we us our
at by an a and but if when where who whom whose why how all any some more
most other others own same than too very just only also both each few many
much neither nor now once so then through under until up down out off over
again further here in on per via
""".split())

_PREF_NEG_CUE = re.compile(
    r"\b(?:skip|avoid|steer away|stay away|don'?t|do not|not|instead of|"
    r"rather than|no need)\b", re.I)

# A rubric states the negative side in several ordinary ways ("would not
# prefer", "would rather not", "does not want", "should avoid").  The list
# stays general English so a new rubric phrasing needs no new table.
_PREF_NEG_PAT = re.compile(
    r"\b(?:would|might|may|could|does|do|is|are)\s+(?:not|n't)\s+"
    r"(?:prefer|be interested|interested|want|like|appreciate|enjoy|"
    r"care about|need)\b"
    r"|\bwould\s+rather\s+not\b|\bavoid\b|\bnot\s+(?:prefer|interested)\b",
    re.I)

_PREF_QSTOP = frozenset(
    "can you please give some any what how do does the a an for me my i about "
    "more could would should".split())


def _pref_stem(tok):
    """Crude symmetric stem, the same shape the profile miner uses.

    Folding inflections matters for a judge too: "baking" and "bake",
    "using" and "use" are one concept, and a judge that calls them different
    words under-credits an honest paraphrase.
    """
    t = str(tok or "").lower()
    for suf in ("ing", "edly", "ed", "ly", "est", "er", "es", "s"):
        if len(t) >= (4 if suf == "s" else 5) and t.endswith(suf):
            t = t[:-len(suf)]
            break
    if len(t) >= 3 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 3 and t[-1] == t[-2] and t[-1].isalpha():
        t = t[:-1]
    return t[:5]


def _pref_terms(text):
    return tuple(dict.fromkeys(
        _pref_stem(w) for w in _PREF_WORD.findall(str(text or "").lower())
        if len(w) > 1 and w not in _PREF_BOILER))


def _pref_soft(a, b):
    return a == b or (len(a) >= 4 and len(b) >= 4
                     and (a.startswith(b) or b.startswith(a)))


def _pref_overlap(xs, ys):
    return {x for x in xs if any(_pref_soft(x, y) for y in ys)}


def _pref_entities(text):
    out = []
    for m in re.finditer(r"(?<![\w'])[A-Z][\w&+.'-]*(?:\s+[A-Z][\w&+.'-]*)*",
                         str(text or "")):
        phrase = m.group(0).strip()
        if len(phrase) > 1 and phrase.lower() not in {
                "i", "the", "they", "their", "this", "that", "it"}:
            out.append(phrase)
    return tuple(dict.fromkeys(out))


def split_preference_rubric(rubric):
    """Rubric text -> [{text, polarity, terms, entities}]."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", str(rubric or "")):
        sent = sent.strip()
        if len(sent.split()) < 3:
            continue
        low = sent.lower()
        if _PREF_NEG_PAT.search(low):
            polar = -1
        elif re.search(r"\b(?:would|might|may|could) (?:prefer|appreciate|"
                       r"be interested|like)", low) or "preferred" in low:
            polar = +1
        else:
            polar = 0
        out.append({"text": sent, "polarity": polar,
                    "terms": _pref_terms(sent),
                    "entities": _pref_entities(sent)})
    return out


def _pref_covered(crit, a_stems, a_low, need_frac=0.5):
    """Does the answer address this criterion's content?

    A criterion counts as addressed when the answer covers at least
    ``need_frac`` of its content terms.  A named entity alone is not enough:
    dropping a place or product name satisfies no rubric sentence unless the
    answer also says something about it, so an entity hit must come with at
    least one term hit.  This is still a lexical approximation - it can
    credit the wrong paraphrase - and every report must say so.
    """
    terms = set(crit["terms"])
    ent = any(e.lower() in a_low for e in crit["entities"])
    if not terms:
        return bool(crit["entities"]) and ent
    hits = _pref_overlap(terms, a_stems)
    if len(hits) >= max(1, int(need_frac * len(terms) + 0.999)):
        return True
    return ent and bool(hits)


def preference_proxy(question, rubric, answer):
    """Score one preference answer; separate, named measurements.

    Deliberately conservative about what it can claim: term overlap is not
    satisfaction, so every report using it must label it an approximation.

    The pass contract follows the official preference prompt: the answer
    does not have to reflect every rubric point, but it has to address at
    least one positive criterion, must not push something a negative
    criterion steers away from (unless it names it as something to avoid),
    and must be about the question.  ``criteria`` carries the per-criterion
    verdicts so a failure can be read instead of guessed at.
    """
    crit = split_preference_rubric(rubric)
    a_stems = {_pref_stem(w)
               for w in _PREF_WORD.findall(str(answer or "").lower())}
    a_low = str(answer or "").lower()
    pos = [c for c in crit if c["polarity"] >= 0]
    neg = [c for c in crit if c["polarity"] < 0]
    pos_cov = [c for c in pos if _pref_covered(c, a_stems, a_low)]
    steered = bool(_PREF_NEG_CUE.search(a_low))
    violations = [c for c in neg
                  if _pref_covered(c, a_stems, a_low) and not steered]
    q_stems = {_pref_stem(w)
               for w in _PREF_WORD.findall(str(question or "").lower())
               if w not in _PREF_QSTOP}
    q_hits = _pref_overlap(q_stems, a_stems) if q_stems else set()
    answered = (bool(q_stems) and bool(q_hits)
                and len(str(answer or "").split()) >= 12)
    criteria = []
    for c in crit:
        hit = _pref_covered(c, a_stems, a_low)
        criteria.append({
            "text": c["text"], "polarity": c["polarity"], "hit": hit,
            "violation": bool(hit and c["polarity"] < 0 and not steered),
            "missing": sorted(set(c["terms"]) - _pref_overlap(
                set(c["terms"]), a_stems)),
        })
    return {
        "rubric_criteria": len(crit),
        "positive": len(pos),
        "covered_positive": len(pos_cov),
        "coverage": (len(pos_cov) / len(pos)) if pos else 0.0,
        "violations": len(violations),
        "question_terms_hit": len(q_hits),
        "answers_question": answered,
        "pass": bool(pos_cov) and not violations and answered,
        "criteria": criteria,
    }


# ---- backends ----------------------------------------------------------

class JudgeBackend:
    """A judge backend turns one official prompt into a raw yes/no answer."""

    name = "base"
    model = None
    approximation = False

    def label(self, prompt, context=None):
        raise NotImplementedError

    def describe(self):
        return {"backend": self.name, "model": self.model,
                "approximation": bool(self.approximation)}


class ConservativeLocalJudge(JudgeBackend):
    """Deterministic no-model fallback; an approximation, never official.

    Answerable: yes only when the whole normalized gold answer appears as a
    token subsequence of the response.  Abstention: yes only for an explicit
    refusal.  Anything uncertain is no, so the proxy under-credits rather
    than inventing agreement.
    """

    name = "local"
    model = "local-conservative-v1"
    approximation = True

    _ARTICLES = re.compile(r"\b(a|an|the)\b")
    _REFUSAL = re.compile(
        r"\b(?:i (?:do not|don't|can't|cannot|am not|'m not|have no)|"
        r"not enough information|insufficient information|no information|"
        r"unanswerable|unknown)\b", re.I)

    @staticmethod
    def _norm(text):
        s = str(text or "").lower()
        s = ConservativeLocalJudge._ARTICLES.sub(" ", s)
        s = re.sub(r"[^a-z0-9 ]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def is_refusal(self, pred):
        raw = str(pred or "").strip()
        if not raw:
            return False
        if self._REFUSAL.search(raw):
            return True
        n = self._norm(raw)
        return any(p in n for p in (
            "not enough information", "don t have enough information",
            "do not have enough information", "cannot answer",
            "can t answer", "don t know", "do not know", "no information about",
        ))

    def contains_gold(self, pred, gold):
        g = self._norm(gold).split()
        p = self._norm(pred).split()
        if not g or len(g) > len(p):
            return False
        return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))

    def label(self, prompt, context=None):
        ctx = context or {}
        pred = ctx.get("pred", "")
        if ctx.get("abstention"):
            return "yes" if self.is_refusal(pred) else "no"
        case = ctx.get("case") or {}
        if case.get("question_type") == "single-session-preference":
            # A rubric is not a gold string: the substring contract above
            # would say no to every honest answer. Judge it on rubric
            # coverage instead, still as a labelled approximation.
            got = preference_proxy(case.get("question", ""),
                                   case.get("answer") or ctx.get("gold", ""),
                                   pred)
            return "yes" if got["pass"] else "no"
        gold = ctx.get("gold", "")
        if self.contains_gold(pred, gold):
            return "yes"
        # A gold that declares its own alternative answers ("7 days. 8 days
        # (including the last day) is also acceptable.") is satisfied by the
        # declared alternative. Checking only the whole gold string made the
        # local proxy say "no" to a response of "7 days" - the official
        # judge prompt explicitly accepts an equivalent answer - so the
        # proxy follows the same declared alternatives the headline EM
        # reports as em_alt. This widens no answer beyond what the gold
        # itself declares.
        try:
            from longmemeval_run import gold_refs
        except Exception:
            gold_refs = None
        if gold_refs is not None:
            for ref in gold_refs(gold):
                if self.contains_gold(pred, ref):
                    return "yes"
        return "no"


def _http_post(url, payload, headers, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OpenAICompatBackend(JudgeBackend):
    """The official chat-completions call, against any compatible endpoint.

    Same request shape as evaluate_qa.py: one user message, n=1,
    temperature=0, max_tokens=10.  ``transport`` is injectable so tests never
    touch the network.
    """

    name = "api"

    def __init__(self, model=None, base_url=None, api_key=None, timeout=None,
                 retries=None, transport=None):
        self.model = model or os.environ.get(
            "REBAR_LME_JUDGE_MODEL", OFFICIAL_DEFAULT_MODEL)
        self.base_url = (base_url or os.environ.get(
            "REBAR_LME_JUDGE_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = (api_key or os.environ.get("REBAR_LME_JUDGE_API_KEY")
                        or os.environ.get("OPENAI_API_KEY") or "")
        self.timeout = float(timeout if timeout is not None
                             else os.environ.get("REBAR_LME_JUDGE_TIMEOUT", 60))
        self.retries = int(retries if retries is not None
                           else os.environ.get("REBAR_LME_JUDGE_RETRIES", 2))
        self.transport = transport or _http_post
        self.approximation = False

    def payload(self, prompt):
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "n": 1,
            "temperature": 0,
            "max_tokens": 10,
        }

    def label(self, prompt, context=None):
        url = self.base_url + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        last = None
        for attempt in range(max(0, self.retries) + 1):
            try:
                reply = self.transport(url, self.payload(prompt), headers,
                                       self.timeout)
                return reply["choices"][0]["message"]["content"]
            except Exception as exc:  # transport/HTTP/shape: retry, then raise
                last = exc
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("judge request failed: %s: %s"
                           % (type(last).__name__, last))


def make_backend(name=None, model=None, base_url=None, api_key=None,
                 transport=None):
    """Build a backend from an explicit name or the environment.

    ``none`` returns None.  ``api`` can point at a local model server by
    setting a local base URL (for example http://localhost:8001/v1), which is
    the "local model" path; ``local`` is the no-model proxy.
    """
    name = (name or os.environ.get("REBAR_LME_JUDGE_BACKEND") or "none").lower()
    if name in ("none", "off", ""):
        return None
    if name == "local":
        return ConservativeLocalJudge()
    if name == "api":
        return OpenAICompatBackend(model=model, base_url=base_url,
                                   api_key=api_key, transport=transport)
    raise ValueError("unknown judge backend %r" % name)


# ---- harness -----------------------------------------------------------

class JudgeHarness:
    """Official prompt + one backend + the official label contract."""

    def __init__(self, backend):
        if backend is None:
            raise ValueError("JudgeHarness needs a backend")
        self.backend = backend

    def prompt_for(self, case, pred, abstention=None):
        qid = str(case.get("question_id") or "")
        if abstention is None:
            abstention = "_abs" in qid
        return official_prompt(case.get("question_type"), case.get("question"),
                               case.get("answer"), pred,
                               abstention=bool(abstention))

    def judge(self, case, pred, abstention=None):
        """Return one judge record; never raises for a backend failure."""
        qid = str(case.get("question_id") or "")
        if abstention is None:
            abstention = "_abs" in qid
        rec = {
            "qid": qid, "abst": bool(abstention),
            "label": None, "raw": None, "error": None,
            "prompt_sha256": None,
        }
        rec.update(self.backend.describe())
        try:
            prompt = self.prompt_for(case, pred, abstention)
            rec["prompt_sha256"] = hashlib.sha256(
                prompt.encode("utf-8")).hexdigest()
            raw = self.backend.label(prompt, {
                "case": case, "pred": pred, "gold": case.get("answer"),
                "abstention": bool(abstention),
            })
            rec["raw"] = raw
            rec["label"] = parse_official_label(raw)
        except Exception as exc:
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        return rec


# ---- reporting ---------------------------------------------------------

def _case_from_row(row):
    return {
        "question_id": row.get("base_qid") or row.get("qid"),
        "question_type": row.get("type"),
        "question": row.get("question"),
        "answer": row.get("gold"),
    }


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def judge_rows(rows, harness, sample=None):
    """Judge rows and return (copies with judge fields, per-type summary).

    The EM/F1/gold fields are copied untouched; the judge only adds keys.
    """
    judged = []
    for row in rows:
        case = _case_from_row(row)
        if not case.get("question"):
            # Rows written before the question was carried in the row cannot
            # be judged honestly; report them unjudged instead of prompting
            # the judge with "None".
            rec = {"qid": case.get("question_id"), "abst": bool(row.get("abst")),
                   "label": None, "raw": None,
                   "error": "no question text in row", "prompt_sha256": None,
                   "backend": harness.backend.name,
                   "model": harness.backend.model,
                   "approximation": harness.backend.approximation}
        else:
            rec = harness.judge(case, row.get("pred", ""),
                                abstention=row.get("abst"))
        out = dict(row)
        if (case.get("question_type") == "single-session-preference"
                and case.get("question")):
            rb = preference_proxy(case["question"], case.get("answer"),
                                  row.get("pred", ""))
            out["rubric_pass"] = int(bool(rb["pass"]))
            out["rubric_coverage"] = rb["coverage"]
            out["rubric_violations"] = rb["violations"]
            out["rubric_criteria_hit"] = rb["covered_positive"]
            out["rubric_criteria_total"] = rb["positive"]
            out["rubric_answers_question"] = bool(rb["answers_question"])
            out["rubric_criteria"] = rb["criteria"]
        out["judge_label"] = rec["label"]
        out["judge_raw"] = rec["raw"]
        out["judge_error"] = rec["error"]
        out["judge_backend"] = rec["backend"]
        out["judge_model"] = rec["model"]
        out["judge_approximation"] = rec["approximation"]
        out["judge_prompt_sha256"] = rec["prompt_sha256"]
        judged.append(out)
    return judged, summarise(judged, harness.backend.describe(), sample=sample)


def summarise(rows, backend=None, sample=None):
    """Judge accuracy per type, overall, and the abstention split.

    Per type the denominator is answerable rows, the same rows EM/F1 averages
    over, so the two numbers sit side by side honestly; abstention is its own
    block as in the official protocol.  Rows whose judge errored are counted
    as unjudged and excluded from the denominator, never as wrong.
    """
    backend = backend or {}

    def block(rs):
        usable = [r for r in rs if r.get("judge_label") is not None]
        return {
            "n": len(rs), "judged": len(usable),
            "correct": sum(1 for r in usable if r["judge_label"]),
            "accuracy": _avg([1 if r["judge_label"] else 0 for r in usable]),
            "errors": sum(1 for r in rs if r.get("judge_error")),
        }

    answerable = [r for r in rows if not r.get("abst")]
    abst = [r for r in rows if r.get("abst")]
    per_type = {}
    for r in answerable:
        per_type.setdefault(r.get("type"), []).append(r)
    def rubric_block(rs):
        usable = [r for r in rs if "rubric_pass" in r]
        return {
            "n": len(usable),
            "passed": sum(r["rubric_pass"] for r in usable),
            "accuracy": _avg([r["rubric_pass"] for r in usable]),
            "mean_coverage": _avg([r["rubric_coverage"] for r in usable]),
            "violations": sum(r["rubric_violations"] for r in usable),
            "criteria_hit": sum(r["rubric_criteria_hit"] for r in usable),
            "criteria_total": sum(r["rubric_criteria_total"] for r in usable),
            "answers_question": sum(
                1 for r in usable if r["rubric_answers_question"]),
        }

    out = dict(backend)
    out["source"] = dict(OFFICIAL_SOURCE)
    out["rubric"] = rubric_block(rows)
    out["answerable"] = block(answerable)
    out["abstention"] = block(abst)
    out["per_type"] = {t: block(rs) for t, rs in sorted(per_type.items())}
    out["agreement"] = agreement(rows, sample=sample)
    return out


def _stratified(rows, n, seed=0):
    """Deterministic type-balanced sample, the same idea as qa_bench's."""
    if not n or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_type = {}
    for r in rows:
        by_type.setdefault(r.get("type"), []).append(r)
    for bucket in by_type.values():
        rng.shuffle(bucket)
    picked = []
    order = sorted(by_type, key=str)
    while len(picked) < n:
        progressed = False
        for t in order:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
                progressed = True
        if not progressed:
            break
    return picked


def cohen_kappa(pairs):
    """Cohen's kappa for binary pairs; None when it is undefined."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a) / n
    pb = sum(1 for _, b in pairs if b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1:
        return 1.0 if po >= 1 else 0.0
    return (po - pe) / (1 - pe)


def agreement(rows, sample=None, seed=0):
    """Proxy agreement with the deterministic labels, by type and overall.

    The reference is what this repo already computes without a judge: EM for
    answerable rows and the refusal check for abstention rows.  This measures
    the proxy's calibration against those labels; it is NOT agreement with
    the official GPT-4o judge, which needs an API key and is reported
    separately when it runs.  A stratified sample keeps the estimate cheap.
    """
    usable = [r for r in rows if r.get("judge_label") is not None]
    if sample:
        usable = _stratified(usable, sample, seed=seed)

    def ref(r):
        return int(r.get("em", 0)) if not r.get("abst") else int(r.get("ok", 0))

    def block(rs):
        pairs = [(1 if r["judge_label"] else 0, ref(r)) for r in rs]
        return {
            "n": len(pairs),
            "agreement": _avg([1 if a == b else 0 for a, b in pairs]),
            "kappa": cohen_kappa(pairs),
            "judge_yes": sum(a for a, _ in pairs),
            "ref_yes": sum(b for _, b in pairs),
        }

    per_type = {}
    for r in usable:
        per_type.setdefault(r.get("type"), []).append(r)
    answerable = [r for r in usable if not r.get("abst")]
    abstention = [r for r in usable if r.get("abst")]
    return {
        "reference": "EM (answerable) / refusal (abstention)",
        "sample": sample, "seed": seed,
        "overall": block(usable),
        "answerable": block(answerable),
        "abstention": block(abstention),
        "per_type": {t: block(rs) for t, rs in sorted(per_type.items())},
    }


def print_judge_summary(judge, em_summary=None, stream=None):
    """Print judge accuracy beside EM/F1, per type."""
    import sys
    stream = stream or sys.stdout

    def out(fmt, *args):
        print(fmt % args, file=stream)

    if not judge:
        return
    approx = judge.get("approximation")
    out("JUDGE backend=%s model=%s %s", judge.get("backend"),
        judge.get("model"),
        "APPROXIMATION (not the official judge)" if approx else "official prompt")
    a = judge["answerable"]
    out("  answerable judge acc %.4f (%d/%d judged, %d errors)",
        a["accuracy"], a["judged"], a["n"], a["errors"])
    ab = judge["abstention"]
    out("  abstention judge acc %.4f (%d/%d judged)",
        ab["accuracy"], ab["judged"], ab["n"])
    rb = judge.get("rubric") or {}
    if rb.get("n"):
        out("  preference rubric proxy: acc %.4f (%d/%d) mean coverage "
            "%.4f criteria %d/%d violations %d answers-question %d",
            rb["accuracy"], rb["passed"], rb["n"], rb["mean_coverage"],
            rb["criteria_hit"], rb["criteria_total"], rb["violations"],
            rb["answers_question"])
    em_types = (em_summary or {}).get("per_type", {})
    out("  %-26s %6s %6s %8s %s", "type", "EM", "F1", "judge", "n")
    for t, v in judge["per_type"].items():
        em = em_types.get(t, {})
        out("  %-26s %.4f %.4f   %.4f  %d/%d", t, em.get("em", 0.0),
            em.get("f1", 0.0), v["accuracy"], v["correct"], v["judged"])
    agr = judge.get("agreement") or {}
    overall = agr.get("overall") or {}
    if overall:
        kappa = overall.get("kappa")
        ans = agr.get("answerable") or {}
        absb = agr.get("abstention") or {}
        out("  proxy-vs-%s: overall agreement %.4f kappa %s (%d rows)",
            agr.get("reference"), overall.get("agreement", 0.0),
            "n/a" if kappa is None else "%.4f" % kappa, overall.get("n", 0))
        out("    answerable kappa %s (%d)  abstention kappa %s (%d)",
            "n/a" if ans.get("kappa") is None else "%.4f" % ans["kappa"],
            ans.get("n", 0),
            "n/a" if absb.get("kappa") is None else "%.4f" % absb["kappa"],
            absb.get("n", 0))
    if approx:
        out("  NOTE: the local proxy under-credits paraphrases; it is a "
            "lower bound, not the official accuracy.")
