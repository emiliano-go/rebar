#!/usr/bin/env python3
"""LongMemEval (oracle slice) harness library and serial runner.

One case owns one directory: ``<work>/qa_<n>/{data,organ,docs}``.  Sessions
are written as dated markdown documents and ingested with one folder call
(sequential ingest calls lose the earlier documents in the current docs
layer), and the organ archive lives beside the documents instead of inside
the tree that is ingested (the old layout re-ingested the archive into
itself on the second ingest: 22 files, 19 KB of organ internals as
documents).

The tool server reads ``REBAR_BASE_DATE`` and ``REBAR_ORGAN_RS_ARCHIVE`` when
it starts, not per call, so every session date and the question date gets a
fresh server process; an env change under a running server is invisible to
it.  The session date is also the date the facts teacher runs under, so a
fact said in an April session is dated April, and the question is asked as of
``question_date`` - "how many days ago" must not be answered against the
wall clock of the machine running the benchmark.

Grading is normalized EM/F1 (an approximation of the official GPT-4 judge,
stated as such) plus an abstention check that follows the dataset protocol:
a question id containing ``_abs`` is unanswerable, and it is correct only
when the system refuses or says it does not know.
"""
import argparse
import json
import os
import re
import resource
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"
from rebartools.tool_ctl import ToolCtl  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402
import ptr_memory as PM  # noqa: E402

DATA = os.environ.get(
    "REBAR_LME_DATA", "")
WORK = (os.environ.get("REBAR_LME_WORK")
        or os.environ.get("LME_WORK")
        or os.path.join(tempfile.gettempdir(), "lme_rebar"))
REG = json.load(open(tool_ctl.BUNDLED))

QUESTION_TYPES = (
    "single-session-user", "single-session-assistant", "multi-session",
    "knowledge-update", "temporal-reasoning", "single-session-preference",
)
ABSTAIN_MARK = "_abs"

# ---- dataset -----------------------------------------------------------

_DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2})")


def load_cases(path=None):
    with open(path or DATA, encoding="utf-8") as fh:
        return json.load(fh)


def parse_date(raw):
    """'2023/04/10 (Mon) 23:07' -> '2023-04-10' (None when there is no date)."""
    m = _DATE_RE.search(str(raw or ""))
    return "%s-%s-%s" % m.groups() if m else None


def validate_cases(cases):
    """Protocol problems in the oracle slice: (errors, warnings).

    Errors are assumptions a score depends on (unique ids, one date per
    session, parseable dates, known question type, an answer field).
    Warnings are the abstention signal disagreeing with the gold
    explanation - reported, not fatal, because ``_abs`` is the official rule.
    """
    errors, warnings = [], []
    if not isinstance(cases, list) or not cases:
        return ["dataset is not a non-empty list"], []
    seen = set()
    for i, q in enumerate(cases):
        where = "case %d" % i
        if not isinstance(q, dict):
            errors.append("%s: not an object" % where)
            continue
        qid = q.get("question_id")
        if not qid:
            errors.append("%s: missing question_id" % where)
        elif qid in seen:
            errors.append("%s: duplicate question_id %r" % (where, qid))
        else:
            seen.add(qid)
        where = "case %s" % qid
        qtype = q.get("question_type")
        if qtype not in QUESTION_TYPES:
            errors.append("%s: unknown question_type %r" % (where, qtype))
        if not isinstance(q.get("question"), str) or not q["question"]:
            errors.append("%s: missing question" % where)
        if q.get("answer") is None:
            errors.append("%s: missing answer" % where)
        if not parse_date(q.get("question_date")):
            errors.append("%s: unparseable question_date %r"
                          % (where, q.get("question_date")))
        sessions = q.get("haystack_sessions")
        dates = q.get("haystack_dates")
        if not isinstance(sessions, list) or not sessions:
            errors.append("%s: missing haystack_sessions" % where)
            continue
        if not isinstance(dates, list) or len(dates) != len(sessions):
            errors.append("%s: haystack_dates does not match %d sessions"
                          % (where, len(sessions)))
        else:
            for si, raw in enumerate(dates):
                if not parse_date(raw):
                    errors.append("%s: unparseable session date %r"
                                  % (where, raw))
        for si, sess in enumerate(sessions):
            if not isinstance(sess, list):
                errors.append("%s: session %d is not a list" % (where, si))
                continue
            for turn in sess:
                if not isinstance(turn, dict) \
                        or turn.get("role") not in ("user", "assistant") \
                        or not isinstance(turn.get("content"), str):
                    errors.append("%s: malformed turn in session %d"
                                  % (where, si))
                    break
        hay_ids = set(q.get("haystack_session_ids") or [])
        ans_ids = set(q.get("answer_session_ids") or [])
        if hay_ids and not ans_ids <= hay_ids:
            errors.append("%s: answer_session_ids not in the haystack"
                          % where)
        if ABSTAIN_MARK in str(qid):
            gold = str(q.get("answer", "")).lower()
            if not re.search(r"not enough|did not mention|didn't mention|"
                             r"no information|don't know|do not know", gold):
                warnings.append("%s: abstention id but the gold is %r"
                                % (where, str(q.get("answer"))[:120]))
    return errors, warnings


# ---- deterministic fact teacher (user turns only) ----------------------

PATS = [
    # my favorite ice cream flavor is mint chip -> topic favorite ice cream flavor
    (re.compile(r"\bmy ([a-z][a-z0-9' ]{2,40}?) (?:is|are|was) ([^.,;!?\"']{1,60})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    # i work at Acme -> workplace
    (re.compile(r"\bi (?:work|working) (?:at|for) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("workplace", m.group(1).strip())),
    # i live in Berlin -> city
    (re.compile(r"\bi live in ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city", m.group(1).strip())),
    # i'm allergic to peanuts -> allergy
    (re.compile(r"\bi(?:'m| am) allergic to ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("allergy", m.group(1).strip())),
    # i have a cat named Whiskers -> cat is Whiskers
    (re.compile(r"\bi (?:have|got|adopted) an? ([a-z ]{2,30}?) named ([A-Za-z][^.,;!?\"']{1,30})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    # preferences: I like/love/prefer/enjoy X -> preference X
    (re.compile(r"\bi (?:like|love|prefer|enjoy) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("preference", m.group(1).strip())),
    (re.compile(r"\bi (?:don't like|dont like|hate|dislike) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("dislike", m.group(1).strip())),
    # possessions and roles stated flatly
    (re.compile(r"\bi am (?:a|an) ([a-z][a-z ]{2,40})", re.I),
     lambda m: ("profession", m.group(1).strip())),
    (re.compile(r"\b(\d+(?:\.\d+)?%)\s*(?:discount|off)\b", re.I),
     lambda m: ("discount", m.group(1).strip())),
    (re.compile(r"\bi (?:got|bought|purchased) (?:a|an|the) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("owned item", m.group(1).strip())),
    (re.compile(r"\bi (?:moved|relocated) to ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city", m.group(1).strip())),
]

# Assistant turns teach only restatements of the user's own facts
# ("your X is Y", "you live in Z"): the assistant's own claims must
# never become the user's memory.
PATS_ASST = [
    (re.compile(r"\byour ([a-z][a-z0-9' ]{2,40}?) (?:is|are|was) ([^.,;!?\"']{1,60})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    (re.compile(r"\byou (?:live|work|working) (?:in|at|for) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city" if "live" in m.group(0).lower() else "workplace",
                m.group(1).strip())),
]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
            if len(s.strip()) > 8]


def teach_from_text(ctl, text, taught, role="user"):
    """Mine a turn; teach mined facts through the full pipeline.

    A teach that comes back ``pending_confirm`` is confirmed before it
    counts: the old harness counted it as taught and never sent the
    confirmation, so those facts were never stored.
    """
    pats = PATS_ASST if role == "assistant" else PATS
    n = 0
    for sent in sentences(text):
        for pat, fn in pats:
            for m in pat.finditer(sent):
                topic, value = fn(m)
                topic = re.sub(r"\s+", " ", topic.lower())
                value = re.sub(r"\s+", " ", value).strip()
                _vw = value.split()
                _VTOP = ("favorite", "preference", "color", "colour", "food",
                         "name", "city", "workplace", "profession", "allergy",
                         "birthday", "discount", "dislike")
                if len(_vw) == 1 and _vw[0].islower() and _vw[0].isalpha() \
                        and not any(t in topic for t in _VTOP):
                    continue
                if not topic or not value or "'" in topic:
                    continue
                key = (topic, value.lower())
                if key in taught:
                    continue
                r = ctl.handle("remember that my %s is %s" % (topic, value))
                status = r.get("status") if isinstance(r, dict) else None
                if status == "pending_confirm":
                    r = ctl.handle("yes")
                    status = r.get("status") if isinstance(r, dict) else None
                if status == "done":
                    taught.add(key)
                    n += 1
    return n


# ---- grading -----------------------------------------------------------

def norm(s):
    """SQuAD-style normalization: case, articles, punctuation, whitespace."""
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # A quantity is the same quantity written with digits or words ("Two
    # weeks" == "2 weeks").  Duration and count golds use both forms; folding
    # the words here keeps the judge about the value, not its typography.
    s = re.sub(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
               r"[-\s](one|two|three|four|five|six|seven|eight|nine)\b",
               lambda m: str(_NUMBER_WORDS[m.group(1)] + _NUMBER_WORDS[m.group(2)]),
               s)
    s = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
               lambda m: str(_NUMBER_WORDS[m.group(1)]), s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


def em_f1(pred, golds):
    """Exact match / token F1, best over the reference answers."""
    p = norm(pred)
    best_em, best_f1 = 0, 0.0
    pt = p.split()
    for g in golds:
        gt = norm(g).split()
        if p and p == norm(g):
            best_em = 1
        overlap = sum(min(pt.count(w), gt.count(w)) for w in set(pt))
        if pt and gt:
            pr, rc = overlap / len(pt), overlap / len(gt)
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        else:
            f1 = 0.0
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def gold_refs(gold):
    """The gold answer plus the alternatives the gold text itself declares.

    Only explicit statements are expanded: "X. Y is also acceptable",
    "answers ranging from A to B are also acceptable", and a parenthesized
    "(or X)".  A rubric that merely contains the word "or" stays one
    reference, so nothing is invented and the headline EM/F1 against the
    raw gold is still reported beside this.
    """
    base = str(gold).strip()
    refs = [base]
    low = base.lower()
    if "also acceptable" in low:
        parts = re.split(r"(?<=\.)\s+", base)
        if len(parts) > 1:
            refs.append(parts[0].strip())
            for part in parts[1:]:
                p = re.sub(r"\s*\([^)]*\)", "", part)
                p = re.sub(r"(?:is|are) also acceptable.*$", "", p,
                           flags=re.I).strip(" .")
                if p:
                    refs.append(p)
        m = re.search(r"ranging from (\d+) ([a-z]+) to (\d+) \2", low)
        if m:
            a, unit, b = int(m.group(1)), m.group(2), int(m.group(3))
            if 0 <= b - a <= 10:
                refs.extend("%d %s" % (n, unit) for n in range(a, b + 1))
    for m in re.finditer(r"\(or ([^)]+)\)", base):
        refs.append(m.group(1).strip())
    out = []
    for ref in refs:
        if ref and norm(ref) not in {norm(x) for x in out}:
            out.append(ref)
    return out


def contains_gold(pred, gold):
    """Diagnostic only: the normalized gold appears in the response.

    Matched as a token subsequence, so a one-token gold like "2" does not
    match inside "2023".
    """
    g = norm(gold).split()
    p = norm(pred).split()
    if not g or len(g) > len(p):
        return False
    return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))


_REFUSAL_RE = re.compile(
    r"^(?:i (?:don't|do not|cannot|can't|didn't|have no|'m not|am not)|"
    r"no information|not enough|insufficient|unknown|unanswerable|"
    r"the information provided is not enough)", re.I)
# norm() drops apostrophes and articles, so the normalized forms are listed
# separately instead of pretending the raw patterns survive it.
_REFUSAL_NORM = (
    "not enough information", "don t have enough information",
    "do not have enough information", "cannot answer", "can t answer",
    "don t know", "do not know", "no information about",
    "information provided is not enough",
)


def is_abstention(question_id):
    """Official rule: the question id carries ``_abs``."""
    return ABSTAIN_MARK in str(question_id)


def is_refusal(pred):
    """An explicit "I cannot answer" instead of a guess."""
    raw = str(pred).strip().lower()
    if not raw:
        return False
    if _REFUSAL_RE.search(raw):
        return True
    p = norm(raw)
    return any(phrase in p for phrase in _REFUSAL_NORM)


def extract_pred(result):
    """The answer text of a handle() result: record value, then answer."""
    if not isinstance(result, dict):
        return ""
    for rec in result.get("records") or []:
        value = rec.get("value", "") if isinstance(rec, dict) else rec
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        if str(value).strip():
            return str(value)
    for key in ("answer", "value"):
        value = result.get(key)
        if value:
            return str(value)
    return ""


_NUM_RE = re.compile(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w.])")


def numbers(text):
    """Numeric tokens in a prediction, normalized for comparison."""
    return [m.group(0).replace(",", "") for m in _NUM_RE.finditer(str(text))]


def case_text(q):
    """Every byte the case supplied: question, dates and haystack turns."""
    parts = [str(q.get("question") or ""), str(q.get("question_date") or "")]
    parts.extend(str(d) for d in (q.get("haystack_dates") or []))
    for session in q.get("haystack_sessions") or []:
        for turn in session or []:
            parts.append(str(turn.get("content") or ""))
    return "\n".join(parts)


def invented_numbers(pred, q):
    """Numbers in the prediction that the case's own material never states.

    A diagnostic, not a grade: a correct arithmetic answer can be a number
    the inputs imply but do not spell out, so the count is reported beside
    the reasons rather than folded into EM.
    """
    known = set(numbers(case_text(q)))
    return [n for n in numbers(pred) if n not in known]


def fusion_record(result):
    """The fusion verdict the turn trace carries, or an empty record.

    Two lanes can report on the same turn: the docs answer policy
    (``fused_answer``) and the decoder's deep fusion (a ``fusion`` step in
    ``fallback_trace``). They are different crossings, so the decoder's
    record wins when it exists - it is the one that can carry injected memory
    rows - and the answer policy stays beside it instead of being dropped.
    """
    if not isinstance(result, dict):
        return {}
    policy = result.get("fused_answer")
    policy = policy if isinstance(policy, dict) else {}
    decoder = {}
    for step in reversed(result.get("fallback_trace") or []):
        if isinstance(step, dict) and step.get("step") == "fusion":
            decoder = step
            break
    if decoder:
        out = dict(decoder)
        if policy:
            out["answer_policy"] = policy
        return out
    return policy


# ---- one isolated case -------------------------------------------------

_CTL = None
_CTL_DATE = None


def _close_client():
    global _CTL, _CTL_DATE
    _CTL = None
    _CTL_DATE = None
    try:
        from rebartools import mcp_client
        mcp_client.client().close()
    except Exception:
        pass


def _ctl_for(date, data_dir):
    """A ToolCtl whose server was started with ``date`` as its base date."""
    global _CTL, _CTL_DATE
    if _CTL is not None and _CTL_DATE == date:
        return _CTL
    _close_client()
    if date:
        os.environ["REBAR_BASE_DATE"] = date
    else:
        os.environ.pop("REBAR_BASE_DATE", None)
    os.makedirs(data_dir, exist_ok=True)
    _CTL = ToolCtl(user="default", data=data_dir, registry=REG)
    _CTL_DATE = date
    return _CTL


class _Deadline:
    """Wall-clock limit for one case, so one hang cannot stop a full run."""

    def __init__(self, seconds):
        self.seconds = seconds
        self._old = None
        self._armed = False

    def __enter__(self):
        if (self.seconds and hasattr(signal, "setitimer")
                and threading.current_thread() is threading.main_thread()):
            self._old = signal.signal(signal.SIGALRM, self._fire)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
            self._armed = True
        return self

    def _fire(self, signum, frame):
        raise TimeoutError("case exceeded its deadline")

    def __exit__(self, *exc):
        if self._armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if self._old is not None:
                signal.signal(signal.SIGALRM, self._old)
        return False


def session_date(q, index):
    dates = q.get("haystack_dates") or []
    return parse_date(dates[index]) if index < len(dates) else None


def question_date(q):
    return parse_date(q.get("question_date"))


def session_docs(q):
    """One turn-level transcript document per session, in haystack order."""
    session_markdown = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer.ingest', 'session_markdown')
    dates = q.get("haystack_dates") or []
    ids = q.get("haystack_session_ids") or []
    docs = []
    for si, sess in enumerate(q.get("haystack_sessions") or []):
        dt = dates[si] if si < len(dates) else "unknown date"
        sid = ids[si] if si < len(ids) else "s%03d" % si
        raw = session_markdown(sid, dt, sess)
        docs.append(raw.decode("latin-1") if isinstance(raw, (bytes, bytearray))
                    else str(raw))
    return docs


# ---- generalization variants ------------------------------------------

VARIANT_KINDS = ("masked", "masked_turns", "shuffled", "noise")

_NOISE_TURNS = [
    {"role": "user",
     "content": "I finally sorted the garage shelves into labelled boxes."},
    {"role": "assistant",
     "content": "Nice - labels make it much easier to find things again."},
]


def make_variant(q, kind, seed=0):
    """A counterfactual copy of a case; the question and the gold never change.

    ``masked`` removes the sessions that contain evidence turns,
    ``masked_turns`` removes only the turns marked ``has_answer``,
    ``shuffled`` reorders sessions (dates travel with them) and ``noise``
    appends one irrelevant session.  Nothing is inserted that could carry
    the answer: the only fields read are the haystack, its dates, the
    session ids and the evidence markers, and the gold is copied through
    untouched.  A system that still answers a masked case correctly is
    answering from something other than the provided evidence.

    ``answer_session_ids`` is not a precise evidence set in the oracle
    slice (it lists every haystack session in all 500 cases), so masking
    uses the ``has_answer`` turn markers and falls back to those ids only
    when no turn is marked.
    """
    if kind == "baseline":
        return dict(q, _variant="baseline", _base_qid=q.get("question_id"),
                    _seed=seed)
    if kind not in VARIANT_KINDS:
        raise ValueError("unknown variant %r" % kind)
    import copy
    import random
    v = copy.deepcopy(q)
    v["_variant"] = kind
    v["_base_qid"] = q.get("question_id")
    v["_seed"] = seed
    sessions = v.get("haystack_sessions") or []
    dates = list(v.get("haystack_dates") or [])
    ids = list(v.get("haystack_session_ids") or [])
    evidence = {i for i, sess in enumerate(sessions)
                if any(t.get("has_answer") for t in sess)}
    if not evidence:
        marked = set(v.get("answer_session_ids") or [])
        evidence = {i for i, sid in enumerate(ids) if sid in marked}
    v["_evidence_sessions"] = len(evidence)

    if kind == "masked":
        keep = [i for i in range(len(sessions)) if i not in evidence]
        v["haystack_sessions"] = [sessions[i] for i in keep]
        v["haystack_dates"] = [dates[i] for i in keep if i < len(dates)]
        if ids:
            v["haystack_session_ids"] = [ids[i] for i in keep]
        v["_masked_sessions"] = len(sessions) - len(keep)
    elif kind == "masked_turns":
        new_sessions, new_dates, new_ids = [], [], []
        for i, sess in enumerate(sessions):
            turns = [t for t in sess if not t.get("has_answer")]
            if not turns:
                continue
            new_sessions.append(turns)
            if i < len(dates):
                new_dates.append(dates[i])
            if ids:
                new_ids.append(ids[i])
        v["haystack_sessions"] = new_sessions
        v["haystack_dates"] = new_dates
        if ids:
            v["haystack_session_ids"] = new_ids
        v["_masked_sessions"] = len(sessions) - len(new_sessions)
    elif kind == "shuffled":
        order = list(range(len(sessions)))
        random.Random(seed).shuffle(order)
        v["haystack_sessions"] = [sessions[i] for i in order]
        if dates:
            v["haystack_dates"] = [dates[i] if i < len(dates) else "unknown date"
                                   for i in order]
        if ids:
            v["haystack_session_ids"] = [ids[i] for i in order]
        v["_shuffled"] = sum(1 for a, b in enumerate(order) if a != b)
    elif kind == "noise":
        import datetime as _dt
        base = parse_date(dates[0]) if dates else question_date(q)
        if base:
            day = (_dt.date.fromisoformat(base)
                   - _dt.timedelta(days=1)).isoformat()
        else:
            day = "unknown date"
        v["haystack_sessions"] = list(sessions) + [[dict(t) for t in
                                                    _NOISE_TURNS]]
        v["haystack_dates"] = dates + [day]
        if ids:
            v["haystack_session_ids"] = ids + ["noise_0"]
        v["_noise_sessions"] = 1
    return v


def heldout(qid):
    """Stable 20% held-out split, independent of dataset order."""
    import hashlib
    digest = hashlib.sha1(str(qid).encode("utf-8")).hexdigest()
    return int(digest, 16) % 5 == 0


def split_cases(cases, split="all"):
    if split == "all":
        return list(cases)
    if split == "heldout":
        return [q for q in cases if heldout(q["question_id"])]
    if split == "dev":
        return [q for q in cases if not heldout(q["question_id"])]
    raise ValueError("unknown split %r" % split)


def generalization_report(rows):
    """Paired baseline-vs-variant deltas, with the leakage count.

    ``leak_correct`` is the anti-benchmaxxing signal: an answerable case
    answered correctly after its evidence was removed.  Deltas are only
    computed over answerable cases present in both runs.
    """
    base = {r["base_qid"]: r for r in rows
            if r.get("variant", "baseline") == "baseline"}
    out = {}
    for kind in VARIANT_KINDS:
        rs = [r for r in rows if r.get("variant") == kind]
        if not rs:
            continue
        paired = [(base[r["base_qid"]], r) for r in rs
                  if r["base_qid"] in base]
        ans = [(b, r) for b, r in paired if not r["abst"]]
        by_type = {}
        for b, r in ans:
            by_type.setdefault(r["type"], []).append((b, r))
        out[kind] = {
            "n": len(rs),
            "n_paired": len(paired),
            # Only an evidence-removal probe can detect leakage; for shuffled
            # or noise a correct answer is just correct.
            "leak_signal": kind in ("masked", "masked_turns"),
            "em": _avg([r["em"] for _, r in ans]),
            "f1": _avg([r["f1"] for _, r in ans]),
            "delta_em": _avg([r["em"] - b["em"] for b, r in ans]),
            "delta_f1": _avg([r["f1"] - b["f1"] for b, r in ans]),
            "abstain_ok": [sum(r["ok"] for _, r in paired if r["abst"]),
                           sum(1 for _, r in paired if r["abst"])],
            "answered": sum(1 for _, r in ans if r["pred"]),
            "leak_correct": sum(1 for _, r in ans if r["correct"]),
            "leak_answered": sum(1 for _, r in ans if r["pred"]),
            "leak_qids": [r["base_qid"] for _, r in ans if r["correct"]][:5],
            "by_type": {t: {
                "n": len(v),
                "em": _avg([r["em"] for _, r in v]),
                "delta_em": _avg([r["em"] - b["em"] for b, r in v]),
                "f1": _avg([r["f1"] for _, r in v]),
                "delta_f1": _avg([r["f1"] - b["f1"] for b, r in v]),
            } for t, v in sorted(by_type.items())},
        }
    return out


def print_generalization(report, stream=sys.stdout):
    if not report:
        return
    print("GENERALIZATION (paired against baseline)", file=stream)
    for kind, d in report.items():
        label = "leak-correct" if d.get("leak_signal") else "correct"
        print("  %-14s EM %.4f (%+.4f)  F1 %.4f (%+.4f)  abstain %d/%d  "
              "answered %-3d  %s %d  answered %d"
              % (kind, d["em"], d["delta_em"], d["f1"], d["delta_f1"],
                 d["abstain_ok"][0], d["abstain_ok"][1], d["answered"],
                 label, d["leak_correct"], d["leak_answered"]), file=stream)
        if d["leak_qids"]:
            print("    answered without evidence: %s"
                  % ", ".join(d["leak_qids"]), file=stream)



def _apply_ptrmem(row, q):
    """Opt-in external pointer-copy memory over this case's own sessions.

    The store is the case's session documents - the same text the tool server
    ingested - so the organ can only ever copy what the case supplied: the
    question, the gold and the answer field are never read here.  The copied
    answer replaces the plain one only when the pointer's guard held, and the
    OOV warning is recorded beside the decision instead of overriding it
    (``REBAR_PTRMEM_FALLBACK=warn`` is the opt-in override, off by default).
    """
    cfg = PM.config_from_env()
    docs = session_docs(q)
    mem = PM.PointerMemory(docs, k=cfg["k"])
    base = str(row.get("pred") or "")
    question = str(q.get("question") or "")
    coverage = len(mem.recall(question.encode("utf-8")))
    warn = mem.oov_warning(question + " " + base)
    text, meta = mem.complete(base.encode("utf-8"), guard=cfg["guard"],
                             max_bytes=cfg["max_bytes"])
    mem_pred = text.decode("utf-8", "replace")
    fallback = cfg["fallback"] == "warn" and warn
    applied = bool(meta["prefix_changed"]) and not fallback
    row["ptrmem"] = PM.summarise({
        "applied": applied, "fallback": fallback, "oov_warning": warn,
        "coverage": coverage, "items": mem.n_items,
        "fired": meta["fired"], "match": meta.get("match", 0),
        "share": meta.get("share", 0.0), "votes": meta.get("votes", 0),
        "base_pred": base[:120], "mem_pred": mem_pred[:120],
    })
    if not applied:
        return
    row["pred"] = mem_pred
    row["em"], row["f1"] = em_f1(mem_pred, [q["answer"]])
    row["em_alt"], row["f1_alt"] = em_f1(mem_pred, gold_refs(q["answer"]))
    row["contains_gold"] = int(contains_gold(mem_pred, q["answer"]))
    row["correct"] = int(row["em"] == 1)


SECRET_WORDS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "PROXY")
MEMORY_SETTINGS = {"REBAR_IMPRINT": "1", "REBAR_TOTEM": "0"}


def rebar_settings():
    """Every REBAR_* setting in this process; secret-looking values redacted."""
    out = {}
    for name in sorted(os.environ):
        if not name.startswith("REBAR_"):
            continue
        value = os.environ[name]
        if any(w in name for w in SECRET_WORDS):
            value = "<redacted len=%d>" % len(value)
        out[name] = value
    return out


def memory_on(folder):
    """Switch memory on for one case and point its stores at the case folder.

    The product's memory path is the session store (every turn, through
    session_context.record_turn) plus the imprint lane (durable facts, through
    memory_imprint.imprint_turn, which record_turn calls). REBAR_IMPRINT=1 is
    the product default and is set explicitly so the run records it. The
    Totem mirror stays off: it writes the shared dsh-totem store.
    """
    env = dict(MEMORY_SETTINGS)
    env["REBAR_SESSION_STORE"] = os.path.join(folder, "memory", "session_context.json")
    env["REBAR_IMPRINT_STORE"] = os.path.join(folder, "memory", "imprint.json")
    os.makedirs(os.path.join(folder, "memory"), exist_ok=True)
    for name, value in env.items():
        os.environ[name] = value
    import session_context as SC
    SC.STORE = env["REBAR_SESSION_STORE"]
    return env


def _epoch(date):
    import datetime as _dt
    try:
        return _dt.datetime.strptime(date, "%Y-%m-%d").timestamp()
    except Exception:
        return 0.0


def store_history(q, folder, owner="default"):
    """Write every turn of every session through the memory path.

    Each user/assistant pair goes through session_context.record_turn, the
    function the chat API calls after every exchange; it stores the turn and
    imprints what the person said. Timestamps are the session dates, so
    recency is the history's own. Returns counts for the row.
    """
    import session_context as SC
    from core_py import memory_imprint as MI
    turns = 0
    pairs = 0
    for si, sess in enumerate(q.get("haystack_sessions") or []):
        base = _epoch(session_date(q, si))
        sid = "%s:s%03d" % (q.get("question_id"), si)
        pending = None
        for ti, turn in enumerate(sess):
            ts = base + ti
            content = str(turn.get("content", "") or "")
            turns += 1
            if turn.get("role") == "user":
                if pending is not None:
                    SC.record_turn(sid, pending[0], "", user=owner, ts=pending[1])
                    pairs += 1
                pending = (content, ts)
            else:
                ut, uts = pending if pending is not None else ("", ts)
                SC.record_turn(sid, ut, content, user=owner, ts=uts)
                pairs += 1
                pending = None
        if pending is not None:
            SC.record_turn(sid, pending[0], "", user=owner, ts=pending[1])
            pairs += 1
    try:
        usage = MI.usage(owner)
    except Exception as exc:  # the count is evidence, not a gate
        usage = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return {"turns": turns, "pairs": pairs, "imprint_usage": usage}


def memory_record_count(result):
    """Retrieved memory items (imprint, record, memory kinds) in a turn result."""
    recs = result.get("records") if isinstance(result, dict) else None
    return sum(1 for r in (recs or []) if isinstance(r, dict)
               and r.get("kind") in ("imprint", "record", "memory"))


def run_case(index, q, work, timeout=None):
    """Run one LongMemEval case in this process and return its row.

    Histories go to memory, not to the docs tool: every turn is written
    through the session store and the imprint lane (see store_history). The
    row carries explicit ``injected`` and ``memory_records`` fields and a
    retrieval-only ``retrieval_gold`` (gold text inside the retrieved records,
    before any answer is written). Never raises for a bad case.
    """
    folder = os.path.join(work, "qa_%04d" % index)
    shutil.rmtree(folder, ignore_errors=True)
    data_dir = os.path.join(folder, "data")
    archive = os.path.join(folder, "organ")
    os.makedirs(data_dir, exist_ok=True)
    variant = q.get("_variant") or "baseline"
    base_qid = q.get("_base_qid") or q.get("question_id")
    row = {
        "index": index,
        "qid": (base_qid if variant == "baseline"
                else "%s::%s" % (base_qid, variant)),
        "base_qid": base_qid, "variant": variant, "seed": q.get("_seed", 0),
        "repeat": q.get("_repeat", 0),
        "type": q.get("question_type"),
        "abst": is_abstention(q.get("question_id")),
        "question": q.get("question"),
        "gold": q.get("answer"), "status": None, "reason": None,
        "tool": None, "n_records": 0, "memory_records": 0,
        "injected": 0, "retrieval_gold": 0,
        "pred": "", "em": 0, "f1": 0.0,
        "em_alt": 0, "f1_alt": 0.0, "ok": 0, "correct": 0,
        "contains_gold": 0, "ingest_ok": False, "ingests": [],
        "taught": 0, "store": {},
        "n_sessions": len(q.get("haystack_sessions") or []),
        "evidence_sessions": q.get("_evidence_sessions", 0),
        "masked_sessions": q.get("_masked_sessions", 0),
        "noise_sessions": q.get("_noise_sessions", 0),
        "shuffled_sessions": q.get("_shuffled", 0),
        "session_dates": [], "question_date": question_date(q),
        "answer_session_ids": q.get("answer_session_ids") or [],
        "latency_s": 0.0, "error": None, "result": None,
        "fusion": {}, "invented_numbers": [], "ptrmem": {},
        "rss_kb": 0, "child_rss_kb": 0,
        "memory_settings": {n: os.environ.get(n) for n in MEMORY_SETTINGS},
    }
    started = time.time()
    saved_env = {name: os.environ.get(name)
                 for name in ("REBAR_BASE_DATE", "REBAR_ORGAN_RS_ARCHIVE",
                              "REBAR_DATA_ROOT", "REBAR_SESSION_STORE",
                              "REBAR_IMPRINT_STORE", "REBAR_IMPRINT",
                              "REBAR_TOTEM")}
    saved_store = None
    try:
        with _Deadline(timeout):
            import session_context as SC
            saved_store = SC.STORE
            os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
            os.environ["REBAR_DATA_ROOT"] = data_dir
            env = memory_on(folder)
            row["memory_settings"] = {n: os.environ.get(n) for n in env}
            row["store"] = store_history(q, folder)
            row["taught"] = row["store"]["pairs"]
            row["session_dates"] = [session_date(q, si)
                                    for si in range(len(q.get("haystack_sessions") or []))]
            row["ingest_ok"] = bool(row["store"]["pairs"] or not row["n_sessions"])
            ctl = _ctl_for(row["question_date"], data_dir)
            result = ctl.handle(q["question"])
            row["result"] = result
            row["status"] = result.get("status") if isinstance(result, dict) else None
            row["reason"] = result.get("reason") if isinstance(result, dict) else None
            row["tool"] = result.get("tool") if isinstance(result, dict) else None
            row["n_records"] = (len(result.get("records") or [])
                                if isinstance(result, dict) else 0)
            row["memory_records"] = memory_record_count(result)
            row["fusion"] = fusion_record(result)
            row["injected"] = int(row["fusion"].get("rows") or 0)
            recs = result.get("records") if isinstance(result, dict) else None
            retrieved = json.dumps(recs or [], ensure_ascii=False, default=str)
            if not row["abst"]:
                row["retrieval_gold"] = int(contains_gold(retrieved, q["answer"]))
            row["pred"] = extract_pred(result)
            row["invented_numbers"] = invented_numbers(row["pred"], q)
            if row["abst"]:
                row["ok"] = int(row["status"] == "abstain"
                               or is_refusal(row["pred"]))
                row["correct"] = row["ok"]
            else:
                if row["pred"]:
                    row["em"], row["f1"] = em_f1(row["pred"], [q["answer"]])
                    row["em_alt"], row["f1_alt"] = em_f1(
                        row["pred"], gold_refs(q["answer"]))
                    row["contains_gold"] = int(
                        contains_gold(row["pred"], q["answer"]))
                row["correct"] = int(row["em"] == 1)
            if not row["abst"] and PM.enabled("REBAR_LME_PTRMEM"):
                _apply_ptrmem(row, q)
    except TimeoutError:
        row["status"] = "timeout"
        row["error"] = "timeout after %ss" % timeout
    except Exception as exc:  # a bad case is a row, not a dead run
        row["status"] = "error"
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
        row["trace"] = traceback.format_exc()[-3000:]
    finally:
        _close_client()
        if saved_store is not None:
            try:
                import session_context as SC
                SC.STORE = saved_store
            except Exception:
                pass
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        row["latency_s"] = round(time.time() - started, 3)
        row["rss_kb"] = resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss
        row["child_rss_kb"] = resource.getrusage(
            resource.RUSAGE_CHILDREN).ru_maxrss
    return row


def line_for(row):
    """One summary line per question, for partial reads of a running job.

    Carries no question or answer text, so the file is safe to share.
    """
    return {k: row.get(k) for k in (
        "index", "qid", "type", "abst", "status", "tool", "correct", "em",
        "contains_gold", "retrieval_gold", "injected", "memory_records",
        "n_records", "error", "latency_s")} | {
        "turns_stored": (row.get("store") or {}).get("turns")}



# ---- summary -----------------------------------------------------------

def _avg(values):
    return sum(values) / len(values) if values else 0.0


def _reasons(rows):
    out = {}
    for r in rows:
        why = str(r.get("reason") or r.get("status") or "empty")
        out[why] = out.get(why, 0) + 1
    return dict(sorted(out.items()))


def summarise(rows):
    """Aggregate rows: answerable EM/F1, abstention, and a per-type split.

    EM/F1 are averaged over answerable cases only, as the official protocol
    grades abstention separately; ``overall_acc`` counts an abstention case
    as correct only when it refused, which is the single number comparable
    to the official accuracy.
    """
    def block(rs):
        ans = [r for r in rs if not r["abst"]]
        abst = [r for r in rs if r["abst"]]
        return {
            "n": len(rs),
            "n_answerable": len(ans),
            "em": _avg([r["em"] for r in ans]),
            "f1": _avg([r["f1"] for r in ans]),
            "em_alt": _avg([r["em_alt"] for r in ans]),
            "f1_alt": _avg([r["f1_alt"] for r in ans]),
            "answered": sum(1 for r in ans if r["pred"]),
            "no_answer": sum(1 for r in ans if not r["pred"]),
            "no_answer_reasons": _reasons([r for r in ans if not r["pred"]]),
            "contains_gold": _avg([r["contains_gold"] for r in ans]),
            "abstain_ok": [sum(r["ok"] for r in abst), len(abst)],
            "avg_taught": _avg([r["taught"] for r in rs]),
            "errors": sum(1 for r in rs if r["error"]),
            "ingest_ok": [sum(1 for r in rs if r["ingest_ok"]), len(rs)],
        }

    total = block(rows)
    per_type = {}
    for r in rows:
        per_type.setdefault(r["type"], []).append(r)
    total["per_type"] = {t: block(rs) for t, rs in sorted(per_type.items())}
    total["overall_em"] = _avg([r["em"] for r in rows])
    total["overall_f1"] = _avg([r["f1"] for r in rows])
    total["overall_acc"] = _avg([r["correct"] for r in rows])
    lat = sorted(r["latency_s"] for r in rows)
    total["latency_s"] = {
        "median": lat[len(lat) // 2] if lat else 0.0,
        "p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0,
        "total": sum(lat),
    }
    total["rss_kb"] = max((r.get("rss_kb", 0) for r in rows), default=0)
    total["child_rss_kb"] = max((r.get("child_rss_kb", 0) for r in rows),
                                default=0)
    fused = [r for r in rows if r.get("fusion")]
    injected = [r for r in fused if int(r["fusion"].get("rows") or 0) > 0]
    total["fusion"] = {
        "traced": len(fused),
        "injected": len(injected),
        "rows": sum(int(r["fusion"].get("rows") or 0) for r in fused),
        "fields": sum(int(r["fusion"].get("fields") or 0) for r in fused),
        "matched": sum(len(r["fusion"].get("matched") or []) for r in fused),
        "missed": sum(len(r["fusion"].get("missed") or []) for r in fused),
        "abstained": sum(1 for r in fused
                         if r["fusion"].get("verdict") == "abstain"),
        "rendered": sum(1 for r in fused
                        if r["fusion"].get("verdict") == "render"),
        "modes": sorted({str(r["fusion"].get("modes"))
                         for r in fused if r["fusion"].get("modes")}),
    }
    total["invented_numbers"] = sum(
        len(r.get("invented_numbers") or []) for r in rows)
    total["rows_with_invented_numbers"] = sum(
        1 for r in rows if r.get("invented_numbers"))
    total["answered_on_abstain"] = sum(
        1 for r in rows if r["abst"] and r["pred"] and not is_refusal(r["pred"]))
    return total


def print_summary(summary, stream=sys.stdout):
    def out(fmt, *args):
        print(fmt % args, file=stream)

    out("LONGMEMEVAL-ORACLE n=%d answerable=%d",
        summary["n"], summary["n_answerable"])
    out("  answerable EM %.4f F1 %.4f  (declared-alt gold EM %.4f F1 %.4f)",
        summary["em"], summary["f1"], summary["em_alt"], summary["f1_alt"])
    out("  abstention %d/%d   overall acc %.4f  overall EM %.4f F1 %.4f",
        summary["abstain_ok"][0], summary["abstain_ok"][1],
        summary["overall_acc"], summary["overall_em"],
        summary["overall_f1"])
    out("  answered %d/%d  contains-gold %d/%d  ingest ok %d/%d  errors %d",
        summary["answered"], summary["n_answerable"],
        round(summary["contains_gold"] * summary["n_answerable"]),
        summary["n_answerable"], summary["ingest_ok"][0],
        summary["ingest_ok"][1], summary["errors"])
    for t, v in summary["per_type"].items():
        out("  %-26s n=%-3d EM %.4f F1 %.4f abs %d/%d answered %-3d "
            "err %d", t, v["n"], v["em"], v["f1"], v["abstain_ok"][0],
            v["abstain_ok"][1], v["answered"], v["errors"])
    lat = summary["latency_s"]
    out("  latency median %.3fs p95 %.3fs total %.1fs  peak RSS %.1f MB "
        "(children %.1f MB)", lat["median"], lat["p95"], lat["total"],
        summary["rss_kb"] / 1024.0, summary["child_rss_kb"] / 1024.0)
    fus = summary["fusion"]
    out("  fusion traced %d injected %d rows %d fields %d matched %d "
        "missed %d abstained %d rendered %d modes %s", fus["traced"],
        fus["injected"], fus["rows"], fus["fields"], fus["matched"],
        fus["missed"], fus["abstained"], fus["rendered"],
        ",".join(fus["modes"]) or "-")
    out("  invented numbers %d in %d rows  answered-on-abstain %d",
        summary["invented_numbers"], summary["rows_with_invented_numbers"],
        summary["answered_on_abstain"])


def diagnose(rows, examples=5):
    """Where a run lost its cases: status/reason mix per type, plus examples.

    The point is to make the next step obvious for whoever owns the layer
    under the failure (a retrieval miss, a routing abstain, a wrong fact).
    """
    from collections import Counter
    by_type = {}
    for r in rows:
        d = by_type.setdefault(r["type"], {
            "n": 0, "correct": 0, "statuses": Counter(),
            "abstain_reasons": Counter(), "tools": Counter()})
        d["n"] += 1
        d["correct"] += int(bool(r["correct"]))
        d["statuses"][str(r["status"])] += 1
        if r["abst"] and r["status"] == "abstain":
            d["abstain_reasons"]["%s/%s" % (r["tool"], r["reason"])] += 1
        if r["tool"]:
            d["tools"][r["tool"]] += 1
    out = {}
    for t, d in sorted(by_type.items()):
        out[t] = {
            "n": d["n"], "correct": d["correct"],
            "statuses": dict(d["statuses"].most_common()),
            "abstain_reasons": dict(d["abstain_reasons"].most_common(5)),
            "tools": dict(d["tools"].most_common(5)),
        }
    bad = [r for r in rows if not r["correct"]]
    bad.sort(key=lambda r: (r["type"], -float(r["f1"] or 0), str(r["qid"])))
    out["n_failed"] = len(bad)
    out["examples"] = [{
        "qid": r["qid"], "type": r["type"], "abst": r["abst"],
        "status": r["status"], "reason": r["reason"], "tool": r["tool"],
        "gold": r["gold"], "pred": r["pred"], "em": r["em"], "f1": r["f1"],
        "error": r["error"],
    } for r in bad[:examples]]
    return out


def print_diagnostics(diag, stream=sys.stdout):
    def out(fmt, *args):
        print(fmt % args, file=stream)

    out("FAILURES %d failed", diag["n_failed"])
    for t, d in diag.items():
        if t in ("n_failed", "examples"):
            continue
        out("  %-26s correct %3d/%-3d  status %s", t, d["correct"], d["n"],
            ", ".join("%s=%d" % kv for kv in d["statuses"].items()))
        if d["abstain_reasons"]:
            out("    abstain reasons: %s", ", ".join(
                "%s=%d" % kv for kv in d["abstain_reasons"].items()))
        if d["tools"]:
            out("    tools: %s", ", ".join(
                "%s=%d" % kv for kv in d["tools"].items()))
    for e in diag["examples"]:
        out("  [%s] %s status=%s reason=%s tool=%s",
            e["type"], e["qid"], e["status"], e["reason"], e["tool"])
        out("    gold: %s", str(e["gold"])[:160])
        out("    pred: %s", str(e["pred"])[:160].replace("\n", " "))



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("limit", nargs="?", type=int, default=0,
                    help="first N cases (0 = all)")
    ap.add_argument("--work", default=None,
                    help="scratch root (default: a fresh temp dir)")
    ap.add_argument("--timeout", type=float, default=600,
                    help="per-case wall clock limit in seconds")
    ap.add_argument("--split", choices=("all", "heldout", "dev"),
                    default="all", help="case split")
    ap.add_argument("--variant", choices=("baseline",) + VARIANT_KINDS,
                    default="baseline", help="counterfactual case variant")
    ap.add_argument("--seed", type=int, default=0,
                    help="variant seed offset")
    ap.add_argument("--fusion", default=None,
                    help="override REBAR_FUSION for this run (adds optional "
                         "modes; grammar,trace always run)")
    ap.add_argument("--answer", default=None,
                    help="override REBAR_FUSION_ANSWER for this run (adds "
                         "optional modes; verify,render,trace always run)")
    args = ap.parse_args(argv)
    if args.fusion is not None:
        os.environ["REBAR_FUSION"] = args.fusion
    if args.answer is not None:
        os.environ["REBAR_FUSION_ANSWER"] = args.answer
    cases = load_cases()
    errors, warnings = validate_cases(cases)
    for w in warnings:
        print("DATA-WARN %s" % w, file=sys.stderr)
    if errors:
        for e in errors:
            print("DATA-ERROR %s" % e, file=sys.stderr)
        return 2
    cases = split_cases(cases, args.split)
    if args.variant != "baseline":
        cases = [make_variant(q, args.variant, seed=args.seed + i)
                 for i, q in enumerate(cases)]
    if args.limit:
        cases = cases[:args.limit]
    work = args.work or tempfile.mkdtemp(
        prefix="lme_serial_", dir=os.environ.get("TMPDIR"))
    os.makedirs(work, exist_ok=True)
    print("RUN split=%s variant=%s n=%d fusion=%s answer=%s work=%s"
          % (args.split, args.variant, len(cases),
             os.environ.get("REBAR_FUSION", "<default>"),
             os.environ.get("REBAR_FUSION_ANSWER", "<default>"), work))
    settings = rebar_settings()
    with open(os.path.join(work, "settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=1, sort_keys=True)
    print("SETTINGS " + json.dumps(settings, sort_keys=True))
    rows = []
    lines = open(os.path.join(work, "rows.jsonl"), "a", encoding="utf-8")
    for i, q in enumerate(cases):
        row = run_case(i, q, work, timeout=args.timeout)
        rows.append(row)
        lines.write(json.dumps(line_for(row)) + "\n")
        lines.flush()
        print("ROW %d %s correct=%s injected=%s mem=%s gold_in_ctx=%s" % (
            i, row.get("status"), row.get("correct"), row.get("injected"),
            row.get("memory_records"), row.get("retrieval_gold")), flush=True)
    lines.close()
    summary = summarise(rows)
    print_summary(summary)
    diag = diagnose(rows)
    print_diagnostics(diag)
    out = os.path.join(work, "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "diagnostics": diag, "rows": rows,
                   "settings": settings},
                  fh, indent=1)
    print("wrote %s" % out)
    print("LME-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
