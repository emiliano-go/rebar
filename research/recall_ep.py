"""Build a recall episode, with the invariants stated as code.

This module exists because the trainer got it wrong twice: first the answer was never in the
sequence (so the loss trained the model to continue the question), then the logits were
indexed one position off (logits at i predict byte i+1). Both were invisible in the loss value.

So the construction lives here, in a pure function, and `verify_s131.py` asserts:

    length      exactly `seq` bytes, tile-aligned (the carried state requires it)
    planted     the fact appears early AND the code appears at the end
    target      the six target positions are exactly the code's bytes
    predict     logits at [-7:-1] predict them, i.e. index i predicts byte i+1
"""

CUE = b"The calibration token for Henderson-%d is "


def code_for(i: int) -> bytes:
    """LEGACY deterministic code. Kept so existing benches and verifiers still run.

    WARNING: this is a trap for recall experiments. `code_for(i)` is an arithmetic
    progression in `i` (increments of 7919), and every code for small `i` starts with the
    digit 1. A model can therefore learn to PREDICT the code from the cue's index without
    retrieving anything, and a bench built on it cannot tell retrieval from arithmetic.
    New experiments must use `random_code()`, which is independent of the cue.
    """
    return b"%06d" % (100000 + (i * 7919) % 900000)


def random_code(rng, digits: int = 6) -> bytes:
    """A code independent of the cue, so retrieval is the only route to it.

    `digits` exists so the mechanism can be proved on a SHORT answer first. Six digits from
    one read is a hard target; two digits is the same mechanism with a cheaper decode, and
    if exact retrieval cannot be reached at two, the problem is the memory rather than the
    length of the answer.
    """
    return b"%0*d" % (digits, int(rng.integers(0, 10 ** digits)))


def build(prose: bytes, i: int, seq: int, cue_fmt: bytes = CUE, code=None):
    """Return (episode_bytes, first_target_index).

    The episode is  [cue+code][prose][cue+code]  so the fact is planted early, the question
    sits at the end, and its answer immediately follows it (teacher forced).
    """
    cue = cue_fmt % i
    if code is None:
        code = code_for(i)
    head = cue + code + b".\n"
    tail = cue + code
    rest = max(0, seq - len(head) - len(tail))
    body = head + prose[:rest] + tail
    if len(body) < seq:
        body = body + b" " * (seq - len(body))
    body = body[:seq - len(tail)] + tail
    return body, seq - len(code)


def build_repeat(prose: bytes, span: int, seq: int):
    """In-context sentence repetition (arXiv 2611.32969).

    The intervention that paper uses to teach a linear model to copy: put a span in the
    context, then require it again later. Returns (episode, first_target_index) where the
    loss covers the SECOND occurrence, so the model must retrieve the first.

    Layout:  [prose][span]["\n"][prose][span]
    """
    span = span[: max(16, seq // 3)]
    tail = span
    head = prose[: max(0, seq - 2 * len(span) - 2)] + span + b"\n"
    body = head + prose[len(head): seq - len(tail)] + tail
    if len(body) < seq:
        body = body + b" " * (seq - len(body))
    body = body[: seq - len(tail)] + tail
    return body, seq - len(span)


def build_haystack(prose: bytes, n_facts: int, seq: int, cue_fmt: bytes = CUE,
                   codes=None):
    """Many facts, one question — the distractor regime from arXiv 2609.16183.

    That paper reports cells which solve 32-pair recall falling to chance when asked to
    retrieve 4 pairs out of a distractor haystack. Sparse supervision with a single fact
    does not exercise that regime, so this builds it: `n_facts` cue->code pairs spread
    through the window, then the LAST cue is asked at the end and only its code is scored.

    Every fact uses the same cue stem with a different index, so the cues are maximally
    confusable and the state must keep the index->code binding distinct.
    """
    n_facts = max(1, int(n_facts))
    if codes is None:
        codes = [code_for(i) for i in range(n_facts)]
    codes = list(codes)[:n_facts]
    cues = [cue_fmt % i for i in range(n_facts)]
    facts = [c + cd + b".\n" for c, cd in zip(cues, codes)]
    tail = cues[-1] + codes[-1]
    room = seq - len(tail) - sum(len(f) for f in facts)
    if room < n_facts:
        # not enough room for that many facts; drop the extras rather than overflow
        keep = max(1, (seq - len(tail)) // (len(facts[0]) + 1))
        facts = facts[:keep]
        room = seq - len(tail) - sum(len(f) for f in facts)
    body = b""
    stream = prose
    per = max(1, room // max(1, len(facts)))
    for i, f in enumerate(facts):
        body += stream[:per]
        stream = stream[per:]
        body += f
    body += stream[: max(0, seq - len(tail) - len(body))]
    body = body[: seq - len(tail)]
    body += tail
    if len(body) < seq:
        body = body[: len(body) - len(tail)] + b" " * (seq - len(body)) + tail
    return body, seq - len(codes[-1])
