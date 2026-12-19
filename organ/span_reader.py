"""A local learned span reader: candidate spans, a small reranking head, and a
calibrated abstention.

The reader never writes an answer. It ranks spans that already exist in the
evidence, so every value it returns is a slice of the source with coordinates,
and the only two ways to be wrong are to rank badly or to answer when it should
not have. Those are separated here on purpose:

* **candidates** come from query/evidence matches, cheaply and without a model.
  A span the generator never proposed cannot be recovered by any head, so the
  generator's recall is measured and reported rather than assumed.
* **the head** is an MLP over the frozen trunk's hidden states at the query,
  the span start, the span end and the span mean, plus byte-level scalars the
  trunk already produced: the span's own-byte log-likelihood, its boundary
  bytes, whether its ends fall on token boundaries, its length and how much of
  the query it covers. It is a reranker over a local pool, not a pointer over
  the vocabulary: the parameter count is independent of the document length.
* **abstention** is calibrated, not thresholded on a raw score. A logistic
  verifier maps (head score, top-1 margin, span likelihood, length) to the
  probability that the top span is exactly right, and the threshold is chosen
  on a calibration split for a target precision. Coverage and precision are
  then reported together, because either number alone can be made to look
  good by moving the threshold.

The head inference is NumPy only. That is a serving statement as much as a
testing one: the same arithmetic is what a Rust port would implement, so the
exported weights are the artifact and torch is only the trainer.
"""

import math
import re
from collections import Counter

import numpy as np

from reader import Reader, Reading, Span, register

# A token is a maximal run of word characters, with an internal apostrophe,
# dot, colon, slash or hyphen kept so "3.5", "12/12/26", "don't" and
# "acme-corp" are one token rather than several. Offsets are character
# offsets into the evidence string.
_TOKEN = re.compile(r"[^\W_]+(?:['\u2019.:/_-][^\W_]+)*", re.UNICODE)

# Query words that say nothing about where an answer is. Kept short: a
# stopword that is wrongly kept only costs a candidate or two, while one that
# is wrongly dropped can remove the only anchor a value has.
_STOP = frozenset("""
a an the is are was were be been being do does did done have has had of in on
at to for from by with about into over after before under above and or but if
then than that this these those it its i you he she they we me my your his her
their our what which who whom whose when where why how many much please tell
give show find get me
""".split())

# The scalar block of the head's input, in the order featurize writes it.
SCALARS = (
    "log_length", "n_tokens",
    "mean_byte_lp", "min_byte_lp", "first_byte_lp", "last_byte_lp",
    "after_byte_lp", "before_byte_lp",
    "left_boundary", "right_boundary",
    "query_coverage", "digit_fraction",
)
N_SCALARS = len(SCALARS)
N_HIDDEN_PARTS = 4          # query, start, end, span mean
LAYER_NORM_EPS = 1e-5


def normalize(text):
    """The comparison form for span text: case, whitespace, edge punctuation.

    Used to label positives during training and to score exact match during
    evaluation, so the two can never drift apart. It deliberately does not
    strip internal punctuation: "555-0134" and "5550134" are different spans.
    """
    return " ".join(text.split()).strip().lower().strip(".,;:!?\"'")


def tokens(text):
    """(start, end, text) for every token in `text`, character offsets."""
    return [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]


def content_terms(query):
    """The query's content words, lowercased, in order, duplicates kept."""
    out = []
    for _s, _e, tok in tokens(query):
        low = tok.lower()
        if low in _STOP:
            continue
        if len(low) < 2 and not low.isdigit():
            continue
        out.append(low)
    return out


def byte_offsets(text):
    """Character index -> UTF-8 byte offset, with the end sentinel appended.

    The trunk reads bytes while spans are chosen over characters, and a reader
    that mixed the two would be right on ASCII and quietly wrong on the first
    accented value. One cumulative array makes the conversion exact.
    """
    out = [0] * (len(text) + 1)
    total = 0
    for i, ch in enumerate(text):
        out[i] = total
        total += len(ch.encode("utf-8"))
    out[len(text)] = total
    return out


def candidates(query, evidence, max_tokens=6, max_candidates=120):
    """Candidate spans of `evidence`, from where the query matches it.

    Two generators, because they fail differently. Anchored spans (starting or
    ending at a query-term occurrence, up to `max_tokens` long) are precise:
    a value usually sits next to the words that ask for it. Sentence windows
    around the best matches are the recall net: they enumerate short spans even
    where no query term touches them, which is what covers a value that shares
    no word with its question.

    The pool is capped by a coverage/rarity score. A rarer matched term is
    worth more than a common one, and a span that covers more of the query is
    worth more than one that covers less, so the cap keeps the spans that could
    plausibly be the answer rather than the first ones enumerated.
    """
    toks = tokens(evidence)
    if not toks:
        return []
    qterms = content_terms(query)
    qset = set(qterms)
    low = [t.lower() for _s, _e, t in toks]
    counts = Counter(low)
    matches = [i for i, t in enumerate(low) if t in qset]

    scored = {}

    def add(a, b, boost=0.0):
        if a < 0 or b > len(toks) or b <= a:
            return
        key = (toks[a][0], toks[b - 1][1])
        covered = {t for t in low[a:b] if t in qset}
        rare = sum(1.0 / counts[t] for t in covered)
        score = 2.0 * len(covered) + rare + boost - 0.02 * (b - a)
        old = scored.get(key)
        if old is None or old[0] < score:
            scored[key] = (score, (a, b))

    # Anchored: the value starts at the match and runs right, or ends at it and
    # runs left. Both directions because "at Acme" and "Acme Corp is where".
    for i in matches[:10]:
        for n in range(1, max_tokens + 1):
            add(i, i + n, 0.5)
            add(i - n + 1, i + 1, 0.5)

    # Sentence windows around the best matches: short spans that no query term
    # anchors, so a value made only of unseen words is still proposed.
    for i in matches[:4]:
        lo, hi = max(0, i - 8), min(len(toks), i + 14)
        for a in range(lo, hi):
            for n in range(1, 4):
                add(a, a + n)

    # Number-shaped and quoted runs inside those windows: a measure is often
    # the answer and is never a query-term match ("25 dollars", "3.5 kg").
    for i in matches[:4]:
        lo, hi = max(0, i - 10), min(len(toks), i + 16)
        for a in range(lo, hi):
            for b in range(a + 1, min(hi, a + 4) + 1):
                text = evidence[toks[a][0]:toks[b - 1][1]]
                if any(ch.isdigit() for ch in text) or text[:1] in "\"'":
                    add(a, b, 0.25)

    ranked = sorted(scored.values(), key=lambda kv: -kv[0])[:max_candidates]
    spans = sorted({(toks[a][0], toks[b - 1][1]) for _score, (a, b) in ranked})
    return [Span(s, e, evidence[s:e]) for s, e in spans]


def featurize(query, evidence, spans, hidden, byte_lp, q_slice, ev_start):
    """One row per span: four hidden-state summaries plus the scalar block.

    `hidden` is (T, d) final-norm hidden states for the whole trunk input,
    `byte_lp` is (T,) the log-probability of the byte at each position under
    the frozen trunk (`byte_lp[0]` unused), `q_slice` is the query's global
    (start, end) positions and `ev_start` is where evidence byte 0 sits.

    The hidden parts are not normalised here; the head's LayerNorm does that,
    because the trunk's states have large norms and a shared normalisation is
    part of the head's weights rather than of the feature definition.
    """
    d = hidden.shape[1]
    bo = byte_offsets(evidence)
    qterms = set(content_terms(query))
    qvec = hidden[q_slice[0]:q_slice[1]].mean(0) if q_slice[1] > q_slice[0] \
        else np.zeros(d, dtype=np.float32)
    rows = []
    for sp in spans:
        s, e = bo[sp.start], bo[sp.end]
        gs, ge = ev_start + s, ev_start + e
        if e <= s or ge > hidden.shape[0]:
            continue
        sh = hidden[gs]
        eh = hidden[ge - 1]
        sm = hidden[gs:ge].mean(0)
        lps = byte_lp[gs:ge]
        after = float(byte_lp[ge]) if ge < len(byte_lp) else 0.0
        before = float(byte_lp[gs - 1]) if gs > 0 else 0.0
        text = sp.text
        stoks = tokens(text)
        covered = {t.lower() for _a, _b, t in stoks} & qterms
        n_digit = sum(ch.isdigit() for ch in text)
        left = 1.0 if sp.start == 0 or not evidence[sp.start - 1].isalnum() else 0.0
        right = 1.0 if sp.end == len(evidence) or not evidence[sp.end].isalnum() else 0.0
        scal = np.array([
            math.log1p(e - s),
            float(len(stoks)),
            float(lps.mean()),
            float(lps.min()),
            float(lps[0]),
            float(lps[-1]),
            after,
            before,
            left,
            right,
            len(covered) / max(1, len(qterms)),
            n_digit / max(1, len(text)),
        ], dtype=np.float32)
        rows.append(np.concatenate([qvec, sh, eh, sm, scal]))
    if not rows:
        return np.zeros((0, N_HIDDEN_PARTS * d + N_SCALARS), dtype=np.float32)
    return np.stack(rows).astype(np.float32)


# ---------------------------------------------------------------------------
# The head: a small MLP, NumPy inference, weights exported as the artifact.
# ---------------------------------------------------------------------------

def head_input_dim(d, n_scalars=N_SCALARS):
    return N_HIDDEN_PARTS * d + n_scalars


def init_head(d, n_scalars=N_SCALARS, hidden=128, seed=0):
    """Fresh head weights, with the trunk-width-dependent shapes made here."""
    rng = np.random.RandomState(int(seed))
    n_in = head_input_dim(d, n_scalars)
    bound = 1.0 / math.sqrt(n_in)
    return {
        "d": int(d),
        "n_scalars": int(n_scalars),
        "hidden": int(hidden),
        "ln_w": np.ones(d, dtype=np.float32),
        "ln_b": np.zeros(d, dtype=np.float32),
        "W1": rng.uniform(-bound, bound, (hidden, n_in)).astype(np.float32),
        "b1": rng.uniform(-bound, bound, hidden).astype(np.float32),
        "W2": rng.uniform(-1.0 / math.sqrt(hidden), 1.0 / math.sqrt(hidden),
                         (1, hidden)).astype(np.float32),
        "b2": np.zeros(1, dtype=np.float32),
    }


def head_forward(params, X):
    """Score every row of X (n, 4d+n_scalars) with the head; returns (n,).

    LayerNorm is applied per hidden part with shared weights, then the four
    normalised parts are concatenated with the scalars. ReLU rather than GELU
    on purpose: it is the same function in NumPy, torch and Rust.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.size == 0:
        return np.zeros(0, dtype=np.float32)
    d = int(params["d"])
    n = X.shape[0]
    H = X[:, :N_HIDDEN_PARTS * d].reshape(n, N_HIDDEN_PARTS, d)
    mu = H.mean(-1, keepdims=True)
    var = H.var(-1, keepdims=True)
    H = (H - mu) / np.sqrt(var + LAYER_NORM_EPS) * params["ln_w"] + params["ln_b"]
    Z = np.concatenate([H.reshape(n, N_HIDDEN_PARTS * d), X[:, N_HIDDEN_PARTS * d:]],
                      axis=1)
    A = np.maximum(Z @ params["W1"].T + params["b1"], 0.0)
    return (A @ params["W2"].T + params["b2"])[:, 0]


def head_save(params, path):
    """Write the head as an npz - the artifact a Rust implementation reads."""
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})


def head_load(path):
    """Read an exported head back into the dict head_forward expects."""
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    for k in ("d", "n_scalars", "hidden"):
        out[k] = int(out[k])
    return out


def head_params_count(params):
    return int(sum(np.asarray(v).size for k, v in params.items()
                   if k in ("ln_w", "ln_b", "W1", "b1", "W2", "b2")))


# ---------------------------------------------------------------------------
# Calibration: the probability that the top span is right, and where to abstain.
# ---------------------------------------------------------------------------

CALIB_FEATURES = ("head_score", "margin", "mean_byte_lp", "log_length")


def calibration_rows(X, scores):
    """(1, len(CALIB_FEATURES)) for one example's candidates and their scores.

    The verifier is given the things that actually distinguish a right top span
    from a wrong one: how confident the head is, how far the runner-up is, and
    whether the span looks like language at all. It is deliberately tiny - four
    standardised inputs and a bias - so it cannot memorise an evaluation set.
    """
    X = np.asarray(X)
    scores = np.asarray(scores)
    if len(X) == 0 or len(scores) == 0:
        return np.zeros((0, len(CALIB_FEATURES)), dtype=np.float32)
    d = (X.shape[1] - N_SCALARS) // N_HIDDEN_PARTS
    base = N_HIDDEN_PARTS * d
    i_lp = base + SCALARS.index("mean_byte_lp")
    i_len = base + SCALARS.index("log_length")
    order = np.argsort(-scores)
    margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 10.0
    top = X[order[0]]
    return np.asarray([[float(scores[order[0]]), margin, float(top[i_lp]),
                        float(top[i_len])]], dtype=np.float32)


class Calibrator:
    """A logistic verifier on standardised features plus a precision threshold.

    `prob` is P(top span exactly right | features). The threshold is chosen on
    a calibration split for a target precision; when no threshold reaches the
    target the calibrator abstains everywhere, which is the honest answer and
    is reported as zero coverage rather than hidden.
    """

    def __init__(self, mu, sd, coef, bias, threshold=None,
                 target_precision=None):
        self.mu = np.asarray(mu, dtype=np.float32)
        self.sd = np.asarray(sd, dtype=np.float32)
        self.coef = np.asarray(coef, dtype=np.float32)
        self.bias = float(bias)
        self.threshold = threshold
        self.target_precision = target_precision
        # Every target the caller asked about, so one artifact can answer for
        # several precision promises instead of silently keeping the last.
        self.thresholds = ({} if threshold is None
                           else {target_precision: threshold})

    def _z(self, X):
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mu) / self.sd

    def prob(self, X):
        z = self._z(X) @ self.coef + self.bias
        return 1.0 / (1.0 + np.exp(-z))

    @classmethod
    def fit(cls, X, y, l2=1e-3, steps=600, lr=0.2):
        """Fit the verifier by gradient descent; no sklearn, no hidden state."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        mu = X.mean(0)
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0
        Z = (X - mu) / sd
        n, k = Z.shape
        coef = np.zeros(k, dtype=np.float32)
        bias = 0.0
        for _ in range(steps):
            p = 1.0 / (1.0 + np.exp(-(Z @ coef + bias)))
            err = p - y
            g = Z.T @ err / n + l2 * coef
            gb = float(err.mean())
            coef -= lr * g.astype(np.float32)
            bias -= lr * gb
        return cls(mu, sd, coef, bias)

    def choose_threshold(self, X, y, target_precision=0.8, min_coverage=0.02):
        """The lowest threshold whose answered set reaches the target precision.

        Ties are resolved toward more coverage, and a target that no prefix
        reaches leaves the threshold at 1.0 (abstain everywhere) rather than
        silently lowering the promise.
        """
        p = self.prob(X)
        order = np.argsort(-p)
        best = None
        hit = 0
        for rank, i in enumerate(order, start=1):
            hit += int(y[i])
            precision = hit / rank
            if rank / len(order) < min_coverage:
                continue
            if precision >= target_precision:
                best = float(p[i])
        self.threshold = 1.0 if best is None else best
        self.target_precision = target_precision
        self.thresholds[target_precision] = self.threshold
        return self.threshold

    def threshold_for(self, target_precision):
        """The threshold chosen for one target, or the stored default."""
        for tp, th in self.thresholds.items():
            if tp is not None and abs(float(tp) - float(target_precision)) < 1e-6:
                return th
        return self.threshold if self.threshold is not None else 0.0

    def save(self, path):
        extra = {}
        for tp, th in self.thresholds.items():
            if tp is not None:
                extra["threshold_%s" % tp] = np.array([th], dtype=np.float32)
        np.savez(path, mu=self.mu, sd=self.sd, coef=self.coef,
                 bias=np.array([self.bias], dtype=np.float32),
                 threshold=np.array([np.nan if self.threshold is None
                                     else self.threshold], dtype=np.float32),
                 target_precision=np.array([np.nan if self.target_precision is None
                                            else self.target_precision],
                                           dtype=np.float32), **extra)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            th = float(z["threshold"][0])
            tp = float(z["target_precision"][0])
            out = cls(z["mu"], z["sd"], z["coef"], float(z["bias"][0]),
                      threshold=None if math.isnan(th) else th,
                      target_precision=None if math.isnan(tp) else tp)
            for key in z.files:
                if key.startswith("threshold_") and key != "threshold":
                    out.thresholds[float(key[len("threshold_"):])] = \
                        float(z[key][0])
            return out


# ---------------------------------------------------------------------------
# The reader itself.
# ---------------------------------------------------------------------------

class NumpySpanReader(Reader):
    """Candidate generation + head reranking + calibrated abstention.

    The trunk is not called here: its hidden states and byte log-probabilities
    arrive as options, so this class is pure NumPy and testable without a GPU.
    `read` returns a Reading whose span is always a slice of the evidence.
    """

    name = "local-span"

    def __init__(self, head, calibrator=None, threshold=0.0,
                 max_tokens=6, max_candidates=120, zero_hidden=False):
        self.head = head
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.max_tokens = int(max_tokens)
        self.max_candidates = int(max_candidates)
        # The scalars-only ablation is trained with its hidden block zeroed, so
        # it has to be served that way too; feeding it real hidden states would
        # measure a head nobody trained.
        self.zero_hidden = bool(zero_hidden)

    def score(self, query, evidence, hidden, byte_lp, q_slice, ev_start):
        """(spans, X, scores) for one query/evidence pair; X rows match spans."""
        spans = candidates(query, evidence, self.max_tokens, self.max_candidates)
        if not spans:
            return spans, np.zeros((0, head_input_dim(hidden.shape[1])),
                                   dtype=np.float32), np.zeros(0, dtype=np.float32)
        X = featurize(query, evidence, spans, hidden, byte_lp, q_slice, ev_start)
        if self.zero_hidden:
            X = X.copy()
            X[:, :N_HIDDEN_PARTS * int(self.head["d"])] = 0.0
        return spans, X, head_forward(self.head, X)

    def read(self, query, evidence, hidden, byte_lp, q_slice, ev_start):
        spans, X, scores = self.score(query, evidence, hidden, byte_lp,
                                      q_slice, ev_start)
        return self.decide(evidence, spans, X, scores)

    def decide(self, evidence, spans, X, scores):
        """Apply the verifier and the calibrated threshold to scored spans."""
        if not spans:
            return Reading(None, 0.0, None, True, "no candidate span", 0)
        order = np.argsort(-scores)
        top_i = int(order[0])
        top = spans[top_i]
        top_score = float(scores[top_i])
        conf = None
        if self.calibrator is not None:
            calib = calibration_rows(X, scores)[0:1]
            conf = float(self.calibrator.prob(calib)[0])
        # The verifier: a span that is not literally the evidence slice at its
        # own coordinates is a bug in the pool, never an answer.
        if evidence[top.start:top.end] != top.text:
            return Reading(None, top_score, conf, True,
                           "span is not the evidence slice it claims", len(spans))
        if conf is not None and conf < self.threshold:
            return Reading(None, top_score, conf, True,
                           "calibrated confidence below threshold", len(spans))
        return Reading(top, top_score, conf, False, "", len(spans))


register("local-span", NumpySpanReader)
