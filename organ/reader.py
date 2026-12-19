"""The reader interface an answer path talks to, and the shapes it returns.

A reader is handed a query and evidence and answers with either a span of the
evidence or an abstention that says why it declined. The interface is
deliberately smaller than any particular reader:

* a span is always a slice of the evidence - start, end and the text at those
  coordinates - so an answer carries its own evidence by construction;
* an abstention is a first-class result, not an empty string: coverage and
  precision are two numbers and a reader that hides one of them inside the
  other cannot be compared with a reader that does not;
* `confidence` is the calibrated probability that the returned span is
  correct, and it is None when the reader has no calibration rather than a
  number invented from a raw score.

Readers register under a name so a caller can select one without importing a
concrete class, which is what keeps the serving path and the experiments from
growing a direct dependency on each other.
"""

from collections import namedtuple

# A span of the evidence. `score` is the reader's raw ranking score, kept
# beside the calibrated confidence because they answer different questions:
# the score orders candidates, the confidence says whether the order is right.
Span = namedtuple("Span", "start end text score")
Span.__new__.__defaults__ = (0.0,)

# What a reader returned. `span` is None exactly when `abstained` is true.
# `reason` is for a human reading a log, and `candidates` is how many spans
# stood behind the choice - a first choice out of three and a first choice out
# of four hundred are not the same claim.
Reading = namedtuple(
    "Reading", "span score confidence abstained reason candidates")
Reading.__new__.__defaults__ = (None, 0.0, None, False, "", 0)


class Reader:
    """One way of reading a span out of evidence.

    Subclasses implement `read(query, evidence, **options)`. Options are the
    reader's own (a learned reader needs trunk activations, a lexical one may
    need nothing), which is why the interface passes them through instead of
    fixing a context object that every reader would have to carry.
    """

    name = "reader"

    def read(self, query, evidence, **options):
        raise NotImplementedError


_REGISTRY = {}


def register(name, factory):
    """Make a reader constructible by name; returns the factory unchanged."""
    _REGISTRY[str(name)] = factory
    return factory


def names():
    """The registered reader names, sorted so a listing is stable."""
    return tuple(sorted(_REGISTRY))


def build(name, **options):
    """Construct a registered reader, or raise KeyError naming what exists."""
    if name not in _REGISTRY:
        raise KeyError("no reader %r; registered: %r" % (name, names()))
    return _REGISTRY[name](**options)
