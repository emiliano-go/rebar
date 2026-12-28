"""Answering a money question over a table, with the operation in the open.

A question about a table has two halves: which operation the words name, and
what the values are. The values come from the file. The operation comes from a
catalogue of six, each with its formula and its denominator written down, so an
answer can be argued with instead of trusted.

``prover/phrase.py`` beside this package reads words into Lean statements. This
reads words into a row operation, because the part that generalises from "is n
times one still n" to "what is the roi per client" is the rename, not the
checker. What changes is the checker: a percentage is settled by exact decimal
arithmetic, and a theorem is settled by a compile.

The same three honesty rules hold it:

    an unknown word is a refusal that names it, never a silent drop, because a
    dropped word is a different question;

    a ratio is the ratio of the sums, not the mean of the ratios, and the reply
    says which denominator it used;

    a window is inclusive at both ends and is echoed, so a date range can be
    corrected rather than argued about.

Nothing here talks to a model. The catalogue is text in and numbers out, which
is what makes it testable.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from business_vocab import *  # noqa: F401,F403
from business_parse import *  # noqa: F401,F403
from business_answer import *  # noqa: F401,F403
from business_cli import *  # noqa: F401,F403



if __name__ == "__main__":
    _sys.exit(main())
