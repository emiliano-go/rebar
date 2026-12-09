"""How the product compares a command, in one place.

`normalise` is the comparison the served path is judged by: a doorman does not
care about case or runs of whitespace, and a trailing period is punctuation
rather than content. It lives here so the long-document harness and the
checkpoint evaluator cannot drift apart, because two copies of a comparison are
two slightly different claims about the same model.
"""


def normalise(text):
    """Reduce a command to what a doorman would compare."""
    if text is None:
        return ""
    out = " ".join(str(text).lower().split())
    return out.strip(" .")
