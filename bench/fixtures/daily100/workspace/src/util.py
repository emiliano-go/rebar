"""Helpers shared by the workspace fixture."""


def slug(text):
    # TODO: handle unicode
    return text.lower().replace(" ", "-")


def chunk(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]
