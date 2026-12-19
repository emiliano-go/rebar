"""Answer wording selected per turn, with English as the safe fallback.

``locale_scope`` owns the per-turn language; this module turns it into a
template bundle. A pack ships answer templates only when its
``locale.answer_templates`` flag is true, so a language can be fully supported
for retrieval and classification while its answer prose is still deliberately
unshipped (Spanish today). Asking for such a language returns the English
bundle, never a half-translated answer.

Templates are plain strings with ``{name}`` placeholders. The English bundle is
the default and the fallback, and a missing key returns the caller's default
rather than an empty answer.
"""

import locale_scope
from core_py import language_packs as LP


class Bundle:
    """The templates one turn may use, and where they came from."""

    def __init__(self, code, templates, requested, fallback):
        self.code = code
        self.templates = dict(templates)
        self.requested = requested
        self.fallback = fallback

    def template(self, key, default=""):
        return self.templates.get(key, default)

    def __repr__(self):
        return "Bundle(%r, requested=%r, fallback=%r)" % (
            self.code, self.requested, self.fallback)


def bundle(code=None):
    """Select the answer bundle for a code, or for the current turn's locale."""
    requested = locale_scope.effective() if code is None else (
        locale_scope.normalize(code) or locale_scope.DEFAULT)
    chosen = LP.pack(requested)
    if chosen is not None and chosen.answer_templates:
        return Bundle(chosen.code, chosen.templates, requested, False)
    fallback_code = LP.default_locale()
    fallback = LP.pack(fallback_code)
    templates = fallback.templates if fallback is not None else {}
    return Bundle(fallback_code, templates, requested,
                  requested != fallback_code)


def template(key, default="", code=None):
    """One answer template in the effective language, or its English fallback."""
    return bundle(code).template(key, default)
