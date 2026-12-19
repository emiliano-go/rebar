#!/usr/bin/env python3
"""Language-pack schema, golden corpus and locale/answer selection gates.

One pack per language is data, so the things that can silently rot are the
data itself and the two places that read it:

* every shipped pack validates and has a golden file;
* each golden sentence case still splits the way the pack says;
* the locale set and the answer bundle are derived from the packs, with
  English as the default and the fallback;
* Spanish is supported for retrieval/classification but ships no answer
  prose, so it must fall back to English rather than half-translate.

Run: python3 tool_system/language_packs_test.py
"""

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import answer_i18n  # noqa: E402
import locale_scope  # noqa: E402
from core_py import language_packs as LP  # noqa: E402
from organ.consumer import claim_rules as CR  # noqa: E402

GOLDEN = os.path.join(ROOT, "data", "languages", "golden")
FAILS = []


def gate(name, ok, detail=""):
    print("%s %-62s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:120]))
    if not ok:
        FAILS.append(name)


def main():
    packs = LP.packs()
    gate("packs load", bool(packs), [p.code or "base" for p in packs])
    gate("no external pack diagnostics", not LP.diagnostics(), LP.diagnostics())
    gate("schema file is valid JSON",
         isinstance(json.load(open(os.path.join(
             ROOT, "data", "languages", "schema.json"), encoding="utf-8")),
             dict))

    codes = [p.code for p in LP.languages()]
    gate("every built-in language is loaded",
         all(c in codes for c in ("en", "es", "fr", "de", "pt", "it", "nl")),
         codes)
    gate("codes are unique", len(codes) == len(set(codes)), codes)
    gate("every pack has a supported analyzer",
         all(p.analyzer in LP.ANALYZERS for p in packs),
         [(p.code, p.analyzer) for p in packs])

    missing = [p.code for p in LP.languages()
               if not os.path.exists(os.path.join(GOLDEN, p.code + ".json"))]
    gate("every language has a golden corpus", not missing, missing)

    for pack in LP.languages():
        path = os.path.join(GOLDEN, pack.code + ".json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            golden = json.load(fh)
        for text, expected in golden.get("sentences", []):
            got = CR.sentences(text)
            gate("%s sentences: %s" % (pack.code, text[:28]), got == expected, got)
        meta = golden.get("pack") or {}
        number, name = meta.get("month") or (0, "")
        gate("%s golden month is in its pack" % pack.code,
             name in pack.months.get(number, ()), (number, name))
        gate("%s analyzer matches its golden" % pack.code,
             pack.analyzer == meta.get("analyzer"), pack.analyzer)
        gate("%s locale flag matches its golden" % pack.code,
             pack.locale_supported == meta.get("locale_supported"),
             pack.locale_supported)
        gate("%s answer-template flag matches its golden" % pack.code,
             pack.answer_templates == meta.get("answer_templates"),
             pack.answer_templates)

    gate("SUPPORTED derives from the packs",
         locale_scope.SUPPORTED == LP.supported_locales(),
         (locale_scope.SUPPORTED, LP.supported_locales()))
    gate("English is the default locale",
         locale_scope.DEFAULT == "en" == LP.default_locale(),
         (locale_scope.DEFAULT, LP.default_locale()))
    gate("only English ships answer prose", LP.answer_locales() == ("en",),
         LP.answer_locales())
    gate("claim splitting reads the pack registry",
         CR._SPLIT_RE.pattern == LP.sentence_split_pattern()
         and CR._ABBREV_RE.pattern == LP.abbreviation_pattern())

    with locale_scope.scoped("en"):
        bundle = answer_i18n.bundle()
        gate("English selects the English bundle",
             bundle.code == "en" and not bundle.fallback, bundle)
        gate("English declined text is unchanged",
             answer_i18n.template("declined")
             == "Declined - nothing was changed.",
             answer_i18n.template("declined"))
    with locale_scope.scoped("es"):
        bundle = answer_i18n.bundle()
        gate("Spanish requests Spanish but selects the English fallback",
             bundle.requested == "es" and bundle.code == "en"
             and bundle.fallback, bundle)
        gate("Spanish gets no half-translated answer",
             answer_i18n.template("declined")
             == "Declined - nothing was changed.",
             answer_i18n.template("declined"))

    gate("unknown language is no pack",
         LP.pack("zz") is None, LP.pack("zz"))
    gate("regional codes resolve to their language",
         LP.pack("ES_uy").code == "es", LP.pack("ES_uy"))

    # A new language is a file: load one from REBAR_LANGUAGE_PACKS, beside a
    # malformed one, and prove the good pack works while the bad one becomes a
    # diagnostic instead of an import failure.
    work = tempfile.mkdtemp(prefix="langpacks_")
    saved = os.environ.get(LP.ENV_PACKS)
    try:
        with open(os.path.join(work, "xx.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "schema": LP.SCHEMA, "code": "xx", "name": "Example",
                "script": "latin", "analyzer": "latin",
                "function_words": ["alpha", "beta"],
                "months": {"1": ["primember"]},
            }, fh)
        with open(os.path.join(work, "broken.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "schema": LP.SCHEMA, "code": "yy", "name": "Broken",
                "script": "latin", "analyzer": "not-a-tokenizer",
            }, fh)
        os.environ[LP.ENV_PACKS] = work
        LP.reload()
        gate("a new language is only data",
             LP.pack("xx") is not None and LP.pack("xx").months[1] == ("primember",),
             LP.pack("xx"))
        gate("a malformed external pack is a diagnostic",
             any("broken.json" in d and "analyzer" in d
                 for d in LP.diagnostics()), LP.diagnostics())
    finally:
        if saved is None:
            os.environ.pop(LP.ENV_PACKS, None)
        else:
            os.environ[LP.ENV_PACKS] = saved
        LP.reload()
        shutil.rmtree(work, ignore_errors=True)

    print("\n%d gate(s) failed" % len(FAILS))
    print("LANGUAGE-PACKS-%s" % ("OK" if not FAILS else "FAILED"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
