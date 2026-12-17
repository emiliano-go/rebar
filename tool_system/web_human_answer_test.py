"""Human-answer regression tests for the web lookup condenser.

A web answer is written, not pasted: a complete sentence keeps its own
words and is never prefixed with the label again, a plural that already
names the subject is kept as written, a fragment still gets a grammatical
subject, and the composed paragraph only uses content the cited snippets
carry. Citations and the sources block keep their shape.

No network, no engine, no LLM: fixed snippets are fed to the condenser.

Run: .venv/bin/python tool_system/web_human_answer_test.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + detail) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


def content_words(text):
    text = re.sub(r"\[\d+\]", " ", text or "")
    return [w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in web_fetch.STOPWORDS]


# --- 1. a complete sentence is never prefixed with the label --------------
PLURAL = "quarks are spin-1/2 particles, which means they are fermions"
for label in ("quark", "bash"):
    out = web_fetch._definition_sentence(PLURAL, "", label)
    chk("complete sentence is not prefixed (%s)" % label,
        out == PLURAL and "is quarks are" not in out.lower(), repr(out))

FRONTED = ("Having gained widespread adoption, Bash is commonly used as "
           "the default login shell.")
out = web_fetch._definition_sentence(FRONTED, "Bash (Unix shell) - Wikipedia",
                                    "bash")
chk("a sentence whose subject follows a fronted clause is not prefixed",
    out == FRONTED and not out.startswith("Bash is Having"), repr(out))

# --- 2. a plural that already names the subject is kept as written -------
for text, subject in (
        ("quarks are spin-1/2 particles", "quark"),
        ("genes are units of heredity", "gene"),
        ("cities are dense settlements", "city")):
    chk("plural names the subject: %r" % subject,
        web_fetch._restates_subject(text, subject) is True,
        repr(web_fetch._restates_subject(text, subject)))

label_only = getattr(web_fetch, "_label_only", lambda *a: False)
chk("a bare plural label is still a label",
    label_only("Quarks", "quark") is True)
chk("a sentence about the plural is not a label",
    label_only("quarks are spin-1/2 particles", "quark") is False)

# --- 3. a fragment still gets a grammatical subject ----------------------
chk("copula fragment gets the subject",
    web_fetch._definition_sentence(
        "is an open standard", "JSON", "json") == "Json is an open standard",
    repr(web_fetch._definition_sentence("is an open standard", "JSON",
                                       "json")))

# --- 4. the copula pattern matches words, never a noun ending in s ------
LEADING = web_fetch.LEADING_COPULA
chk("a copula word matches", bool(LEADING.match("is an open standard")))
chk("a noun starting with 'is' does not match",
    not LEADING.match("island is a body of land"))
chk("a noun starting with 'was' does not match",
    not LEADING.match("wasabi is a plant"))
chk("a plural noun does not match", not LEADING.match("quarks are particles"))

# --- 5. composed answer: content is grounded, markers and sources hold --
BASH_HITS = [
    {"title": "Bash", "snippet": "Bash is a shell.",
     "url": "https://a.example/1"},
    {"title": "Bash", "snippet": "Bash is the GNU shell.",
     "url": "https://a.example/2"},
    {"title": "Bash", "snippet": "Bash is a command language.",
     "url": "https://a.example/3"},
]
summary, sources = web_fetch.digest("what is bash?", BASH_HITS)

source_tokens = set()
for hit in BASH_HITS:
    source_tokens |= set(re.findall(r"[a-z0-9]+", hit["snippet"].lower()))
missing = [w for w in content_words(summary) if w not in source_tokens]
chk("every content word of the composed answer is in the cited snippets",
    not missing, "%s :: %s" % (missing, summary))

markers = re.findall(r"\[(\d+)\]", summary)
chk("each claim carries its marker", markers == ["1", "2", "3"], str(markers))
chk("a later claim is written, not pasted verbatim",
    "Bash is the GNU shell [2]." not in summary, summary)
chk("same-subject claims are folded into one written sentence",
    "It is the GNU shell [2] and a command language [3]." in summary,
    summary)

expected_sources = "\n".join(
    "%d. [%s](%s)" % (i, h["title"], h["url"])
    for i, h in enumerate(BASH_HITS, 1))
chk("sources block is unchanged", sources == expected_sources, repr(sources))
chk("every marker has its source line",
    markers == re.findall(r"(?m)^(\d+)\.", sources),
    "%s vs %s" % (markers, re.findall(r"(?m)^(\d+)\.", sources)))
chk("digest is deterministic",
    web_fetch.digest("what is bash?", BASH_HITS)[0] == summary)

print("WEB-HUMAN-ANSWER-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
