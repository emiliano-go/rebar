"""Reworded and Spanish versions of the calibration questions, written by a local model.

    python -m organ.grounded.paraphrase --url http://127.0.0.1:8093

The model supplies wording only: which sentence answers each question stays fixed by the
templates in examples.py. Output: paraphrases.json beside this file.
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

from organ.grounded.examples import DEV, TEST

OUT = Path(__file__).with_name("paraphrases.json")
CODE = "X47"
ASKS = {"en": 'Write 5 different ways a person might ask: "{q}" Use different words where you can. Keep {code} exactly. '
              "One question per line, nothing else.",
        "es": 'Translate into natural Spanish, 2 different ways: "{q}" Keep {code} exactly. One question per line, nothing else.'}


def ask(url: str, prompt: str) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 300, "temperature": 0.8, "seed": 7,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def clean(text: str, question: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip().strip('"“”')
        if line.endswith("?") and CODE in line and line.lower() != question.lower() and len(line) < 160:
            out.append(line.replace(CODE, "{id}"))
    return list(dict.fromkeys(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    url = ap.parse_args().url
    got: dict = {}
    for topics in (DEV, TEST):
        for _, facts in topics.values():
            for _, _, questions in facts:
                for template in questions:
                    plain = template.format(id=CODE)
                    got[template] = {lang: clean(ask(url, p.format(q=plain, code=CODE)), plain) for lang, p in ASKS.items()}
    OUT.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    print(len(got), "templates,", sum(len(v) for g in got.values() for v in g.values()), "questions")


if __name__ == "__main__":
    main()
