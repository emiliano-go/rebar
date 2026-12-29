"""Fit the decision head on labelled answers: python -m training.decision.judge_train --web DIR

An answer is one or two sentences as a reply would quote them; right when it holds the sentence
that states what was asked. Wrong ones are sentences about another thing, another fact or nothing.
Fitted on the training topics, their rewordings and real web passages; scored on other topics,
their rewordings and other web questions. The thresholds are chosen on a part of the training side.
No benchmark data.
"""
from __future__ import annotations

import argparse
import json
import datetime
import random
import subprocess
from pathlib import Path

import numpy as np

from organ.graph import judge
from organ.grounded import web_examples
from organ.grounded.examples import DEV, TEST, _value, make
from organ.grounded.quote import spans

PER_QUESTION = 4        # wrong answers kept per question, the likeliest to fool


def pairs(examples, rng) -> list[tuple[list[float], int, int]]:
    """(features, right?, question number)"""
    out = []
    for n, (question, docs, gold) in enumerate(examples):
        found = [docs[s.src][s.start:s.start + s.length] for s in spans(docs)]
        if not found:
            continue
        good = [s for s in found if s in gold]
        other = [s for s in found if s not in gold]
        rng.shuffle(other)
        answers = [(s, 1) for s in good[:2]] + [(s, 0) for s in other[:PER_QUESTION]]
        if good and other:          # the right sentence with a neighbour, as replies quote them
            answers.append((other[0] + " " + good[0], 1))
        for text, label in answers:
            out.append((judge.features(question, text), label, n))
    return out


# Real documents mostly name what they speak about ("The Amber Gull displaces ..."), and the wrong
# answer that matters is the same fact about another subject.
# The names are made of random syllables, so none can be one a test uses.
def _name(rng: random.Random) -> str:
    return "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(rng.choice((2, 3)))).title()


def _named(sentence: str, subject: str, topic: str) -> str:
    """The same fact with its subject named instead of pointed at."""
    for pointer, naming in (("Its ", f"The {subject} {topic}'s "), ("It ", f"The {subject} {topic} "),
                            ("Their ", f"The {subject} {topic}'s "), ("The ", f"The {subject} {topic}'s ")):
        if sentence.startswith(pointer):
            return naming + sentence[len(pointer):]
    return f"For the {subject} {topic}, {sentence[:1].lower()}{sentence[1:]}"


def named_pairs(split: str, n: int, seed: int) -> list[tuple[list[float], int, int]]:
    rng = random.Random(seed)
    topics = DEV if split == "dev" else TEST
    out = []
    for number in range(n):
        topic = rng.choice(sorted(topics))
        _, facts = topics[topic]
        asked, other = _name(rng), _name(rng)
        i, j = rng.sample(range(len(facts)), 2)
        question = rng.choice(facts[i][2]).format(id=asked)

        def said(k, subject):
            return _named(facts[k][1].format(v=_value(facts[k][0], rng)), subject, topic)

        source = "From %s.txt:" % asked.split()[-1].lower()
        for text, label, where in ((said(i, asked), 1, source), (said(i, other), 0, "From %s.txt:" % other.split()[-1].lower()),
                                   (said(j, asked), 0, source)):
            out.append((judge.features(question, text, where), label, number))
    return out


def fit(data, hidden=8, steps=3000, rate=0.03, ridge=1e-3, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    x = np.array([d[0] for d in data]); y = np.array([d[1] for d in data], float)
    params = [rng.normal(0, 0.3, (hidden, x.shape[1])), np.zeros(hidden), rng.normal(0, 0.3, hidden), np.zeros(1)]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        w1, b1, w2, b2 = params
        h = np.tanh(x @ w1.T + b1)
        d = (1 / (1 + np.exp(-(h @ w2 + b2))) - y) / len(y)
        dh = np.outer(d, w2) * (1 - h * h)
        grads = [dh.T @ x + ridge * w1, dh.sum(0), h.T @ d + ridge * w2, np.array([d.sum()])]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - rate * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    w1, b1, w2, b2 = params
    return {"w1": w1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": float(b2[0])}


def measure(data, ps, finish) -> dict:
    y = np.array([d[1] for d in data]); said = np.array(ps) >= finish
    return {"answers": len(data), "right_accepted": float(said[y == 1].mean()), "wrong_accepted": float(said[y == 0].mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=judge.WEIGHTS)
    a = ap.parse_args()
    rng = random.Random(0)
    fitting = pairs(make("dev", 300, 11) + make("dev", 150, 12, "", "\n\n") + make("dev", 250, 13, "en"), rng)
    web = pairs(web_examples.make(a.web / "find-dev.jsonl"), rng)
    held_web = web[len(web) * 3 // 4:]
    fitting += web[:len(web) * 3 // 4] * 3
    fitting += named_pairs("dev", 900, 15)
    check = pairs(make("dev", 200, 14, "en"), rng) + held_web + named_pairs("dev", 250, 16)
    weights = fit(fitting)
    ps = [judge.score(d[0], weights) for d in check]
    # accept: the lowest threshold that lets at most 2% of wrong answers through
    finish = next((t / 100 for t in range(5, 100) if measure(check, ps, t / 100)["wrong_accepted"] <= 0.02), 0.99)
    repair = finish / 5
    weights.update(finish=finish, repair=repair)
    weights["provenance"] = {
        "fitted": datetime.date.today().isoformat(), "examples": len(fitting), "checked_on": len(check),
        "data": "generated record and named-subject examples; web find-train/dev (see --web)", "benchmark_data": False,
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "finish": "lowest threshold with at most 2% wrong answers accepted on the check set",
        "repair": "finish / 5, set by hand"}
    a.out.write_text(json.dumps(weights))
    report = {"finish": finish, "repair": repair, "fitted_on": len(fitting)}
    tests = {"unseen topics": pairs(make("test", 300, 21), rng), "unseen reworded": pairs(make("test", 250, 22, "en"), rng),
             "unseen layout": pairs(make("test", 150, 23, "", "\n\n"), rng),
             "unseen web": pairs(web_examples.make(a.web / "find-test.jsonl"), rng),
             "unseen named subjects": named_pairs("test", 300, 24)}
    for name, data in tests.items():
        ours = measure(data, [judge.score(d[0], weights) for d in data], finish)
        verifier = [d[0][0] for d in data]        # baseline: the checker alone, at its own threshold
        report[name] = {"head": ours,
                        "accept all (rules)": {"right_accepted": 1.0, "wrong_accepted": 1.0}}
        try:
            from organ.grounded.choose import load_policy
            legacy = (load_policy()["manifest"].get("provenance", {})
                      .get("legacy_ab") or {})
            if "verify" in legacy:
                report[name]["checker alone"] = measure(
                    data, verifier, float(legacy["verify"]) / 4)
        except (OSError, ValueError):
            pass
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
