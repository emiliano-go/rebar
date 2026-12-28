"""Have a local Dory 2.0 server write varied wording for each operation. Code checks it.

  python -m training.decision.wording   (server on 127.0.0.1:8810)

Correctness never depends on the text: a line is kept only if it names exactly the
placeholders it must, so the world still knows what was asked.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import urllib.request
from pathlib import Path

from training.decision.world import DIRECT, DOMAINS, OPS

OUT = Path(__file__).with_name("wording.json")
URL = "http://127.0.0.1:8810/v1/chat/completions"


def chat(system: str, user: str, tokens: int = 320) -> list[str]:
    body = {"model": "dory2", "temperature": 0.9, "max_tokens": tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        text = json.load(response)["choices"][0]["message"].get("content", "")
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", x).strip().strip('"') for x in text.split("\n")]
    return [x for x in lines if x]


def keeps(line: str, slots: list[str]) -> bool:
    found = re.findall(r"\b[XY]\b", line)
    return sorted(found) == sorted(slots) and 8 <= len(line) <= 220


def operations() -> dict[str, list[str]]:
    """verb key -> placeholders its request must carry."""
    out: dict[str, list[str]] = {}
    for spec in (*DOMAINS.values(), *DIRECT.values()):
        for verb, _, extra in spec["actions"]:
            out[verb] = ["X", "Y"] if extra else ["X"]
    out.update({key: op["slots"] for key, op in OPS.items()})
    return out


def one(item: tuple[str, list[str]]) -> tuple[str, dict[str, list[str]]]:
    verb, slots = item
    meaning = OPS[verb]["meaning"] if verb in OPS else (
        f"{verb.replace('_', ' ')} the item X" + (" (Y is the extra value)" if "Y" in slots else ""))
    requests = chat("You write what a person TYPES TO their assistant. Each line is the person "
                    "giving the order. Never answer or offer help. Keep the letters "
                    f"{' and '.join(slots)} exactly, as stand-ins for names. One per line.",
                    f"The order: {meaning}. Write 10 very different ways to ask for it, some "
                    "polite, some curt, some wordy.")
    plain = meaning.replace("X", "an item").replace("Y", "a value")
    descriptions = chat("You write one-line API documentation for a tool. One per line, no names "
                        "of people.", f"The tool does this: {plain}. Write 8 differently worded "
                        "descriptions.")
    return verb, {"requests": [x for x in requests if keeps(x, slots)],
                  "descriptions": [x for x in descriptions if 8 <= len(x) <= 260
                                   and not re.search(r"\b[XY]\b", x)]}


def main() -> None:
    items = list(operations().items())
    out: dict[str, dict[str, list[str]]] = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [i for i in items if i[0] not in out]
    with cf.ThreadPoolExecutor(4) as pool:
        for n, (verb, got) in enumerate(pool.map(one, todo), 1):
            out[verb] = got
            if n % 20 == 0 or n == len(todo):
                OUT.write_text(json.dumps(out, indent=0))
                kept = sum(len(v["requests"]) for v in out.values())
                print(f"== wording {n}/{len(todo)} requests kept {kept}", flush=True)
    print("== WORDING DONE", flush=True)


if __name__ == "__main__":
    main()
