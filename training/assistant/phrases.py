"""Dory writes the ways people ask about the assistant itself, and ordinary requests that
must not be mistaken for them. Written from intent descriptions only.

  python -m training.assistant.phrases   (server on 127.0.0.1:8810)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path

from training.decision.wording import chat

OUT = Path(__file__).with_name("phrases.json")
INTENTS = {
    "name": "asking the assistant what it is called or who it is",
    "capabilities": "asking the assistant what it can do or for help in general",
    "getting_started": "asking how to begin using the assistant",
    "time": "asking what time it is now",
    "date": "asking what today's date or day of the week is",
    "relative_day": "a short follow-up asking about tomorrow, yesterday or another nearby day",
    "privacy": "asking whether their information stays on this computer or is sent elsewhere",
    "how_know": "asking how the assistant knows things about them or where it gets their info",
    "recap": "asking what has been talked about so far in this conversation",
    "spanish": "asking the assistant to reply in Spanish, or whether it speaks Spanish",
    "english": "asking the assistant to go back to replying in English",
    "other": "",
}
STYLES = ["very short and lowercase", "with chat slang and dropped letters", "polite full sentences",
          "curious and casual", "with small typos", "blunt", "as a follow-up in a chat",
          "a non-native English speaker"]
_OTHER = ["saving a fact about their life or family", "adding an expense or shopping item",
          "scheduling a meeting or reminder", "asking about something they saved earlier",
          "asking to change or delete a record", "asking a general knowledge question",
          "asking to search the web or read a file", "asking for a calculation or total",
          "asking about a date of a meeting, birthday or deadline", "asking how to do a task",
          "a greeting or thanks", "asking about their tasks or contacts by name"]


def one(job: tuple[str, str]) -> tuple[str, list[str]]:
    intent, about = job
    return intent, chat("You list things a person TYPES to their assistant. One message per line, "
                        "no numbering, never answer them.",
                        f"Write 20 very different messages: {about}.", 500)


def main() -> None:
    jobs = [(k, f"{about}, {style}") for k, about in INTENTS.items() if about for style in STYLES]
    jobs += [("other", f"{about}, {style}") for about in _OTHER for style in STYLES[:6]]
    out: dict[str, set[str]] = {k: set() for k in INTENTS}
    with cf.ThreadPoolExecutor(4) as pool:
        for intent, lines in pool.map(one, jobs):
            out[intent] |= {x.lower() for x in lines if 2 <= len(x) <= 120}
    OUT.write_text(json.dumps({k: sorted(v) for k, v in out.items()}, indent=0))
    print("== PHRASES", {k: len(v) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
