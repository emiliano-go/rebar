"""Dory writes messages of each kind; the same saved things appear under every kind, so that the
head learns what is wanted and not which words are in the message.

  python -m training.assistant.kind_phrases REGISTRY|more|write|named OUT   (server on 127.0.0.1:8080)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8080/v1/chat/completions"
SYSTEM = ("You write realistic messages that a person types to their assistant. One message per line, no "
          "numbering, no quotes, never answer them. Use concrete names, things, amounts and dates. Mix very short "
          "lowercase ones, chatty ones, ones with typos, and polite full sentences. Every line is different.")
# what is asked of the assistant, about a thing they keep with it
ABOUT = {
    "change": "tell the assistant something new to save about {it}, or to change, finish, cancel or delete one. "
              "Some are bare statements of what happened, with no verb like add or save",
    "ask": "look up, list, count or total what they already saved about {it}. Never adding or changing anything",
    "compute": "need arithmetic about {it}: a difference, what is left, a share per person, a yearly cost from a "
               "monthly one, a percentage, or how many days between two dates",
    "lookup": "ask a general knowledge or how-to question related to {it}, whose answer is in a book or on the web, "
              "not in their own notes",
    "cannot": "ask for something a text assistant cannot do or know, related to {it}: a prediction, a matter of "
              "taste, somebody's secret thoughts, or an action in the physical world",
}
GENERAL = {
    "change": ["state a fact about their family, home, pet, job or car for the assistant to remember",
               "correct something the assistant had saved wrong", "ask to be reminded of something",
               "ask to forget or delete something they told the assistant",
               "say what they just bought, paid, took, finished or sent, as a bare statement",
               "ask politely, as a question starting with can you or could you, to add or change something"],
    "ask": ["ask about a fact of their own life they told the assistant before (family, home, pet, sizes, dates)",
            "ask what is planned today, tomorrow, this week or on a certain day",
            "ask about their own things without a question mark, in few words",
            "ask who, where or when about people and things they have saved",
            "ask whether they already did, paid, bought or booked something"],
    "compute": ["ask for a sum, percentage, tip, discount or tax, giving the numbers",
                "ask to split a bill or share something out", "ask how many days, weeks or years between dates",
                "ask to convert units or money", "give a small word problem from daily life",
                "ask how old somebody is or will be", "ask what is left after spending or using some",
                "ask what a repeated cost comes to over a month or a year"],
    "lookup": ["ask about history", "ask about science or nature", "ask about geography", "ask about famous people",
               "ask how to do something at home", "ask what a word or term means", "ask about sport or films",
               "ask for news or live information such as weather today, prices or opening hours",
               "ask the assistant to search the web for something",
               "ask what a contract or policy they loaded says about something",
               "ask what a manual or report they loaded says", "ask about what happens in a story or holy book",
               "ask a programming question", "ask about health or medicine in general", "ask about law or money terms",
               "ask a general question without a question mark, in few lowercase words"],
    "clock": ["ask what time it is now", "ask for today's date or weekday", "ask the date tomorrow or yesterday",
              "ask which month or year it is now", "ask the time in very few words with slang or typos"],
    "chat": ["greet the assistant or say goodbye", "thank or praise the assistant",
             "ask who the assistant is or what it can do", "ask if their data stays private",
             "share a feeling in small talk, with nothing to save", "complain the assistant got it wrong",
             "ask it to repeat, shorten or explain its last answer", "ask what was said earlier in this chat",
             "say never mind, ok, or leave it"],
    "read": ["ask the assistant to read or load a file, giving its path or file name",
             "ask the assistant to index or go through a folder of documents, giving its path",
             "ask the assistant to take in a contract, report or manual from a path, in few words",
             "ask to import pdfs or text files from a folder so they can ask about them"],
    "cannot": ["ask the assistant to control lights, heating or an appliance", "ask it to play music or a film",
               "ask it to phone, email or text somebody now", "ask it to order food, tickets or a taxi",
               "ask it to predict the future", "ask what is best or prettiest, a pure matter of taste",
               "ask it to make life decisions for them", "ask for something dishonest, such as a fake document",
               "ask it to move money or buy shares", "ask what another person secretly thinks",
               "ask for weather on a day many months away"],
}
FOLLOW = {
    "change": "the second changes, cancels or corrects the thing just talked about, using a word like it, that or that one",
    "ask": "the first asks about something the person saved; the second is a very short follow-up asking the same of "
           "another person, day or detail, such as and last week, or and her number",
    "compute": "the first asks for a calculation; the second changes one number of it in a few words",
    "lookup": "the first asks a general knowledge question; the second is a very short follow-up about something related",
}


# a second helping, for what the first exam and the open data leave thin
MORE = {
    "change": ["state one fact about a relative, friend, pet or colleague, such as a birthday, a job or where they live",
               "log something in two to five words with a price, amount or day and no verb",
               "say in passing that a plan of theirs moved, ended or is off",
               "put two or three things to save in one message", "answer the assistant's question with only the new time, name or price"],
    "chat": ["greet the assistant in one to three words", "say they are tired, bored, happy or stressed",
             "answer ok, great, cool, got it or similar", "say goodnight or that they are leaving",
             "ask the assistant what it likes or thinks"],
    "read": ["ask the assistant to open, read or go through one named file", "give only a file path and the word read, load or index",
             "ask the assistant to add a pdf, contract or manual to its documents", "ask the assistant to learn from a folder of notes",
             "ask politely whether the assistant can take in a file they name"],
    "cannot": ["ask it to print, scan or post something", "ask it to pay somebody or move money between accounts",
               "ask it to pick winning numbers or bet for them", "ask which belief, team or food is best",
               "ask it to judge them as a person", "ask how many people will turn up or how something will turn out",
               "ask it to drive, cook, clean or fetch something"],
}

# new wording is asked for; and, under their own kinds, the messages that only look like it
WRITE = {
    "write": ["ask the assistant to compose a message, letter or note to somebody, saying who it is for and what it must say",
              "ask for a short text for an occasion, such as a card, a toast, an invitation or an announcement",
              "ask for a few lines of verse or a tiny story about something",
              "give a sentence of their own after a colon and ask for it in another tone",
              "give a clumsy or misspelt sentence of their own and ask for it corrected",
              "give two long sentences of their own and ask for them in fewer words",
              "ask for a description, advert or caption for a thing, giving its details",
              "ask for help putting something delicate into words for another person",
              "ask in under eight lowercase words for something to be written",
              "ask politely, as a question, for a text they can send themselves"],
    "change": ["use the word write or note to have a fact, task or date saved for later",
               "ask to change the text or title of an entry they saved"],
    "ask": ["ask what they wrote or noted earlier about something"],
    "lookup": ["ask how a kind of letter, speech or text is usually written, wanting advice and not the text",
               "ask who wrote a book, song or letter, or what a phrase means"],
    "cannot": ["ask the assistant to send, post or deliver a message right now by itself"],
    "read": ["ask what a file they name says, or for a summary of that file"],
    "chat": ["ask the assistant to say its own last answer again, shorter or simpler"],
}

# the thing is only named, with no verb: a text to be made, or something to be kept
NAMED = {
    "write": ["ask for a letter or mail to an office, firm or person about a matter, beginning with write to"],
    "change": ["name only a thing bought and its price, with no verb", "name only an appointment or event with its day, with no verb",
               "name only things to buy, with no verb", "name a card, letter, invitation or parcel that was bought, posted or is due, with its price or day"],
}


def chat(user: str, tokens: int) -> list[str]:
    body = {"temperature": 0.9, "max_tokens": tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        text = json.load(response)["choices"][0]["message"].get("content") or ""
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", x).strip().strip('"') for x in text.split("\n")]
    return [x for x in lines if 2 <= len(x) <= 220]


def more() -> list[tuple[str, str, str]]:
    out = [(kind, "general", "Write 14 messages that %s." % what) for kind, all_ in MORE.items() for what in all_ for _ in range(3)]
    return out + [("follow:" + kind, "follow", "Write 12 pairs of messages sent one after the other, each pair on one line "
                   "as: first message >> second message. In each pair %s." % what) for kind, what in FOLLOW.items() for _ in range(12)]


def write() -> list[tuple[str, str, str]]:
    return [(kind, "write", "Write 14 messages that %s. Each is about something different." % what)
            for kind, all_ in WRITE.items() for what in all_ for _ in range(6 if kind == "write" else 4)]


def named() -> list[tuple[str, str, str]]:
    return [(kind, "named", "Write 14 messages that %s. Each is about something different." % what)
            for kind, all_ in NAMED.items() for what in all_ for _ in range(5)]


def jobs(registry: Path) -> list[tuple[str, str, str]]:
    data = json.loads(registry.read_text())
    tools = data.get("tools", data)
    tools = tools if isinstance(tools, list) else [dict(v, name=k) for k, v in tools.items()]
    out = [(kind, "general", "Write 14 messages that %s." % what)
           for kind, all_ in GENERAL.items() for what in all_ for _ in range(2)]
    out += [("follow:" + kind, "follow", "Write 12 pairs of messages sent one after the other, each pair on one line as: "
             "first message >> second message. In each pair %s." % what) for kind, what in FOLLOW.items() for _ in range(4)]
    for tool in tools:
        it = "%s (%s)" % (tool["name"], tool["description"].rstrip(".").lower())
        out += [(kind, tool["name"], "Write 12 messages that %s." % what.format(it=it)) for kind, what in ABOUT.items()]
    return out


def main() -> None:
    todo, out = {"more": more, "write": write, "named": named}.get(sys.argv[1], lambda: jobs(Path(sys.argv[1])))(), Path(sys.argv[2])
    done = len(out.read_text().splitlines()) if out.exists() else 0
    with cf.ThreadPoolExecutor(2) as pool, out.open("a") as sink:
        for (kind, about, _), lines in zip(todo[done:], pool.map(lambda j: chat(j[2], 420), todo[done:])):
            sink.write(json.dumps({"kind": kind, "about": about, "lines": lines}, ensure_ascii=False) + "\n")
            sink.flush()
    print("== DONE", len(todo), flush=True)


if __name__ == "__main__":
    main()
