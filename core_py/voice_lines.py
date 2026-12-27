"""The sentences REBAR writes about records, refusals, help and confirmations.

Every sentence the person reads from these paths comes from PHRASES: a
reviewed table of frames per lane. A frame uses named slots only
(``{total}``, ``{count}``, ``{title}``), and the caller supplies every value
from the record or from an exact computation. Nothing here generates prose,
and no slot can be left open: ``say`` raises rather than return a sentence
with a hole in it.

Variety comes from ``core_py.voice.choose``: the frame is seeded by the turn's
own words and rotated against the last few choices, so two replies in a row
do not open alike. The same request always gets the same wording.

Calls::

    from core_py.voice_lines import say, plain_name
    say(r, "records.sum", total="12.00", count="3 entries")
    say(r, "refusal.no_record_subject", subject=plain_name("shopping"))
    check()   # run by the tests: forbidden words, slot consistency

``r`` is the result dict the turn is answering (its ``ask`` seeds the choice);
it may be None for a hand-built answer. Lane names are keys only and never
appear in the text.
"""
import string

from core_py.voice import choose

# Words a reply must never contain. They are bookkeeping or internal vocabulary
# that reads as a form or a developer trace, not as a person talking.
FORBIDDEN = (
    "on record", "on file", "matching record", "lane", "verb", "pending",
    "say confirm", "reply confirm", "details**", "tool", "command",
    "table", "tools:", "route", "routing", "looked through",
)

PHRASES = {
    # --- totals, counts, averages, listings (render_extra) ----------------
    # Heads without a final full stop: the caller adds ":" over a table or
    # "." over a single line (render_records._head_body).
    "records.sum": (
        "That comes to **{total}** across {count}",
        "Altogether that is **{total}**, from {count}",
        "All of it adds up to **{total}** over {count}",
        "The total across {count} is **{total}**",
    ),
    "records.sum_short": (
        "That comes to **{total}**: {items}.",
        "Altogether that is **{total}**: {items}.",
        "The total is **{total}**, made up of {items}.",
    ),
    "records.count": (
        "There are {count} that match",
        "I count {count} in all",
        "That makes {count}",
    ),
    "records.empty_count": (
        "There are none yet.",
        "Nothing matches that so far, so the count is zero.",
        "I don't have any entries for that yet.",
    ),
    "records.empty_sum": (
        "Nothing has been added up yet, so the total is **0**.",
        "There is nothing to add up, so the total is **0**.",
        "There are no entries yet, so the total comes to **0**.",
    ),
    "records.average": (
        "On average that is **{average}**, across {count} (**{total}** in all)",
        "The average is **{average}** over {count}, and the total is **{total}**",
        "**{average}** on average across {count}, **{total}** altogether",
    ),
    "records.average_empty": (
        "There is nothing to average yet.",
        "There are no entries yet, so there is no average.",
    ),
    "records.group": (
        "**By {key}:**",
        "**Split by {key}:**",
        "**Broken down by {key}:**",
    ),
    "records.group_empty": (
        "**By {key}:**\nThere is nothing to show yet.",
        "**By {key}:**\nNothing has been saved under that yet.",
    ),
    "records.compare": (
        "**{a} compared with {b}**",
        "**{a} against {b}**",
        "**{a} and {b}**",
    ),
    "records.extreme": (
        "**{label}: {value}**, out of {count}",
        "**{label}: {value}**, picked from {count}",
        "**{label}: {value}**, the pick of {count}",
    ),
    "records.past": (
        "Before",
        "Earlier",
        "It changed",
    ),
    "records.none": (
        "I don't have anything saved for that yet.",
        "There is nothing saved like that yet.",
        "I don't see anything saved for that yet.",
    ),
    "records.create_fact": (
        "Got it. Your {title} is {value}{since}.",
        "Noted. Your {title} is {value}{since}.",
        "Saved. Your {title} is {value}{since}.",
    ),
    "records.create_named": (
        "Got it. {title} is {value}{since}.",
        "Noted. {title} is {value}{since}.",
        "Saved. {title} is {value}{since}.",
    ),
    "records.create": (
        "Done. I saved {record}",
        "Saved: {record}",
        "Noted: {record}",
    ),
    "records.create_many": (
        "I saved {n} items. {records}{note}",
        "Done, that is {n} saved. {records}{note}",
    ),
    "records.duplicate": (
        "That one is already saved. {record}",
        "You already have this one. {record}",
    ),
    "records.edit_value": (
        "Done. Your {title} is now {value}.",
        "Updated. Your {title} is now {value}.",
    ),
    "records.delete_value": (
        "Removed. Your {title} was {value}.",
        "Gone. Your {title} was {value}.",
    ),
    "records.edit": (
        "Done. I updated {record}",
        "Updated: {record}",
    ),
    "records.delete": (
        "Done. I removed {record}",
        "Removed: {record}",
    ),
    "records.mark": (
        "Done. I marked {record}",
        "Marked: {record}",
    ),
    # --- refusals and dead ends (render_answer) ---------------------------
    "refusal.nonexistent": (
        "I don't have anything saved for that yet.",
        "There is nothing saved like that.",
        "I don't see that one saved.",
    ),
    "refusal.no_record": (
        "I don't have that saved, and nothing you've told me covers it. I "
        "won't guess, and I won't search the web for it.",
        "Nothing you've told me covers that, so I won't guess or look it up "
        "online.",
        "That isn't saved anywhere I can see, so I won't guess or search the "
        "web.",
    ),
    "refusal.ambiguous": (
        "That could be more than one thing, so I won't pick one for you.",
        "More than one thing fits that. Which one did you mean?",
        "I can't tell which one you mean, so I haven't picked one.",
    ),
    "refusal.no_tool": (
        "I can't do that here.",
        "That isn't something I can do here.",
        "I don't have a way to do that here.",
    ),
    "refusal.tool_ambiguous": (
        "That could mean more than one thing. Can you say a little more?",
        "I can read that two ways. Which did you mean?",
        "I can take that two ways. Could you say a bit more?",
    ),
    "refusal.no_subject": (
        "I couldn't tell what this is about, so I did nothing.",
        "I lost track of what that was about, so nothing happened.",
        "I couldn't tell what to act on, so nothing happened.",
    ),
    "refusal.no_value": (
        "I couldn't tell what to save, so nothing was saved.",
        "I still need the value, so nothing was saved yet.",
        "Nothing has been saved yet. What should the value be?",
    ),
    "refusal.secret_refused": (
        "I don't store secrets, so nothing was saved.",
        "Passwords and secrets stay out of my notes, so nothing was saved.",
        "I don't keep secrets. Nothing was saved.",
    ),
    "refusal.nothing_pending": (
        "There is nothing waiting for you to confirm.",
        "Nothing is waiting on you right now.",
        "There's nothing to confirm.",
    ),
    "refusal.no_field": (
        "I don't have what that question needs, so I didn't guess.",
        "That detail isn't in what I have, so I won't guess.",
        "I can't find that detail, so I won't guess at it.",
    ),
    "refusal.comparison": (
        "That asks for two numbers at once, so I didn't pick one.",
        "That is two figures, not one, so I didn't invent a single answer.",
        "I can't answer that as one number without guessing.",
    ),
    "refusal.no_stock": (
        "I don't track what you have on hand, so I didn't answer from "
        "something else.",
        "I don't keep stock counts, so I won't answer from a different list.",
        "Stock on hand isn't something I track, so I didn't answer from "
        "another list.",
    ),
    "refusal.off_domain": (
        "That isn't something I can do. I work from your own records: "
        "meetings, expenses, books, lists and documents.",
        "I'm not a general search engine. I work from your own records: "
        "meetings, expenses, books, lists and documents.",
        "That's outside what I handle. I answer from your own records, not "
        "from the world at large.",
    ),
    "refusal.off_domain_next": (
        "If you want it looked up online, say **web** and I'll search for it.",
        "Say **web** if you'd like me to search online.",
        "I can search online for that if you say **web**.",
    ),
    "refusal.unsupported": (
        "I can't do that with {subject}.",
        "That isn't something I can do with {subject}.",
        "I can't do that one with {subject}.",
    ),
    "refusal.unsupported_can": (
        "With {subject} I can {actions}",
        "For {subject} I can {actions}",
    ),
    "refusal.no_owned": (
        "Nothing in your {subject} is assigned to you.",
        "None of your {subject} are assigned to you.",
    ),
    "refusal.no_owned_next": (
        "Ask me to show everything in your {subject}.",
        "Say the word and I'll list everything in your {subject}.",
    ),
    "refusal.web_failed": (
        "I couldn't get a web answer for that.",
        "The web didn't give me a source I can cite for that.",
        "I searched, but found nothing I could cite.",
    ),
    "refusal.web_failed_next": (
        "Try asking in a different way, or name the person, place or event.",
        "A more specific question may work better.",
        "Naming the person, place or event directly usually helps.",
    ),
    "refusal.no_record_subject": (
        "I don't have anything about that in your {subject} yet.",
        "Nothing in your {subject} matches that, so I won't guess.",
        "I couldn't find that in your {subject}.",
    ),
    "refusal.no_record_subject_next": (
        "If it's saved under another name, tell me that, or add it first.",
        "Tell me the name it's saved under, or add it first.",
        "If you call it something else, say so, or add it first.",
    ),
    "refusal.no_record_name": (
        "I don't have that saved under that name.",
        "I couldn't find anything saved under that name.",
        "Nothing saved matches that name.",
    ),
    "refusal.no_record_next": (
        "If it goes by another name, tell me that, or add it first.",
        "Tell me the name it's saved under, or add it first.",
    ),
    "refusal.unknown_subject": (
        "I don't know what '{phrase}' refers to, and nothing I have matches "
        "it.",
        "'{phrase}' doesn't match anything I have, so I can't tell what it "
        "refers to.",
        "I couldn't place '{phrase}' among what I have.",
    ),
    "refusal.unknown": (
        "I don't know what that refers to, and nothing I have matches it.",
        "I couldn't tell what that refers to.",
    ),
    "refusal.unknown_next": (
        "Say which one you mean, or what you'd like me to do with it.",
        "Which one do you mean, and what should I do with it?",
        "Name it the way you saved it, and tell me what to do.",
    ),
    # --- confirmations (render_answer, handle echoes) ---------------------
    "confirm.create": (
        "I'm ready to save {what}. Say yes to go ahead, or no to cancel.",
        "Shall I save {what}? Yes or no.",
    ),
    "confirm.edit": (
        "I'm ready to change {what}. Say yes to go ahead, or no to cancel.",
        "Shall I make that change to {what}? Yes or no.",
    ),
    "confirm.delete": (
        "I'm ready to remove {what}. Say yes to remove it, or no to keep it.",
        "Shall I remove {what}? Yes removes it, no keeps it.",
    ),
    "confirm.other": (
        "I'm ready to go ahead with {what}. Say yes or no.",
        "Shall I go ahead with {what}? Yes or no.",
    ),
    # --- help and self-description (render_answer) ------------------------
    "help.intro": (
        "A few things. I can remember what you tell me, keep your records in "
        "order, and answer from them.",
        "I work from your own records. Here is what I can do for you.",
        "Here is what I handle for you.",
    ),
    "help.areas": (
        "I can keep track of {areas}, add to them, change them and total "
        "them when that helps.",
        "I keep {areas} for you, and can add, change, total or look them up.",
    ),
    "help.facts": (
        "I can remember facts you tell me, such as family or preferences, and "
        "bring them back when you ask.",
        "Tell me things about yourself or the people you mention, and I'll "
        "recall them later.",
    ),
    "help.documents": (
        "I can read a folder of documents and answer from them, with the "
        "passage cited.",
        "Give me a folder of documents and I'll answer questions from them, "
        "quoting what they say.",
    ),
    "help.web": (
        "When your own records have no answer, I can search the web. Nothing "
        "from the web is saved, and I show where it came from.",
        "I can look things up online as a last resort, and I'll say where the "
        "answer came from.",
    ),
    "help.calc": (
        "I can do arithmetic and convert between currencies.",
        "I can work out sums and convert currencies.",
    ),
    "help.changes": (
        "Adding, changing and removing things always waits for your yes, so "
        "nothing changes until you say so.",
        "Nothing is changed or removed until you say yes.",
    ),
    "help.code": (
        "I can also review code and draft changes in a repository you point me "
        "to.",
        "For code, I can review a file or a repository you point me to.",
    ),
    "help.close": (
        "Just say what you need in your own words, and I'll ask if something "
        "is unclear.",
        "Ask in plain words. If something is unclear, I'll ask you.",
    ),
    "status.head": (
        "You're working in **{user}**.",
        "This workspace is **{user}**.",
    ),
    "status.saved": (
        "So far you have {counts} saved.",
        "Right now there is {counts} saved.",
    ),
    "status.none_saved": (
        "You haven't saved anything yet.",
        "Nothing has been saved yet.",
    ),
    "status.waiting": (
        "Nothing is waiting for your answer.",
        "Nothing is waiting on you.",
    ),
    "status.waiting_one": (
        "One change is waiting for your answer: {what}.",
        "One change is waiting on you: {what}.",
    ),
    "status.no_docs": (
        "No documents are loaded yet. Give me a folder and I'll read it.",
        "I don't have any documents yet. Point me at a folder to read.",
    ),
    "status.docs": (
        "Your documents come from **{source}**: {files} files, {size} KB.",
        "Documents are loaded from **{source}**, {files} files and {size} KB.",
    ),
    "status.docs_registered": (
        "Documents are registered from **{source}**.",
        "Your documents are registered from **{source}**.",
    ),
    "web.head": (
        "**From the web - {query}**",
        "**Found online - {query}**",
    ),
    "web.resort_head": (
        "**Web answer, as a last resort - {query}**",
        "**Nothing of yours matched, so I looked online - {query}**",
    ),
    "web.note": (
        "Fetched live from the web; nothing was saved.",
        "That came from a live lookup; nothing was saved.",
        "Live web result - nothing was recorded.",
    ),
    "web.toggle_on": (
        "**Web on miss: on**\n\nWhen my own records and the decoder both come "
        "up empty, I look the question up on the web as a last resort. Nothing "
        "is saved, the page is cited, and the answer says it came from a "
        "lookup.",
    ),
    "web.toggle_off": (
        "**Web on miss: off**\n\nIf my own records don't have an answer, I say "
        "so and stop there. I won't search the web unless you ask me to.",
    ),
    "declined": (
        "Okay, I left it as it was.",
        "Alright, nothing was changed.",
    ),
}

# Plain names for the record kinds a person sees. The engine's internal names
# (keys of the tool registry) never reach a sentence; this table is the one
# place that maps them. Unknown names fall back to their words, underscores
# turned into spaces.
PLAIN_NAMES = {
    "shopping": "shopping list",
    "expenses": "expenses",
    "facts": "facts",
    "meetings": "meetings",
    "contacts": "contacts",
    "tasks": "tasks",
    "reminders": "reminders",
    "subscriptions": "subscriptions",
    "books": "books",
    "notes": "notes",
    "meds": "medications",
    "invoices": "invoices",
    "documents": "documents",
    "travel": "travel plans",
    "goals": "goals",
    "projects": "projects",
}


def join_words(items):
    """A short list in ordinary English: "a", "a and b", "a, b and c"."""
    items = [str(x) for x in items if str(x)]
    if len(items) <= 1:
        return "".join(items)
    return "%s and %s" % (", ".join(items[:-1]), items[-1])


# Singular forms for a count of one: "1 fact", "1 shopping list".
SINGULAR_NAMES = {
    "expenses": "expense", "facts": "fact", "meetings": "meeting",
    "contacts": "contact", "tasks": "task", "reminders": "reminder",
    "subscriptions": "subscription", "books": "book", "notes": "note",
    "meds": "medication", "invoices": "invoice", "documents": "document",
    "travel": "travel plan", "goals": "goal", "projects": "project",
    "shopping": "shopping list",
}


def plain_name(name, count=None):
    """A record kind as a person names it: "shopping" -> "shopping list".

    With a count, the singular form is used for exactly one: "1 fact".
    """
    key = str(name or "").strip().lower()
    if not key:
        return "records"
    if count == 1 and key in SINGULAR_NAMES:
        return SINGULAR_NAMES[key]
    if count not in (None, 1) and key == "shopping":
        return "shopping lists"
    return PLAIN_NAMES.get(key, key.replace("_", " "))


def _context(r, extra):
    r = r or {}
    context = [r.get("ask") or "", r.get("tool") or "",
               r.get("action") or "", r.get("aggregate") or "",
               r.get("query") or "", r.get("reason") or ""]
    context.extend(str(x) for x in extra if x not in (None, ""))
    return context


def say(r, lane, _extra=(), **slots):
    """One sentence for this lane, in the house voice, with every slot filled.

    The frame is chosen by ``choose`` (seeded by the request, rotated against
    recent replies). Extra context values in ``_extra`` steer the seed; the
    slots are the only text the caller supplies.
    """
    options = PHRASES.get(lane)
    if not options:
        raise KeyError("no phrasing for lane %r" % lane)
    frame = choose(lane, options, *_context(r, _extra))
    needed = {f for _, f, _, _ in string.Formatter().parse(frame) if f}
    missing = sorted(needed - set(slots))
    if missing:
        raise KeyError("lane %r needs slots %s" % (lane, ", ".join(missing)))
    return frame.format(**{k: slots[k] for k in needed})


def check():
    """Problems in the phrase table, as a list of strings (empty when clean).

    Every frame in a lane must use the same slots, so a rotation can never
    change which facts a reply carries; no frame may hold a forbidden word.
    """
    problems = []
    for lane, frames in PHRASES.items():
        if not frames:
            problems.append("%s: no frames" % lane)
            continue
        slot_sets = set()
        for frame in frames:
            low = frame.lower()
            for word in FORBIDDEN:
                if word in low:
                    problems.append("%s: %r in %r" % (lane, word, frame))
            names = frozenset(
                f for _, f, _, _ in string.Formatter().parse(frame) if f)
            slot_sets.add(names)
        if len(slot_sets) > 1 and not lane.startswith(("help.", "web.",
                                                       "status.", "declined")):
            problems.append("%s: frames disagree on slots %s"
                            % (lane, sorted(map(sorted, slot_sets))))
    return problems

