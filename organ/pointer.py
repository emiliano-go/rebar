#!/usr/bin/env python3
"""The reading path: a template from the model, a value from the document, a gate.

The three parts exist and are gated apart. A planner proposes a command
(`model/function_planner.py`), a selector picks a span out of a document (`spanselect.py`), and
the copy gate refuses a command carrying values the person did not write (`_copy_ok` in
`rebartools/tool_ctl.py`). None of them reads: five checkpoints through two different
training levers returned 0 of 177 rows where a constant template cannot answer (plan
section 2.15, item 19), so this model will not be taught to attend further than its base
does by the data it has, and the value has to come from the document by construction
rather than from a model that might.

That construction is this module, and it is deliberately thin. The one thing it
guarantees structurally is that the value in the returned command is a slice of the
document the caller supplied - not a string that happens to match, a span copied out of
the page - and it returns the offsets where the value sits, so an answer can be checked
against the document without trusting the model that proposed the template.

What it cannot do is read a value the document does not contain. A total, a difference, a
date computed from two others is not a span of anything, so it comes back refused with
that reason rather than as a plausible number. That is the honest boundary of a pointer,
and it has to be named as its own problem instead of being counted as a copy failure.
"""

from collections import namedtuple
import re

import spanselect

# A field is a label, a colon and a value, and the label is a word rather than anything
# with digits in it: `From: Vera` is a field, `Total 404` is a sentence.
FIELD = re.compile(rb"^\s*([A-Za-z][A-Za-z ]{0,14}):[ \t]*(\S.*)$")

# The literals that say a slot holds a *person* rather than a thing, which is a
# declaration of what the value denotes and not of what bytes fill it. It is read off the
# template's own words, which is something a grammar has and the answer is not: `schedule
# a meeting with X` names whom the meeting is with, so X is a person, and a record states
# its people in a header field. The table is short on purpose - the reading corpus has one
# scheduling template - and it is the same declaration a tool schema gives as a field name.
PEOPLE = (b"meeting with", b"call with", b"lunch with", b"dinner with",
          b"appointment with")


def role_for(prefix):
    """The role a template declares for a slot: `person` or `thing`.

    A role is not a kind. The kind says what bytes fill the slot; the role says what the
    value denotes, and that is what decides which half of the page the answer comes from.
    A person is stated in a record's header while an item is stated in the sentence that
    names it, and the two families are otherwise identical - both are word slots, both
    pages carry field lines, and both questions avoid the answer's own name - so reading
    the role off the kind lost `shopping` outright (70 of 70 to 12 of 70, plan section
    2.20), and reading it off the document's shape cannot work either.

    Only the prefix is read, because the relation that makes a value a person is stated
    before it: `a meeting with X` says what X is, where the tail says only what happens
    next. Trailing space is stripped from both sides, because a prefix arrives as
    `schedule a meeting with ` and a table entry written with its space is the same
    literal - getting that wrong made every family `thing`, which looked exactly like a
    declaration with nothing to say.
    """
    tail = prefix.lower().rstrip()
    if isinstance(tail, str):      # PEOPLE is bytes-domain (read_path docs)
        tail = tail.encode()
    return "person" if any(tail.endswith(word.strip()) for word in PEOPLE) else "thing"


# The literals that tell a grammar its slot holds a number rather than a token. Read off
# the template and never off the answer, the same way `PEOPLE` is: a slot followed by
# ` days` or ` dollars` is a measure, and a slot followed by ` to my shopping list` is a
# thing. Declaring a kind is also the only way to stop the two failures the pointer
# actually had - a span that ran across the template boundary, and a span that began
# inside a word - because neither is a scoring failure and no better score removes it.
MEASURES = (b" dollars", b" cents", b" days", b" weeks", b" months", b" years",
            b" minutes", b" hours", b" times", b" percent")


def declare_for(prefix, suffix, room):
    """The slot a grammar would declare for a value between `prefix` and `suffix`.

    Width, kind and role are one decision taken together, which is why all three are
    declared here rather than split between the product and whatever is measuring it: a
    measure gets digits and a short width, anything else whole tokens and a roomy one, and
    the role comes off the template's own words through `role_for`. The width stays bounded
    by `room`, the bytes actually left in the page, so a slot near the end cannot claim a
    value it has no space for.

    Returns None when the tail cannot hold even one byte, so a caller can say the value is
    unanswerable rather than silently choosing a shorter one.
    """
    if room < 1:
        return None
    role = role_for(prefix)
    if isinstance(suffix, str):
        suffix = suffix.encode()
    if suffix and suffix.startswith(MEASURES):
        return spanselect.declare(1, min(6, room), "digits", role)
    return spanselect.declare(1, min(24, room), "word", role)


# What a reading was made of. `command` is None when the reading was refused, and the
# value and its evidence are kept even then, because a refusal that cannot say what it
# would have written is hard to tell from a crash.
Reading = namedtuple("Reading", "command value evidence signals refused")


def read(document, prefix, suffix, slot, own=None, boundary=None, gate=None,
         person=None, spans=None, pool=None):
    """A command whose value was copied out of `document`, or a refusal saying why not.

    `prefix` and `suffix` are the template's own words either side of the field. They
    come from the model's proposal of the command and from the grammar, and neither knows
    the value: that gap is the point, because a model asked to fill it answers from
    memory while a selector cannot answer from anywhere except the page.

    `gate(orig, command) -> bool` is the validator, normally `ToolCtl._copy_ok` with the
    person's own words as `orig`. It is not redundant with the selector: the selector
    guarantees the *value* is a slice of the document, and the template's words can still
    carry a number nobody wrote, so a command has to pass both. A refused reading comes
    back with `command` None rather than with a command and a note, because a note beside
    a command is a note that gets dropped.

    `person` is what the gate is told the original was, when it differs from the document
    - a question and a page are both the person's words. It defaults to the document,
    which is right for a gate asking "is this on the page".
    """
    if not isinstance(slot, spanselect.Slot):
        slot = spanselect.declare(*slot)
    choice = spanselect.choose(document, slot, own=own, boundary=boundary,
                               spans=spans, pool=pool)
    if choice.span is None:
        return Reading(None, None, None, choice.signals,
                       "the document has no span inside the declared width")
    value = choice.span
    at = document.find(value)
    if at < 0:                 # the selector cannot produce this; if it does, be loud
        raise AssertionError("the selector returned a span the document does not hold")
    evidence = (at, at + len(value))
    command = prefix + value + suffix
    if gate is not None and not gate(document if person is None else person, command):
        return Reading(None, value, evidence, choice.signals,
                       "the command carries something the person did not write")
    return Reading(command, value, evidence, choice.signals, None)


def record_spans(document, anchor, slot, max_blocks=4):
    """The field values of the record whose body a question points at, and how many.

    A meeting note is a header and a body: the question names the body - who is free
    saturday at 6pm - and the answer is a header field, `From: Vera`. Blocks are separated
    by blank lines, and there the blank line separates the headers from the body rather
    than one record from the next, so the headers are the run of blocks directly above the
    matched line. That makes the read one step up the page instead of a search of it, and
    no model is asked: a field is a label and the bytes after its colon.

    Measured before this was written, on the 56 `meeting` rows: the value sits on a
    field-styled line in all 56, and the day and time sit in a *different* blank-line block
    in all 56. So the structure is the mechanism rather than an inference.

    What it cannot do is tell whether the answer is a field or the line itself. `shopping`
    values sit in the sentence - `we are nearly out of detergent` - so a caller that applies
    this by slot kind alone takes `From: Ivo` from the message above and loses that family
    outright (100% to 17.1%, plan section 2.20). It is therefore a capability a caller has
    to choose, and choosing it correctly needs the slot's role declared rather than guessed.
    """
    if not isinstance(slot, spanselect.Slot):
        slot = spanselect.declare(*slot)
    blocks, start = [], 0
    for match in re.finditer(rb"\n[ \t]*\n", document):
        blocks.append((start, match.start()))
        start = match.end()
    blocks.append((start, len(document)))
    at = None
    for i, (lo, hi) in enumerate(blocks):
        if lo <= anchor < hi:
            at = i
            break
    if at is None:
        return set(), 0
    values, fields = [], 0
    step = at - 1
    while step >= 0 and at - step <= max_blocks:
        found = []
        for line in document[blocks[step][0]:blocks[step][1]].split(b"\n"):
            match = FIELD.match(line)
            if match:
                found.append(match.group(2))
        if not found:
            break
        values.extend(found)
        fields += len(found)
        step -= 1
    spans = set()
    for value in values:
        spans.update(spanselect.candidates(value, slot))
    return spans, fields


def computed(reason=None):
    """A reading that says the value is not in the document at all.

    Arithmetic on two copied values is the case this exists for: the operands can be read
    and the result still has no span in the page, so the path has to be able to say "this
    one is not a copy" rather than choosing the nearest number and calling it grounded.
    """
    return Reading(None, None, None, 0,
                   reason or "the value is computed, not copied, so no span holds it")
