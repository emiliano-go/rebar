#!/usr/bin/env python3
"""The reading path: a template from the model, a value from the document, a gate.

The three parts exist and are gated apart. A decoder proposes a command
(`intent_decoder.py`), a selector picks a span out of a document (`spanselect.py`), and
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

import spanselect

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
        slot = spanselect.declare(slot[0], slot[1])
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


def computed(reason=None):
    """A reading that says the value is not in the document at all.

    Arithmetic on two copied values is the case this exists for: the operands can be read
    and the result still has no span in the page, so the path has to be able to say "this
    one is not a copy" rather than choosing the nearest number and calling it grounded.
    """
    return Reading(None, None, None, 0,
                   reason or "the value is computed, not copied, so no span holds it")
