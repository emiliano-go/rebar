<!-- description: What REBAR is, why it is small, how it learns at runtime, and why it copies answers instead of generating them from memory. -->

# What REBAR is

REBAR is a local-first, copy-first Mixture-of-Organs AI model. It does not hold a world of facts in
its weights. It finds evidence in your files, records, images, tools, or the
web, and answers from that evidence.

## It is small, and that is the point

A large language model tries to carry the answer in its parameters. REBAR does
the opposite. Its learned parts are small judges: they rank evidence, point to a
span, verify support, and choose a tool. The answer comes from what REBAR read,
not from what it memorized.

That keeps the model cheap to run, inspectable, and hard to fool with a fluent
guess. It also means the model must go looking for evidence before it can answer.

## It learns at runtime

When you add a document, teach a name, accept a repair, or search online, REBAR
uses that on the next turn. The weights do not change during a live turn. The
workspace does: records, documents, learned names, and the archive are read
again when you ask.

The result is a system that gets more specific to your work without retraining a
model each time.

## It copies, then verifies

An answer is produced in one of three ways:

- **Copy.** A head selects a span or value from the evidence, and REBAR returns
  it with its source.
- **Tool call.** A head chooses a function and binds its arguments from the
  request and the schema.
- **Abstain.** The evidence or a required argument is missing, so REBAR says
  what stopped it.

A normal language model samples any plausible next token. REBAR selects from
evidence and constrained output structure. The factual content is extracted and
verified; it is not composed from parametric memory.

## What it is not

- It is not a general-purpose chatbot.
- It is not a database you can ask anything without ingesting anything.
- It is not a promise that every answer is right. It is a promise that an
  answer is grounded or the system says it could not answer.

The [limitations](../architecture/limits.md) page lists the boundaries.

## Where to go next

1. [Quickstart](quickstart.md): install it and ask a question.
2. [The Body](../body/index.md): heads, organs, and organelles.
3. [Runtime learning](learns-at-runtime.md): what changes and what does not.
4. [The model](../architecture/model.md): the architecture in one page.
