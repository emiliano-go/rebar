<!-- description: What "learns at runtime" means in REBAR: the weights stay fixed while the workspace, records, aliases, and archive become the evidence. -->

# What "learns at runtime" means

REBAR's serving weights do not change during a live turn. What changes is the
workspace it can see. Documents, records, taught names, accepted repairs, and
the archive are read again on the next request.

That is the runtime learning model: the model is small, and your workspace is
the memory.

## What is fixed

The neural heads are fixed artifacts. They rank, select, verify, and copy; they
do not take gradients while you chat. The core heads are the discriminative
core, the pointer-copy head, and the vision/OCR heads.

## What is runtime state

| State | What it changes |
|---|---|
| Documents and archive | Which evidence can be retrieved and cited. |
| Records and facts | What tools can query and what answers can be computed from. |
| Taught names and phrasing | How the request is understood before routing. |
| Accepted repairs | Exact phrasing that bypasses a failed decode. |
| Filing routines | Where a tool or action was filed before. |
| Session referents | What a pronoun or follow-up refers to. |

Every runtime write is visible and reversible. An answer can name the record,
document span, or user utterance it came from.

## What it does not do

- It does not update neural weights during a conversation.
- It does not assume that a new document makes every related question
  answerable; retrieval still has to find the evidence.
- It does not silently turn an unsupported guess into a record.

## Optional offline adaptation

`songe` is the opt-in sleep cycle for adapting a personal head offline. It runs
outside live turns, scrubs secrets before training, mixes base anchor examples
with personal examples, and promotes only after both a workspace check and a
base regression check pass. See [Songe sleep cycle](songe-loop.md).

## Boundaries

The model gets more specific to your workspace; it does not become a
general-purpose reasoner. If the evidence is missing, the answer is still an
abstention. [Limits](../architecture/limits.md) lists the boundaries.
