<!-- description: The three parts of REBAR: learned heads that judge, organs that own a job, and organelles that carry the specialized mechanisms. -->

# The Body of REBAR

REBAR is a body, not a single network. It has **heads** that judge, **organs**
that do the work, and **organelles** that carry the specialized mechanisms
inside an organ.

A request enters through a surface, is routed, gathers evidence, is judged by
the heads, and is answered by the organ that owns the question. Every answer
either carries its evidence or names why it abstained.

## Three words

| Word | What it is | Example |
|---|---|---|
| **Head** | A learned component with weights. It attaches to an organ and changes the probability of an answer. | Discriminative core, pointer-copy head, vision/OCR head, tool-use head |
| **Organ** | A subsystem that owns a job end to end. It is composed of organelles. | Web research, document QA, tool use, memory |
| **Organelle** | A specialized mechanism inside an organ. | Query composer, grid reader, answer selector, verification gate |

!!! note "The rule of the body"
    Organs are composed of organelles. Heads attach to organs; they are not
    organelles. A head is not an organ, and an organelle is not a head.

## At a glance

```mermaid
flowchart LR
    REQ[Request] --> SHELL[API / MCP / UI]
    SHELL --> ROUTER[Router and Policy]
    ROUTER --> ARCHIVE[Archive and Retrieval]
    ROUTER --> VISUAL[Visual]
    ROUTER --> TOOLS[Tool-Use]
    ARCHIVE --> READER[Document QA / Memory]
    READER --> CALC[Symbolic Calculation]
    READER --> VERIFY[Verification]
    READER --> WEB[Web Research]
    VISUAL --> ANSWER[Grounded answer or named abstention]
    TOOLS --> ANSWER
    CALC --> ANSWER
    VERIFY --> ANSWER
    WEB --> ANSWER
    HEADS[Heads] -.-> ROUTER
    HEADS -.-> READER
    HEADS -.-> VISUAL
    HEADS -.-> TOOLS
```

## The organs

| Organ | Job |
|---|---|
| **Router and Policy** | Decide what the request is, which organ owns it, and whether it may run. |
| **Archive and Retrieval** | Find the right passages, sessions, and documents. |
| **Document and Consumer QA** | Turn evidence into an answer and know when it is missing. |
| **Memory and Records** | Keep durable facts, documents, procedures, and episodes. |
| **Tool-Use** | Choose tools, bind arguments, and keep state across turns. |
| **Symbolic Calculation** | Do exact arithmetic and aggregation over evidence. |
| **Verification** | Decide whether evidence supports a claim and refuse when it does not. |
| **Web Research** | Answer open questions from the web when documents are not enough. |
| **Visual** | Read images, documents, charts, and handwriting. |
| **Runtime Learning** | Use corrections and workspace state without retraining the core. |
| **Safety and Contract** | Keep actions legal, confirmed, and inside the workspace. |

## How a turn moves through the body

1. **Surface.** The request arrives through the HTTP API, the `rebar-code` MCP
   server, or the `dsh-rebar` UI.
2. **Router and Policy.** The doorman decides whether this is a tool call, a
   document question, a memory question, an image question, or a refusal.
3. **Retrieval.** The archive organ finds evidence. Visual takes over when the
   request carries an image. Web runs after documents fail.
4. **Heads judge.** Heads score evidence, select spans, check support, and
   calibrate abstention. Tool heads propose calls and arguments.
5. **Organs answer.** The owning organ selects a candidate, verifies it, and
   applies its gates.
6. **Gates decide.** The contract, verification, and safety gates keep the last
   word.
7. **Answer.** The turn returns a grounded value with citations, or a named
   abstention.

## Go deeper

- [Heads](heads.md): the learned parts and what each one decides.
- [Organs and organelles](organs.md): the organ map and the machinery inside.
- [Component evaluation](policy.md): how a new component is measured.
- [Architecture overview](../architecture/index.md)
- [The model](../architecture/model.md)
