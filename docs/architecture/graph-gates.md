<!-- description: The gates that answer a chat message before the record pipeline: assistant questions, memory and schedule. -->

# Graph gates

Each plain chat message passes these gates in order. A gate either answers it or passes it on.
Every decision is written to the turn trace.

| Gate | Answers | Turn off with |
|---|---|---|
| Assistant questions | name, what it can do, how to start, time, date, privacy, a recap of the chat, reply language | `REBAR_GRAPH_ASSISTANT=0` |
| Memory | saving and recalling facts about you, with corrections confirmed by a yes | `REBAR_GRAPH_MEMORY=0` |
| Schedule | meetings, reminders and schedule questions | `REBAR_GRAPH_SCHEDULE=0` |

All three are on by default.

The assistant gate uses a small trained classifier. Train it with
`python -m training.assistant.train`; the server refuses to start without its weights while the
gate is on. Times and dates come from the machine clock, and the recap lists what you typed.

## Memory review

The server's background tick reviews saved statements.

- An exact repeat merges into the newest one.
- A statement is retired when a later one says it changed ("now", "moved") and the thing can
  hold only one value: a name, number or favourite, or a named place or person.
- Every other difference is logged once as a conflict and both stay.
- "I am ..." statements are never retired by a later one with a different value.

Nothing is erased: a retired statement is marked superseded and every change is logged in
`memory_review.jsonl`. Each statement records when it was said. Turn review off with `REBAR_MEMORY_REVIEW=0`.
