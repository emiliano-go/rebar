<!-- description: The input head turns any phrasing into a typed request: tool, action and values copied from the words. -->

# Input head

The input head reads a message and returns a typed request: which tool, which action, and which
words give each value. It is off unless you enable it, and it needs trained weights.

## What it returns

| Field | Meaning |
|---|---|
| `tool` | one of the registry tools, or `none` |
| `action` | `create`, `edit`, `delete`, `query`, or `total` |
| `values` | field name to the exact words from the message |
| `when` | date and time values as ISO text, read by code |
| `sure` | confidence; below 0.6 it asks instead of acting |

Tools are not fixed classes. Each tool and action is described in words from the registry and the
model ranks those descriptions against the message, so adding a tool needs no retraining.

A message with several requests is split and read part by part. A word such as "it" or "that one"
is filled from the newest mention of the same tool in the chat; if there is none, the head asks.

## Acting on a request

Looking up and totalling run at once. Adding, changing and removing are prepared and run only
after you say yes. If more than one record matches, or a value cannot be read, it asks.

## Switches

| Variable | Effect |
|---|---|
| `REBAR_INPUT_SHADOW=1` | read each message and log the result in the trace; change nothing |
| `REBAR_INPUT_ACT=1` | let the input head answer record requests |
| `REBAR_TOOL_REGISTRY` | path of the tool registry, required by both |

The server refuses to start if a switch is on and the weights or registry are missing.

## Training

```bash
python -m training.understand.data    # a local model words typed requests sampled by code
python -m training.understand.train   # trains a plain and a looped variant, then compares
```

The evaluation compares the head with the keyword router on held-out messages, including tools
that were never trained on.
