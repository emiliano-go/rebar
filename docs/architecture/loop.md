<!-- description: The graph loop: big_loop.py, append-only TurnGraph (State.known), <1M shared Graph-JEPA, and exit gates. -->

# The graph loop

`big_loop.py` runs one step at a time over the append-only `TurnGraph` (`State.known`), encodes the current state with the `<1M` shared Graph-JEPA (`jepa_organs.py`), dispatches Senses (specialist encoders and MCP-only tools), and evaluates exit and repair gates.

- A request is decomposed into parts and worked one step at a time.
- Every observation and tool result is appended to `State.known`; nothing in `TurnGraph` is overwritten.
- Finishing all required parts is the exit gate. Each part and each turn have a step budget.
- A mutating or external action runs only if the request asked for it.
- A call that already succeeded, or keeps failing, is not repeated.
- Organs exchange information only through `TurnGraph` (`State.known`), so every step is traceable.

## Exit and handoff

When `big_loop.py` reaches the exit gate (either sufficient evidence in `State.known` or budget exhaustion), it hands `State.known` to the 350M Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) to emit `ANSWER`, `COMPUTE`, `CODE`, or `BASH` under Rust `llguidance` grammar masks, or a named abstention.
