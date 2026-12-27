<!-- description: The graph loop: run a step, feed the result back, decide the next step, with code checking every move. -->

# The graph loop

The loop runs one call at a time through the executor, adds the result to the state, and decides
what to do next. Code bounds it and checks every step.

- A request is split into parts and worked one part at a time.
- Finishing a part is the exit gate. Each part and each turn have a step budget.
- A changing or sending action runs only if the request asked for it.
- A call that already succeeded, or keeps failing, is not repeated.
- Organs exchange information only through the evidence graph, so every step can be traced.

## Next-step ranker

A small ranker can choose each call: tools and argument values are candidates built by code, the
model ranks them, and code verifies the choice. It can list the current folder before acting and
checks that file names it uses were seen.

It solves most tasks it was trained to expect and about half of unfamiliar ones. It is not used by
the product.
