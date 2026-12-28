<!-- description: What REBAR does badly or cannot do, with the current measured scores. -->

# Known gaps

Scores are from the public benchmarks and from tests in this repository.

| Area | Measured | What is missing |
|---|---|---|
| Single tool calls (BFCL v4) | about 41 to 48 percent overall | picking the right argument values, and the right number of parallel calls |
| Multi-turn tool use (BFCL v4) | 23 percent | tool choice over several turns; the trained next-step loop passes 0 of 40 episodes and is not used |
| Web search (BFCL v4) | 22 percent | finding pages that hold the answer, and cutting the answer out of them |
| GAIA validation | 0 correct | the same, plus calculation and multi-step lookups |
| Memory recall | 0 of 155 under a strict score | returning the sentence that answers, not the whole store |
| Understanding free phrasing | keyword rules and small gates | the [input head](../architecture/input-head.md) is not trained yet |
| Writing | none by design | REBAR does not compose free text |
