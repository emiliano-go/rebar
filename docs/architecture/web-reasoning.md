<!-- description: How the web research organ plans a multi-hop question, gathers pages, extracts evidence, and selects an answer with citations. -->

# Web reasoning

The web research organ turns a question into a chain of lookups, reads the
pages it retrieves, and returns one answer with the evidence that supports it.
It separates query planning, evidence extraction, and answer selection so a
failure can be attributed to one stage.

The organ is deterministic and network-free at its own boundary: the caller
supplies search and fetch. That lets it run in the HTTP API, a research loop,
or an evaluation adapter without changing the reader.

## When it runs

Local documents are tried before the web. The web organ runs when the question
is open, when the local archive has no adequate evidence, or when the caller
explicitly asks for web research.

## The pipeline

1. **Plan.** Read the question into dependent hops: what must be found first,
   what must be found next, and which value is being asked for. Keep time,
   qualifiers, and formatting hints separate from the core request.
2. **Compose queries.** Build a natural sub-question for the current hop from
   the already-resolved value and the hop's relation. The query stays limited
   to the current link of the chain.
3. **Read evidence.** Turn search hits into passages. Snippet mode uses the
   summaries; fetch mode reads the page bodies. Rank passages by their relevance
   to the hop and the expected answer type.
4. **Extract candidates.** Extract typed values from the evidence: person,
   place, organization, date, number, money, or name. Relation and type cues
   score candidates; web chrome, page titles, and the question's own words are
   downweighted.
5. **Resolve the hop.** Select the best candidate. The next query follows that
   value, not the whole history of the conversation.
6. **Select the answer.** On the final hop, collect candidates of the asked
   type across the evidence, enforce the type and relation, verify support, and
   choose the answer. If no candidate is supported, abstain.
7. **Return provenance.** Render the answer with a supporting quote, the hop
   trail, and the source URLs.

## What the reader does not do

- It does not invent a value that is absent from the evidence.
- It does not turn a search summary into an answer when the summary does not
  support one.
- It does not treat a page title or related entity as the answer.
- It does not rely on a benchmark name, question id, or answer lookup.

## Organelles

- **Query composer**: one natural query per hop, with relation cues.
- **Chain resolver**: resolves the current hop and carries the value into the
  next query.
- **Evidence extractor**: typed spans, relation cues, source support.
- **Answer selector**: type contract, verification, confidence, and abstention.
- **Citation renderer**: supporting quote, hop trail, and sources.

## References

- [Organs and organelles](../body/organs.md)
- [The model](model.md)
- [Limits](limits.md)
