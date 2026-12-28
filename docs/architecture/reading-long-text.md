<!-- description: Reading long text in many small overlapping looks, and carrying a small state across them. -->

# Reading long text

The readers see a few hundred tokens at a time, so long text is read in many small looks.

1. The text is cut into overlapping windows of sentences.
2. Two cheap filters, shared words and closeness in meaning, choose the windows worth a close look.
3. A cross-encoder ranks those windows, then the sentences in the best ones.
4. The result is a sentence quoted from the source, with its position.

The number of close looks is fixed, so the cost of a question stays flat as the text grows.

## Carried state

Over the looks, code keeps a small state:

- A later statement about the same subject replaces an earlier one, and the older one is kept as
  replaced.
- A name found in one sentence is followed to what is said about it elsewhere.

These modules are `organ/internal/looks.py` and `organ/internal/carry.py`. They are not yet wired
into documents or web search.
