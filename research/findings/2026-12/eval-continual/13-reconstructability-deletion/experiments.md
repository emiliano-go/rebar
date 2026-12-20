# Experiments - Reconstructability deletion

## E1 (executed, CPU) - derivation-graph deletion

- Build a toy derivation graph over 12 stored facts with redundant implications:
  e.g., A and B together imply C; C and D imply E; E is the target.
- Compare two deletion policies for a target fact: (a) delete the record that
  states it; (b) compute the minimum hitting set over all derivation routes and
  delete that set.
- After deletion, run an exhaustive closure to see whether the target is still
  derivable, and count how many protected facts each policy removed.
- Expected result: (a) leaves the target derivable while touching few records;
  (b) removes the target at the cost of more records, but no protected record
  unless it lies on every route.

## E2 (executed, CPU) - retrieval audit vs reconstruction audit

- Simulate a vector store where the target record is deleted but a paraphrase
  remains. Query with the exact text and with a paraphrase.
- Report retrieval hit rate for the exact query (0 after deletion) and
  reconstruction success from the paraphrase (nonzero).
- Decision rule (2612.21492): a passing retrieval audit is not evidence of
  deletion; require a reconstruction probe.

## E3 (plan) - identity-merge audit

- Ingest 50 two-speaker histories where each speaker has a same-relation referent
  ("my sister") with distinct attributes.
- Read the store directly and count merged entities and misfiled attributes under
  speaker-relative wording vs explicit-name wording.
- Decision rule (2612.25673): any merge rate above the explicit-name control is
  a write-path defect, regardless of answer accuracy.
