# Experiments - live APIs and MCP reality

## E1 (MEASURED) Live scale and lexical retrieval

`/tmp/bfcl_scan/live.py` and `extra.py`: gold tool top-1/top-3 is 73.1%/96.8% on
live_multiple and 100%/100% on live_simple by simple token overlap. Query
schemas average 3.5KB (max 21KB).

## E2 (MEASURED) Relevance-gate separability

Utterance-tool token overlap: 35.4% (irrelevance), 39.1% (live_irrelevance),
94.4% (live_relevance). A single overlap threshold cannot separate them
cleanly; the gate needs action/entity structure.

## E3 (PROPOSED) Pruning recall curve

For k = 1..8, measure gold-tool recall after pruning live_multiple by overlap.
Pick the smallest k with >=99% recall. Prediction: k=3 gives 96.8%, k=5 likely
>99%. Decision: cap candidates at that k and measure the score delta.

## E4 (PROPOSED) Irrelevance gate features

On irrelevance + live_irrelevance (positive class = should not call) versus
simple/multiple (should call), fit a tiny decision list: action verb present,
required-parameter entities present, tool-name token match, type match.
Report precision/recall at the operating point that keeps should-call recall
>=99%. No model training, just counts.
