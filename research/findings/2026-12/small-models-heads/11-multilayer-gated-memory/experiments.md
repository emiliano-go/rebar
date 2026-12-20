# Experiments for 11-multilayer-gated-memory

## Goal
Measure whether byte n-gram memory tables with channel-wise gates improve Rebar at fixed active FLOPs.

## Design
- Factor `layers_read in {1, 2, every_second, all}`.
- Factor `gate in {none, scalar, channelwise_hidden}`.
- Factor `keys in {unigram, bigram, bigram+trigram}`.
- Factor `table_size in {1M, 16M, 256M} rows`.
- Metrics: validation BPB, LME EM, BFCL overall, tokens/s on CPU, bytes read/token.

## Procedure
1. Implement the table as a deterministic hash (Engram scheme) with exact unigram + hashed bigram/trigram.
2. Insert PLE residuals after every layer (or the subset in the factor) and train each arm.
3. Measure cache behavior: working-set bytes vs CPU cache; report p50/p99 lookup latency.
4. Sweep table size at fixed active parameters to find where returns flatten.

## Controls and leakage checks
- Tables are keyed only by past bytes (causal).
- Parameter-matched control: replace the table with a dense layer of equal active FLOPs.
- No eval n-grams in the table (or measure leakage by checking whether eval sequences hit their own rows).
- Report per-seed spread.

## Cheap CPU pre-check (feasible now)
Build a hashed byte n-gram table over a text corpus and measure (a) hit rate by order, (b) collision rate
at various table sizes, (c) lookup latency for random vs sequential access. Command sketch:
`python3 ngram_table.py --corpus sample.txt --orders 1,2,3,4 --rows 1e6,1e8 --report hits,collisions,ns`.
This sizes the table and predicts whether CPU lookups are affordable before any model training.

## Expected outcome
If the paper transfers, `all layers + channelwise gate + bigram/trigram` should give the best BPB per FLOP, with one-layer and scalar-gate controls clearly worse. Table size should keep helping well past the parameter count of the backbone.
