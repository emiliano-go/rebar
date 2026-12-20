# Normalize the evidence budget to source units before packing

## Claim

Retrieval hits are not independent evidence units. Several hits usually belong
to the same underlying source (session, document, turn), so a nominal top-k can
spend a quarter or more of its budget restating one source while other sources
never enter. Resolve hits to a stable source identity, allocate the budget over
sources, and *then* decide how many items per source. Collapsing to exactly one
item per source is too aggressive and loses recall when a source legitimately
holds several needed facts.

## Mechanism

- Multiple channels (dense, lexical, entity, graph) return several claims from
  the same source; without a normalization boundary they each consume a slot.
- Source normalization removes duplicate addresses, but by itself only releases
  slots; a scheduler must decide which *complementary* sources fill them.
- Rendering should keep the full claim bundle of a chosen source rather than a
  single representative claim, because relations and qualifiers live around the
  answer value.
- Evaluation with a single gold location systematically undercounts systems
  when the same fact exists in several places (copies).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.23313 MemCompile | Top-20 has 20 hits but only 14.60 distinct sources; same-source hits consume 27.02% of the nominal budget and affect 97.27% of questions. Source normalization raises gold recall 48.56 -> 51.91 (+3.35); complementary scheduling then 51.91 -> 80.84 (+28.93) with distinct sources fixed at 9.988. |
| 2610.23313 | Reader view at identical packet recall 85.50%: representative claim judge 57.01, raw SourcePacket 75.32, full claim bundle 80.52. |
| 2610.26401 One Fact Many Places | 19.5% of MMLongBench-Doc test questions have a strict copy outside gold; 28% of MMDocRAG questions have a non-gold candidate alone supplying a required fact; page recall@1 underestimated by 13-24 points; crediting equivalent evidence reverses 11% of pairwise orderings among 65 systems. |
| 2612.28614 Substrate Before Synthesis | Provenance-typed memory; retracting a fact removed all 165 listed descendants; judges still flagged 28/23 disclosures of forgotten information among 69 responses -> deletion in the store is not semantic silence. |

## Local CPU experiment (this finding, real corpus)

Corpus: 1,496 sections from the 38 fetched papers (source = paper). 200 queries,
4 medium-frequency words sampled from a gold section; multi-evidence gold = all
sections containing every query word (<= 20). BM25 top-10 packing rules:

| Packing | multi-gold recall@10 | mean distinct sources | same-source non-gold slots |
|---|---|---|---|
| plain | 0.890 | 5.23 | 3.07 |
| cap 2/source | 0.824 | 7.31 | 0.83 |
| cap 3/source | 0.861 | 6.47 | 1.47 |
| source-max + round-robin | 0.703 | 10.00 | 0.07 |

Reading: 3 of 10 plain slots were consumed by non-gold sections of the gold's
own source. Capping at 2-3 buys source diversity at a small recall cost;
collapsing to one item per source loses 18.7 points of multi-gold recall
because relevant evidence often lives in several sections of the same paper.

## Contradictions and limits

- MemCompile's strong +28.93 comes from scheduling, not from normalization alone
  (+3.35); normalization is necessary but not sufficient.
- The local experiment is single-corpus and BM25-only; the gold-set definition
  (all sections with all query words) is a proxy, not human relevance.
- Single-gold evaluation errors cut both ways: a system can also be over-credited
  when an irrelevant copy happens to overlap the gold string.

## Transfer to Rebar

**Organ:** in the packing stage, dedupe candidates by source key (session id +
turn range) before budget allocation, then run complementary scheduling with a
per-source cap of 2-3 rather than 1. Render the full local claim bundle for a
chosen source.

**Expected LME effect:** multi-session and knowledge-update questions should
gain from broader session coverage; expect +2-4 pp on MS if aliasing is
currently high, and a possible small loss on single-session questions if the cap
is too tight. BFCL is mostly unaffected (no long evidence), but tool-doc
deduplication may reduce prompt size.

**Risks:** the right cap depends on the evidence distribution; set it by
held-out measurement, not by the paper's numbers.
