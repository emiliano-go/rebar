# Fan-out hop-resolution prototype (18 acquisition failures)

Run: bench/web_rerun/fanout_autopsy.py against cached gate SERPs (top-4 fetch).
At each hop, branch over top-3 QA reader spans plus the original hop answer,
substitute into the original downstream subquestion templates, and check the
final fetched passages for gold.

## Result

- Branches >1 for 9/18 rows; 1 for rows with empty/no candidate hops.
- Auto strict flips: 1/18 (row22); loose flips: 2/18 (row15, row17).
- **Manual verification: 0/18 true flips.** All three apparent hits are false:
  - row22: candidate truncation produced "franco" replacing "franco colapinto";
    final query became "...national park established in franco"; gold 2006 came
    from unrelated text about a country changing its national-park definition.
  - row15: "Amazon" matched an Amazonian Cooperation Treaty/Canaima passage;
    not the asked jungle.
  - row17: "Sam" matched "same"/Ingenue article text; not the character first name.
- Verdict: fail the pre-registered >=4/18 credit threshold (and <2 kill
  threshold). Do not integrate fanout yet.

## Why (candidate/coverage gap, not fanout scoring)

- Correct intermediate candidates were absent from reader top-3 on most rows:
  row25 only Beyonce/Kendrick Lamar/Lauryn Hill (album Cowboy Carter absent);
  row30 only Ed Ruscha (Magritte absent); row27 only Google Gemini (OpenAI o3
  absent); row12 first two hops had zero candidates; row18 only S&P 500; row21
  had Kraft/Mondelez spans but not the largest-equity-stake owner chain.
- Several rows (11/15/34) have only a final event, so hop fanout is a no-op.
- This prototype was QA-span fanout only, not title/type-checked/query-generated
  candidate fanout; even so, it confirms no fanout gain at current recall.
- Next per advisor kill rule: coverage work (candidate recall/query variants/
  depth/structured fallback), not larger fanout.
