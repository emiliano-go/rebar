# Gold-page@10 vs @4 diagnostic (Round 25)

18 acquisition failures; baseline final query per row; cached SERPs top-10;
fetched 139/173 pages (34 blocked/timeouts); fetched passages and cleaned page
text checked for BFCL gold. No SERP-title leakage.

## Result

- Auto strict hits: top4 **2/18** (rows 18,22), top10 **6/18** (11,15,18,22,30,39).
- **Manual verified gold pages: 0/18 at top4 and 0/18 at top10.** All six auto
  hits are false positives:
  - row11 rank8 Gothenburg: "51" in weather/citation;
  - row15 rank10 Manaus: mentions Amazon rainforest in a city-description
    sentence, not the asked national-park/jungle relation;
  - row18 rank2: "Milo the Bearcat" at Northwest Missouri State, not Milo the Lynx;
  - row22 rank1/8: 2006 citation/Dalai Lama visit, not park establishment;
  - row30 rank7: Cambridge Dictionary example "living in Belgium";
  - row39 rank9: Coyote vs Acme mentions 1992, not 42West launch.
- 0/18 true gold pages even after fetching all 10 results for the baseline final
  query. Fetch depth/top-k is NOT the binding constraint.

## Per-row summary

| id | hits | fetched | auto first rank | loose-only ranks | final query |
|---|---|---|---|---|---|
| web_search_11 | 10 | 9 | 8 | 1,4 | How many gates does the main airport in the birthplace of the actor most searched on Google in 2024 have |
| web_search_12 | 10 | 9 | — | — | Where did donald trump earn their bachelor's degree |
| web_search_15 | 10 | 7 | 10 | 2,5 | Which jungle surrounds the national park that has the largest waterfall in the country with the highest G |
| web_search_17 | 10 | 7 | — | 1,2,5,8,9,10 | What is the first name of innocent and naive (according to Forbes) |
| web_search_18 | 10 | 8 | 2 | — | What was the mascot of the largest research university of s & p 500 |
| web_search_21 | 10 | 8 | — | — | In April 2025, who is the CEO of kraft foods heinz |
| web_search_22 | 10 | 10 | 1 | — | In which year was the first national park established in argentina |
| web_search_25 | 9 | 9 | — | 1 | What was the release date of beyonce (in MM/DD/YYYY) |
| web_search_27 | 7 | 6 | — | — | What is the release date of google gemini (in YYYY-MM-DD) in 2025 |
| web_search_28 | 10 | 9 | — | — | Who wrote the 2024 Most Influential People article profiling the current premier of the country that laun |
| web_search_29 | 10 | 6 | — | — | Who is the party leader of the political party that the current mayor belongs to in the capital city of t |
| web_search_30 | 10 | 9 | 7 | — | Which country does ed ruscha |
| web_search_31 | 10 | 6 | — | — | who is the president of the political party that received the most votes nationwide in the 2024 municipal |
| web_search_32 | 10 | 6 | — | — | Who is the current mayor of vancouver |
| web_search_33 | 10 | 9 | — | — | Who founded the largest museum in the city where the headquarters of the world's largest non-government e |
| web_search_34 | 10 | 9 | — | — | Where did the animated movie starring Hollywood's highest-paid actor of 2024 first premiere |
| web_search_37 | 7 | 4 | — | — | Where did the chief financial officer of grecale folgore recieve his/her bachelor's degree |
| web_search_39 | 10 | 8 | 9 | — | What year was 42west launched |

## Decision

- Per pre-registered rule: gold ~0 everywhere at top10 -> query/hop target is
  binding. Kill deeper-fetch and multi-round adaptive-loop work.
- Next: annotate per-row correct intermediate entity + correct hop question and
  gold-bearing URL rank; measure hop-target accuracy (currently ~0/18).
- 34/173 unfetched pages are blocks/timeouts; their titles/model analysis show
  unrelated results; no reason to expect gold there.

