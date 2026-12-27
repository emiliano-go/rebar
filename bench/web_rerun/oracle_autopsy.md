# Oracle-query autopsy: 18 dev+guard acquisition failures (26/12/26)

Queries are hand-written from question content only (zero gold injection; query_uses_gold=0). Live search/top-8 fetch; SERPs/pages cached in bench/web_cache_autopsy. Verified labels after reading gold contexts (auto checker labels had numeric false positives).

## Summary

- n: 18
- verified_a_query: 1
- verified_a_query_semantic: 1
- verified_a_total: 2
- verified_b_serp: 16
- verified_c_fetch: 0
- verified_d_extract: 0
- needs_wk: 16

Decision (pre-registered): verified query-formulation recovery 2/18 (11.1%) < 7/18 (40%) -> kill learned query constructor; do not train.

All 18 current-pipeline traces already show a wrong/empty intermediate resolved entity before/at the final hop; only 2 rows are true query-formulation hits (row 27 exact; row 30 semantic adjective "Belgian" for gold "Belgium"). Dominant unlearned blocker is hop-level entity resolution/decomposition, not final-query phrasing. Fetch blocks (403/timeout) occurred in 9 rows but almost always on irrelevant top hits; a fetched alternative existed in the two true hits.

## Rows

| id | verified cause | needs_wk | oracle query | gold | note |
|---|---|---|---|---|---|
| web_search_11 | b_serp | true | main airport birthplace most searched actor Google 2024 gates | 51 | top IMDb 403; false "51" citation substring; IMDb actor wrong chain; gold absent |
| web_search_12 | b_serp | true | president university where TIME 2024 Person of the Year undergraduate studies bachelor degree | University of North Carolina at Chapel Hill, UNC-C | query results generic; current chain resolved Donald Trump -> Wharton, not asked university/president |
| web_search_15 | b_serp | true | jungle national park largest waterfall country highest GDP growth 2024 | Amazon Rainforest, Amazon | generic GDP/country pages; gold absent; current resolved Canaima (wrong country) |
| web_search_17 | b_serp | true | ABC drama 2014 2020 character director Netflix most-watched fictional period drama 2024 Forbes | Samuel, Sam | Netflix/actor wrong entities in current chain; loose "Sam" substring false |
| web_search_18 | b_serp | true | mascot largest research university headquarters city S&P 500 company highest revenue growth 2024 | Milo the Lynx, Milo | current resolved "S&P 500" as company; query generic |
| web_search_21 | b_serp | true | CEO company largest equity stake Crystal Light lemonade brand April 2025 | Warren Buffett, Warren Edward Buffett | Crystal Light owner Kraft Heinz resolved; planner asked CEO of Kraft Heinz instead of largest equity-stake company; top hits spam/LinkedIn collisions, Kraft page rank3 |
| web_search_22 | b_serp | true | first national park birth country 2024 Formula 1 World Champion driver | 2006 | current driver wrong (Franco Colapinto); false "2006" from Kimi Antonelli birth year |
| web_search_25 | b_serp | true | release date album won Album of the Year 67th Grammy Awards 2024 | 03/29/2024 | current hop resolved Beyonce for album; top award pages lack album release date; album name absent from question |
| web_search_27 | a_query | false | release date AI model highest ARC-AGI benchmark January 2025 | 2025-01-31 | TRUE query hit: OpenAI o3 Wikipedia at rank index 4 (needs fetch depth >=5/query fix); strict 2025-01-31 on page |
| web_search_28 | b_serp | true | writer 2024 Most Influential People article premier country second-highest satellites launched 2024 | Charlie Campbell | current chain resolve empty/wrong; generic TIME pages |
| web_search_29 | b_serp | true | party leader current mayor April 2025 capital city country hosted 2024 Summer Olympics | Olivier Faure | current hop empty and fell back to NYC mayor; generic mayor pages |
| web_search_30 | a_query_semantic | false | artist created artwork highest price auction 2024 country | Belgium | TRUE semantic hit: en.thevalue rank3 says "Belgian surrealist Rene Magritte"; strict "Belgium" absent from page; top2 Artsy/Artnet 403 |
| web_search_31 | b_serp | true | president political party most votes 2024 municipal election country Forbes youngest billionaire 2024 | Valdemar Costa Neto | US-election pages due "2024 election"; wrong country; current resolved Trump |
| web_search_32 | b_serp | true | current mayor city studio created game won Game of the Year 2024 Game Awards | Yuriko Koike, Koike Yuriko | Game Awards pages lack studio city; current resolved Wildcard/Vancouver, not Team Asobi/Tokyo |
| web_search_33 | b_serp | true | founder largest museum city headquarters world's largest non-government employer 2024 | Alice Walton, Alice Louise Walton | crossword/generic pages; current resolved Smithsonian; Walmart/Bentonville/Crystal Bridges chain missing |
| web_search_34 | b_serp | true | animated movie starring Hollywood highest-paid actor 2024 first premiere | Hawaii | animation/celebrity list pages; Forbes 403 relevant intermediate actor list; no gold; current resolved US |
| web_search_37 | b_serp | true | chief financial officer company produced best-selling electric vehicle 2024 bachelor degree | 2003 | current wrong entity Grecale Folgore (car); strict "2003" false positive Tesla founded 2003; gold/list mismatch note |
| web_search_39 | b_serp | true | year company launched director highest-grossing movie 2024 first started working | 1992 | box-office pages; strict "1992" false positive year nav; current resolved 42West/2017 |
