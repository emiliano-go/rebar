# Clock/aspect annotation - /data/agent-work/tcea-work/baseline.json

| clock | n | EM | F1 | judge | gold-session hit | stale-for-current | consumer violation | aspect error |
|---|---|---|---|---|---|---|---|---|
| consumer | 96 | 0.3854 | 0.4375 | 0.4479 | 0.86 | 11 | 0 | 0.5714 |
| event | 286 | 0.1713 | 0.2618 | 0.2238 | 0.8475 | 0 | 0 | 0.0789 |
| ingest | 40 | 0.2500 | 0.2915 | 0.25 | 1.0 | 0 | 0 | 0.0 |
| single | 78 | 0.3462 | 0.4534 | 0.6538 | 1.0 | 0 | 0 | 0.0 |

| type | n | EM | F1 | judge | gold-session hit | stale-for-current |
|---|---|---|---|---|---|---|
| knowledge-update | 78 | 0.4487 | 0.5062 | 0.4872 | 0.8511 | 11 |
| multi-session | 133 | 0.1128 | 0.1411 | 0.1128 | 0.8667 | 0 |
| single-session-assistant | 56 | 0.2857 | 0.3470 | 0.3036 | 1.0 | 0 |
| single-session-preference | 30 | 0.0000 | 0.1836 | 1.0 | None | 0 |
| single-session-user | 70 | 0.4714 | 0.5433 | 0.5286 | 1.0 | 0 |
| temporal-reasoning | 133 | 0.1805 | 0.3210 | 0.2331 | 0.6429 | 0 |

| error class | n | EM | F1 |
|---|---|---|---|
| abstention | 30 | 0.0000 | 0.0000 |
| no_citation | 238 | 0.2311 | 0.3213 |
| right_session | 67 | 1.0000 | 1.0000 |
| right_session_wrong_value | 72 | 0.0000 | 0.1341 |
| unknown_gold | 77 | 0.0000 | 0.1269 |
| wrong_session | 16 | 0.0625 | 0.0625 |
