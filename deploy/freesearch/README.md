# FreeSearch: the general web index for Rebar

Rebar's web tools need a general index. SearXNG is still here, but its stock
upstreams (DuckDuckGo, Brave, Google CSE) answer with CAPTCHAs and 429s from
this network, so a bare query returns nothing. FreeSearch is a self-hosted,
keyless, MIT-licensed metasearch API that queries several public engines with
browser TLS fingerprints, merges them with Reciprocal Rank Fusion and exposes
both its own JSON API and a SearXNG-compatible endpoint.

`tool_system/search_backend.py` tries FreeSearch first and SearXNG second, so
an existing SearXNG deployment keeps working unchanged.

## Install (once)

From the checkout root:

```bash
uv venv .venv
uv pip install --python .venv/bin/python \
  "free-search-api[mcp] @ git+https://github.com/Ethos6/free-search-api"
```

`.venv/` is git-ignored. FreeSearch is also on PyPI/GitHub; pin a commit in a
deployment that needs reproducibility.

## Run

```bash
deploy/freesearch/start.sh
```

It listens on `127.0.0.1:8899` (port 8000 is used by another local app, 8888 by
SearXNG). Keep it in the foreground for a terminal, or install the shipped
user unit:

```bash
mkdir -p ~/.config/systemd/user ~/.config/rebar
cp deploy/freesearch/freesearch.env.example ~/.config/rebar/freesearch.env
cp deploy/freesearch/rebar-search.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now rebar-search.service
```

## Verify

```bash
curl -s 'http://127.0.0.1:8899/health'
curl -s 'http://127.0.0.1:8899/search?q=who+invented+the+telephone' | head -c 400
curl -s 'http://127.0.0.1:8899/searxng/search?q=capital+of+france&format=json' | head -c 400
```

From Python, the integration path:

```bash
REBAR_SEARCH_URLS=http://127.0.0.1:8899/searxng \
  .venv/bin/python -c "from tool_system import web_fetch; print(web_fetch.condense('who invented the telephone')[0])"
```

## Configuration

`freesearch.env.example` documents the server knobs. Rebar's side reads:

| Variable | Meaning |
|---|---|
| `REBAR_SEARCH_URLS` | comma-separated SearXNG-compatible bases, in order |
| `REBAR_FREESEARCH_URL` | FreeSearch base for the default chain (default `http://127.0.0.1:8899`) |
| `REBAR_SEARX_URL` | legacy single SearXNG base, kept as the first backend when set |
| `REBAR_SEARX_LANG` | language sent to the backend (default `en`) |
| `REBAR_SEARCH_TIMEOUT` | seconds per backend request (default 8) |
| `REBAR_SEARCH_TIME_RANGE` | `day`/`month`/`year` forces recency; empty disables inference |
| `REBAR_EXTRACT_URL` | FreeSearch base for `/extract` page fallback |

Recency is inferred only from explicit cues ("latest", "recent", "news",
"today", "this month"), never from a historical year in the question.

## Network limits observed on this machine (2026-12-23)

| Upstream | Result |
|---|---|
| Yahoo | works, 7 results per query through FreeSearch |
| Bing | works through FreeSearch (HTML result page) |
| Wikipedia API | works, but rate-limits bursts |
| DuckDuckGo | connection timeout from this network |
| Brave | HTTP 429 |
| Google / Google CSE | redirect or "unusual traffic" |
| Mojeek, Startpage, Yandex, Qwant, Ecosia | CAPTCHA / JS challenge / 403 |
| SearXNG stock general pool | empty results; Yahoo and MDN still answer per-bang |

FreeSearch's circuit breaker parks a blocked engine for a cooldown instead of
retrying it on every query, so the working engines keep the latency low.

## Licence

FreeSearch is MIT. It queries public search result pages and public APIs; the
same legal posture as running SearXNG. No API key, account or paid quota is
involved.
