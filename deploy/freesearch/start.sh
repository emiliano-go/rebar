#!/usr/bin/env bash
# Start the FreeSearch backend Rebar's web tools use.
#
#   deploy/freesearch/start.sh
#
# Port 8899: 8000 is another local app and 8888 is SearXNG. Override with
# REBAR_FREESEARCH_PORT / REBAR_FREESEARCH_HOST.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
VENV="${REBAR_SEARCH_VENV:-$ROOT/.venv}"
HOST="${REBAR_FREESEARCH_HOST:-127.0.0.1}"
PORT="${REBAR_FREESEARCH_PORT:-8899}"

if [[ ! -x "$VENV/bin/freesearch" ]]; then
  echo "freesearch is not installed in $VENV" >&2
  echo "run: uv pip install --python $VENV/bin/python 'free-search-api[mcp] @ git+https://github.com/Ethos6/free-search-api'" >&2
  exit 1
fi

# Yahoo and Bing answer from this network; DuckDuckGo and Brave do not, so
# they are left out instead of burning a timeout on every query. The
# breaker would park them anyway.
export FREESEARCH_ENGINES="${FREESEARCH_ENGINES:-yahoo,bing,wikipedia}"
export FREESEARCH_TIMEOUT="${FREESEARCH_TIMEOUT:-8}"

exec "$VENV/bin/freesearch" serve --host "$HOST" --port "$PORT" "$@"
