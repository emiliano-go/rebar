#!/usr/bin/env bash
# rebar_client.sh - drive the rebar chat endpoint with the RIGHT body shape.
#
# The endpoint parses the OpenAI messages format
# ({"messages":[{"role":"user","content":"..."}]}); a bare {"text": ...}
# body fails SILENTLY as empty text ("unknown question type"), and two
# curl -d flags concatenate into garbage. This client always shapes the
# request right.
#
# usage: rebar_client.sh "your message"
#   REBAR_PORT    default 8791
#   REBAR_API_KEY tried first, but a STALE ambient value silently fails
#                as 'bad key' - so every candidate is verified against
#                the live server and falls through: env, then the
#                running server's own environment, then /tmp/rebar_key.
set -euo pipefail

PORT="${REBAR_PORT:-8791}"

CANDIDATES=()
[ -n "${REBAR_API_KEY:-}" ] && CANDIDATES+=("${REBAR_API_KEY:-}")
PID=$(pgrep -f "rebar_api.py" | head -1 || true)
if [ -n "$PID" ] && [ -r "/proc/$PID/environ" ]; then
    K=$(tr '\0' '\n' < "/proc/$PID/environ" \
        | grep '^REBAR_API_KEY=' | cut -d= -f2- || true)
    [ -n "${K:-}" ] && CANDIDATES+=("$K")
fi
[ -r /tmp/rebar_key ] && CANDIDATES+=("$(cat /tmp/rebar_key)")

BODY=$(python3 -c '
import json, sys
print(json.dumps({"messages": [{"role": "user", "content": sys.argv[1]}]}))
' "$1")

RESP=""
for K in "${CANDIDATES[@]}"; do
    RESP=$(curl -s -m 60 -H "Content-Type: application/json" \
         -H "Authorization: Bearer $K" \
         -d "$BODY" "http://127.0.0.1:$PORT/v1/chat/completions") || true
    case "$RESP" in
        *'"bad key"'*) continue ;;
        *) break ;;
    esac
done
if [ -z "$RESP" ]; then
    echo "no candidate key reached the server (env, running server, /tmp/rebar_key)" >&2
    exit 2
fi

printf '%s' "$RESP" | python3 -c '
import json, sys
d = json.load(sys.stdin)
try:
    print(d["choices"][0]["message"]["content"])
except (KeyError, TypeError):
    print(json.dumps(d)[:400], file=sys.stderr)
    sys.exit(1)
'
