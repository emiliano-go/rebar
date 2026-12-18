#!/usr/bin/env bash
# Copy-paste HTTP examples for the rebar OpenAI-compatible API.
# Start the service first (loopback, 8791 by default):
#   REBAR_API_KEY=choose-something .venv/bin/python tool_system/rebar_api.py
# Then:
#   API_KEY=choose-something ./integrations/api_curl_examples.sh
set -u
BASE_URL="${BASE_URL:-http://127.0.0.1:8791}"
API_KEY="${API_KEY:-${REBAR_API_KEY:-}}"
MODEL="${MODEL:-rebar}"

if [ -z "$API_KEY" ]; then
  echo "API_KEY (or REBAR_API_KEY) is required by a default server" >&2
  echo "use REBAR_ALLOW_ANONYMOUS=1 on the server to run without one" >&2
  exit 2
fi
AUTH="Authorization: Bearer $API_KEY"
JSON="Content-Type: application/json"

say() { printf '\n== %s ==\n' "$1"; }

say "health (no key)"
curl -sS "$BASE_URL/healthz"; echo

say "models"
curl -sS -H "$AUTH" "$BASE_URL/v1/models"; echo

say "one model by id, then an unknown id"
curl -sS -H "$AUTH" "$BASE_URL/v1/models/$MODEL"; echo
curl -sS -H "$AUTH" "$BASE_URL/v1/models/does-not-exist"; echo

say "one non-streaming turn"
curl -sS -H "$AUTH" -H "$JSON" -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}" \
  "$BASE_URL/v1/chat/completions"; echo

say "one streaming turn (raw SSE)"
curl -sS -N -H "$AUTH" -H "$JSON" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}" \
  "$BASE_URL/v1/chat/completions"

say "pending confirmation, then confirm"
# Keep the first user message stable: the session id defaults to its hash.
# A unique item makes the add/remove pair work on a workspace that has run
# this script before.
ITEM="${ITEM:-probe-$(date +%s)}"
HISTORY="[{\"role\":\"user\",\"content\":\"add $ITEM to my shopping list\"}]"
curl -sS -H "$AUTH" -H "$JSON" -d "{\"model\":\"$MODEL\",\"messages\":$HISTORY}" \
  "$BASE_URL/v1/chat/completions" > /dev/null
curl -sS -H "$AUTH" -H "$JSON" -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"add $ITEM to my shopping list\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"remove $ITEM from my shopping list\"}]}" \
  "$BASE_URL/v1/chat/completions"; echo
curl -sS -H "$AUTH" -H "$JSON" -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"add $ITEM to my shopping list\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"remove $ITEM from my shopping list\"},{\"role\":\"assistant\",\"content\":\"pending\"},{\"role\":\"user\",\"content\":\"confirm\"}]}" \
  "$BASE_URL/v1/chat/completions"; echo

say "errors: wrong key, then a bad request"
curl -sS -H "Authorization: Bearer wrong" "$BASE_URL/v1/models"; echo
curl -sS -H "$AUTH" -H "$JSON" -d '{}' "$BASE_URL/v1/chat/completions"; echo

say "CORS preflight from a loopback page"
curl -sS -X OPTIONS -H "Origin: http://127.0.0.1:5173" -D - -o /dev/null "$BASE_URL/v1/chat/completions" | head -8
