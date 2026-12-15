#!/bin/bash
# Canonical REBAR API launcher (production, port 8791).
# Paths derive from this script; override via environment as needed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$HERE"
if [ -n "${REBAR_ENV_FILE:-}" ] && [ -f "$REBAR_ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$REBAR_ENV_FILE"
  set +a
fi
export REBAR_API_PORT="${REBAR_API_PORT:-8791}"
export REBAR_DATA_ROOT="${REBAR_DATA_ROOT:-$ROOT/tool_system/rebartools/tool_data}"
export REBAR_TOTEM="${REBAR_TOTEM:-1}"
# memory lives in ~/.rebar/memory by default; set REBAR_TOTEM_PROJECT to move it
export REBAR_DECODER="${REBAR_DECODER:-1}"
export REBAR_INTENT_CKPT="${REBAR_INTENT_CKPT:-$ROOT/models/rebar-intent-v3d.pt}"
PY="${REBAR_PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="${PYTHON:-python3}"
fi
exec "$PY" rebar_api.py
