#!/bin/bash
# Canonical REBAR API launcher (production, port 8791).
# Env is set HERE - no shell chain var passing. Exec'd into python so the
# listening PID is this script's process with exactly this environment.
cd /home/eclipse/Documents/GitHub/rebar/tool_system || exit 1
set -a
source /home/eclipse/.dsh/.env
set +a
export REBAR_API_PORT=8791
export REBAR_DATA_ROOT=/data/rebar/tool_data
export REBAR_TOTEM=1
# memory lives in ~/.rebar/memory, beside the owner's other data
# (totem_client's default); set REBAR_TOTEM_PROJECT only to move it
# intent decoder fallback: the trained byte model proposes canonical
# rephrasings when the doorman refuses; proposals replay through every gate
export REBAR_DECODER=1
export REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python rebar_api.py
