#!/bin/bash
# Canonical LOOM API launcher (production, port 8791).
# Env is set HERE - no shell chain var passing. Exec'd into python so the
# listening PID is this script's process with exactly this environment.
cd /home/eclipse/Documents/GitHub/loom/tool_system || exit 1
set -a
source /home/eclipse/.dsh/.env
set +a
export LOOM_API_PORT=8791
export LOOM_DATA_ROOT=/data/loom/tool_data
export LOOM_TOTEM=1
export LOOM_TOTEM_PROJECT=/home/eclipse/Documents/GitHub
# intent decoder fallback: the trained byte model proposes canonical
# rephrasings when the doorman refuses; proposals replay through every gate
export LOOM_DECODER=1
export LOOM_INTENT_CKPT=/data/ornith-byte/loom8_intent_v3d.pt
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python loom_api.py
