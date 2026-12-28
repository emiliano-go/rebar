#!/usr/bin/env bash
# Graph-architecture tests. CPU is the target hardware, so the GPU is hidden
# unless --gpu asks for the training smoke test as well.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${REBAR_PYTHON:-.venv/bin/python}"
"$python" -c 'import pytest' 2>/dev/null || {
    echo "pytest missing: install the dev extra (pip install '.[dev]')" >&2
    exit 1
}
if [[ "${1:-}" == "--gpu" ]]; then
    export REBAR_GPU_TEST=1
else
    export CUDA_VISIBLE_DEVICES=
fi
exec "$python" -m pytest -q -p no:cacheprovider tests/test_graph_*.py tests/test_heads_*.py tests/test_internal_*.py
