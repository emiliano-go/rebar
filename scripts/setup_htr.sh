#!/usr/bin/env bash
# One-command production setup for the handwritten OCR head (organ/htr_organ.py).
#
# Fetches the TrOCR-small ONNX export (gitignored ~250 MB) and builds the
# Rust recognizer.  The Python organ finds both default locations
# automatically (htr-rs/models/... and htr-rs/target/release/rebar-htr); no
# extra environment variables are required after this script succeeds.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/scripts/fetch_htr_model.sh" "$ROOT/htr-rs/models/trocr-small-handwritten"
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo is required to build rebar-htr" >&2
    exit 1
fi
(cd "$ROOT/htr-rs" && cargo build --release)
echo "HTR ready:"
echo "  binary: $ROOT/htr-rs/target/release/rebar-htr"
echo "  model:  $ROOT/htr-rs/models/trocr-small-handwritten"
echo "Check with: python3 -c 'from organ.htr_organ import htr_available; print(htr_available())'"
