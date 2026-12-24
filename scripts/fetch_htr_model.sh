#!/usr/bin/env bash
# Fetch the TrOCR-small handwritten ONNX export used by htr-rs.
#
# The weights are not committed (250 MB). The export is the Xenova ONNX
# conversion of microsoft/trocr-small-handwritten: a DeiT-small encoder, a
# 6-layer decoder and the XLM-R Unigram tokenizer as tokenizer.json.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/htr-rs/models/trocr-small-handwritten}"
BASE="${REBAR_HTR_MODEL_BASE:-https://huggingface.co/Xenova/trocr-small-handwritten/resolve/main}"

mkdir -p "$DEST/onnx"
for f in onnx/encoder_model.onnx onnx/decoder_model.onnx tokenizer.json config.json preprocessor_config.json; do
    if [ -s "$DEST/$f" ]; then
        echo "have $DEST/$f"
        continue
    fi
    echo "fetching $f"
    curl -L --fail --retry 3 --retry-delay 2 -o "$DEST/$f" "$BASE/$f"
done
echo "model ready at $DEST"
echo "export REBAR_HTR_MODEL_DIR=$DEST"
