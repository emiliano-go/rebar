# htr-rs - handwritten text recognition organ

A Rust handwritten OCR head for REBAR. It reads a page or a single line with a
small TrOCR checkpoint (61M parameters, not a language model), entirely on the
CPU, with no Python, torch or onnxruntime in the inference path.

## Pipeline

| Stage | Where | What it does |
|---|---|---|
| Line detection | `src/lines.rs` | Sauvola local threshold, 8-connected components, median-size background filter, vertical-overlap clustering, same-row merge |
| Deskew | `src/lines.rs` | Rotates a line by the angle (-8..8 deg) that minimizes horizontal projection variance |
| Crop | `src/lines.rs` | Padded crop, upright rotation, polarity normalization, resize to 384x384 |
| Inference | `src/model.rs` | DeiT-small ViT encoder + 6-layer cross-attention decoder, ONNX through `tract` |
| Tokenizer | `src/tokenizer.rs` | SentencePiece Unigram Viterbi over a prefix trie, read from `tokenizer.json` |
| Decode | `src/decode.rs` | Greedy or length-normalized beam search; per-token log-probabilities -> geometric-mean confidence |
| Low-confidence detector | `src/decode.rs`, `src/page.rs` | A line is low-confidence below 0.55, and page results list every such line index |
| Correction | `src/correct.rs` | Whitespace cleanup, lexicon-verified glyph merges (`rn`->`m`), confusion-priced single edit on low-confidence lines only |
| Page merge | `src/page.rs` | Same-row fragment merge, reading order, page text and mean confidence |

## Build and test

```bash
cd htr-rs
cargo test --release          # 23 unit tests, no model needed
cargo build --release         # target/release/rebar-htr
```

## Model

The weights are not in the repository (250 MB). Fetch the ONNX export of
`microsoft/trocr-small-handwritten` (Xenova export) once:

```bash
scripts/fetch_htr_model.sh            # default: htr-rs/models/trocr-small-handwritten
export REBAR_HTR_MODEL_DIR=$PWD/htr-rs/models/trocr-small-handwritten
```

The export has `onnx/encoder_model.onnx`, `onnx/decoder_model.onnx` and
`tokenizer.json`. The decoder has no KV-cache inputs; each generation step
recomputes the prefix, which is the right trade for line-length sequences and
keeps the ONNX interface to two inputs.

Production setup, one command (fetches the model and builds `rebar-htr` into
its default `htr-rs/target/release` location):

```bash
scripts/setup_htr.sh
```

The organ is then active by default in `extract_ocr`; set `REBAR_OCR_HTR=0`
to opt out. `REBAR_HTR_PAGE_TIMEOUT_S` (default 30 s) and
`REBAR_HTR_MAX_LINES` (default 16) bound per-page latency;
`REBAR_HTR_PAGE_MAX_PIXELS` (default 200000) keeps full-page detection off
large scene photos and scans.

## CLI

```bash
rebar-htr page    --image page.png --model-dir DIR [--json] [--crops-dir DIR] [--beam N]
rebar-htr line    --image line.png --model-dir DIR [--json]
rebar-htr batch   --manifest lines.jsonl --out out.jsonl --model-dir DIR
rebar-htr correct --input out.jsonl --out corrected.jsonl [--lexicon FILE]
rebar-htr detect  --image page.png [--json]
rebar-htr inspect --model-dir DIR
```

`--crops-dir` writes every detected line crop as PNG so a caller can route
the low-confidence ones to another engine.

## Python organ

`organ/htr_organ.py` is the orchestration edge:

1. Tesseract runs first (fast, strong on print).
2. Lines below 55 Tesseract confidence (or empty) are cropped and sent through
   one `rebar-htr batch` process.
3. HTR text replaces a line only when its confidence beats Tesseract's by a
   margin; a page Tesseract could not read at all goes through `rebar-htr page`.
4. Results are re-indexed in reading order and returned as a normal `OcrResult`.

It is on by default in `extract_ocr` (auto mode offers low-confidence lines
to the HTR head and uses full-page detection on pages Tesseract could not read);
`REBAR_OCR_HTR=0` disables it. It falls back to plain Tesseract when the binary
or model is missing. The same kernels are exported over a C ABI
(`rebar_htr_page_json` / `rebar_htr_free`) for callers that prefer FFI over a
process.

## Measured results

CER is character error rate on the full reference text. FUNSD line recall is
the fraction of gold lines with a matching detected box (vertical and
horizontal overlap >= 0.5). OCRBench and DocVQA OCR line recall is the
normalized gold answer occurring in the OCR text.

| Set | Metric | Tesseract | HTR |
|---|---|---|---|
| IAM test lines (300) | CER | 59.57% | **6.64%** |
| IAM test lines (300) | exact line match | 0.0% | **36.0%** |
| FUNSD pages (5, 160 gold lines) | line recall | 29.4% | **75.0%** |
| FUNSD pages (5) | line precision | 71.2% | 68.6% |
| FUNSD pages (5) | matched mean IoU | 0.27 | **0.47** |
| OCRBench full 1,000 | answer exact | 8.6% | **12.7%** |
| OCRBench full 1,000 | OCR line recall | 25.6% | **30.9%** |
| OCRBench full 1,000 | abstain rate | 40.2% | **23.2%** |
| OCRBench IAM subset (50) | answer exact | 4.0% | **50.0%** |
| OCRBench IAM subset (50) | OCR line recall | 4.0% | **54.0%** |
| OCRBench IAM subset (50) | abstain rate | 60.0% | **6.0%** |
| OCRBench FUNSD/SROIE/docVQA (150) | answer exact | 12.0% | 12.0% |
| OCRBench FUNSD/SROIE/docVQA (150) | OCR line recall | 57.3% | 59.3% |
| DocVQA val shard 0 (892) | ANLS | 15.4% | **15.5%** |
| DocVQA handwritten (32) | ANLS | 0.0% | **2.0%** |
| SROIE fields (67) | mean field exact | 31.7% | 29.1% |

On FUNSD line crops the HTR CER is worse than Tesseract because the crops mix
printed form labels, multi-column rows and tiny text; TrOCR-small is a
single-line handwriting model. Line detection on those pages is still far
better than Tesseract's, which is why the page-level path uses the Rust
detector.

The head is on by default (`REBAR_OCR_HTR=0` opts out): it is a large handwriting
win and a wash on forms, receipts and overall document VQA, while adding seconds
per item (full OCRBench mean 15.0 s/item under 16-way sharded evaluation).

## Boundary

Implemented in Rust: everything from pixels to merged page text, including
the ONNX runtime.

Not implemented here, with reasons:

- **Training/fine-tuning.** No torch or GPU runtime is installed on the host;
  the organ ships the pretrained TrOCR-small handwriting model and a full
  evaluation harness instead. The pipeline is training-agnostic: a different
  ONNX encoder/decoder pair with the same interface loads unchanged.
- **Full SentencePiece normalizer.** The precompiled charsmap in
  `tokenizer.json` is a serialized double-array trie; text is whitespace-
  normalized and the metaspace marker applied instead. For Latin handwriting
  this differs only on exotic Unicode.
- **KV-cache decoding.** The exported decoder has no past-key inputs; the
  merged/cached variants exist in the export but add six cache pairs to the
  interface for a speedup that matters only past ~64 tokens.
- **Neural language-model rescoring.** "No local LLM" is a project rule; the
  corrector is a lexicon + confusion model, not a language model.
