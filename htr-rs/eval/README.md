# HTR evaluation

Reproducible evaluation of the handwritten OCR head on public datasets. No
benchmark answer is embedded in the organ; every number below comes from
running the recognizer and comparing with the dataset's own reference text.

## Datasets

| Dataset | Source used here | What it measures |
|---|---|---|
| IAM test lines | `Teklia/IAM-line`, `data/test.parquet` (2,915 lines) | Open handwriting, single line, full alphabet |
| FUNSD | `nielsr/funsd` parquet (149 forms) | Handwritten form pages, line detection and noisy crops |
| OCRBench | `echo840/OCRBench` test (1,000 items) | 20 OCR/VQA datasets, including IAM, FUNSD, SROIE, docVQA |
| SROIE | receipts parquet bundled with OCRBench / local `sroie/data` | Key information extraction from receipts |
| DocVQA | `lmms-lab/DocVQA` validation shard 0 | Document VQA, ANLS |

Only publicly available data is used. The model (`trocr-small-handwritten`)
was not trained on these evaluation sets here; it is the pretrained checkpoint.

## Metrics

- **CER**: character edit distance / reference length, after lowercasing and
  whitespace collapse. Lower is better.
- **exact**: fraction of lines whose normalized text equals the reference.
- **line recall**: fraction of reference line boxes matched by a detected box
  with vertical overlap and horizontal overlap each >= 0.5 (minimum span
  denominator). **Precision** is the same matching from the detector side.
- **IoU**: intersection over union of matched boxes.
- **ANLS**: 1 - edit/max(len), zeroed below 0.5, averaged over questions.

## Reproduce

Model and binary:

```bash
scripts/fetch_htr_model.sh
export REBAR_HTR_MODEL_DIR=$PWD/htr-rs/models/trocr-small-handwritten
export REBAR_HTR_BIN=$PWD/htr-rs/target/release/rebar-htr
export REBAR_MULTIBENCH_DATA=/data/agent-work/tmp/multibench-data
```

Handwriting lines (IAM):

```bash
cd /path/to/iam && python3 htr-rs/eval/iam_lines.py 300 iam_lines
$REBAR_HTR_BIN batch --manifest iam_lines/manifest.jsonl \
    --out iam_lines/htr.jsonl --model-dir $REBAR_HTR_MODEL_DIR
python3 htr-rs/eval/htr_metrics.py iam_lines/manifest.jsonl iam_lines/htr.jsonl iam_lines/tesseract.json
```

FUNSD line crops and page-level line recall:

```bash
python3 htr-rs/eval/funsd_lines.py train 5 funsd_lines
python3 htr-rs/eval/line_eval.py 5
```

OCRBench subsets (filter by dataset before running):

```bash
REBAR_OCR_HTR=1 python3 htr-rs/eval/ocrbench_subset.py out.json IAM,FUNSD,SROIE,docVQA 50
```

## Results

### Handwriting recognition (IAM test lines, 300)

| Metric | Tesseract 5.5 | rebar-htr |
|---|---|---|
| CER | 0.5957 | **0.0664** |
| WER | 0.9157 | **0.1525** |
| Exact line match | 0.0% | **36.0%** |
| Lines Tesseract read as empty (16) - HTR CER | - | 0.0758 |

HTR is 9x lower CER and reads 36% of lines exactly. Correction is neutral on
this set (0.0665 after correction), by design: lexicon rewrites are limited to
low-confidence lines.

### Line detection on handwritten forms (FUNSD, 5 pages, 160 reference lines)

| Detector | Recall | Precision | Matched mean IoU |
|---|---|---|---|
| Tesseract segmentation | 0.2938 | 0.7121 | 0.2737 |
| rebar-htr (Rust) | **0.7500** | 0.6857 | **0.4717** |

### OCRBench

Baseline is Tesseract through the existing visual organ; HTR rows enable the
handwritten head on top of it.

| Slice | Metric | Baseline | + HTR |
|---|---|---|---|
| Full 1,000 | answer exact | 0.086 | running |
| Full 1,000 | OCR line recall | 0.256 | running |
| IAM 50 | answer exact | 0.040 | **0.500** |
| IAM 50 | OCR line recall | 0.040 | **0.540** |
| IAM 50 | abstain rate | 0.600 | **0.060** |
| FUNSD/SROIE/docVQA 150 | answer exact | 0.120 | 0.120 |
| FUNSD/SROIE/docVQA 150 | OCR line recall | 0.573 | 0.593 |
| FUNSD/SROIE/docVQA 150 | abstain rate | 0.187 | 0.167 |

The HTR head is a handwriting win, not a general OCR win. On forms, receipts
and document VQA the Tesseract organ already reads the printed text and the
HTR replacement neither raises exact answers nor lowers them, while adding
seconds per page. It is therefore an opt-in head (`REBAR_OCR_HTR=1`), not a
default.

### SROIE receipts, 67 (field exact match)

| Field | Tesseract | + HTR |
|---|---|---|
| company | 0.3134 | 0.3284 |
| date | 0.4925 | 0.4179 |
| address | 0.0299 | 0.0299 |
| total | 0.4328 | 0.3881 |
| mean | **0.3171** | 0.2911 |
| all four exact | 0.0149 | 0.0149 |

### Latency

| Path | p50 | Mean |
|---|---|---|
| Tesseract only (OCRBench 1,000) | 4.4 ms | 18.2 ms |
| HTR line batch (IAM, per line) | ~1.4 s | ~1.4 s |
| HTR page mode (per page, model load included) | ~1.8 s | ~2.0 s |
| OCRBench FUNSD/SROIE/docVQA with HTR | 5.9 s | 8.3 s |
| SROIE receipts with HTR | 11.5 s | 13.7 s |

Model load and tract optimization dominate short inputs; the ONNX graphs are
loaded once per process, so batch mode amortizes them across lines.
