# Personal handwriting

Learn one user's letter shapes from pages they mark, then let that small model
have a say when the same user's next page is read.  The general HTR reader is
still the fallback decision for every word it is confident about; the feature
does not introduce word lists or per-page rules.

## Module map

| File | Responsibility |
|---|---|
| `organ/handwriting/shapes.py` | Page to line bands to connected shapes, text-to-shape alignment, and the 264-value shape feature vector. |
| `organ/handwriting/marks.py` | Append-only per-user mark log and page copies under `users/<user>/ocr_personal/handwriting/`. |
| `organ/handwriting/personal.py` | Weighted k-NN classifier, model persistence, printed-control guard, promotion and promotion log. |
| `organ/handwriting/promotion.py` | Integer cross-multiplication promotion rule; Python twin of the Lean proof. |
| `organ/handwriting/read.py` | `read(page, user) -> list[LineReading]`, joining the general HTR page reader and the personal model. |
| `proofs/RebarPersonalModelPromotion.lean` | Machine-checked promotion rule. |
| `training/handwriting_measure.py` | Writer-held-out CER measurement and timing/RSS report. |
| `training/export_iam_lines.py` | Exports the registered writer-labelled IAM parquet to the measurement manifest. |

Files reserved for `fix/message-kind` (`organ/visual_ocr.py`,
`organ/ocr_quality.py`, `tests/test_visual_receipts.py`,
`tool_system/loop_moves/vision.py`, `tool_system/api_cq.py`, and
`organ/graph/`) were not touched.  The loop can call `read(page, user)`.

## Flow

1. `segment_page(image)` finds line bands and connected shapes.  Each shape
   has a page-space bbox and a fixed-size feature vector.
2. The user marks a shape with a single character (`add_mark`) or types the
   line (`add_line_mark`).  Typed text is aligned to shapes with the ink
   projection; joined cursive is split into word and character cells.
3. Marks and withdrawals are appended to `marks.jsonl`.  A withdrawal adds an
   event; old events stay on disk.  Pages are copied into the user's own
   `pages/` directory.
4. `promote_personal_model(user)` trains a candidate on the marked lines and
   replaces the active model only when:
   - held-back lines have strictly lower character error, and
   - the printed alphabet/digit control is no worse.
   Rejected candidates leave the old model in place and write the reason to
   `last_promotion.json` and `promotions.jsonl`.  Adding or withdrawing marks
   triggers this gate automatically; `auto_promote=False` defers it.
5. `read(page, user)` requires a personal model, requires the general HTR
   model, and raises `HandwritingError` for an unreadable image or missing
   model.  Each word reports `source`/`decided_by` as `general` or `personal`;
   a line reports `general`, `personal`, or `mixed`.
   The personal word is used only when it has the same length as the general
   word, has confidence at least 0.8, and the general word's confidence is
   below 0.85.  This keeps confident general (including printed) text
   unchanged.

## API

```python
from organ.handwriting import (
    segment_page, add_line_mark, list_marks, withdraw_mark,
    promote_personal_model, read,
)

page = segment_page("note.png")
marks = add_line_mark("alice", "note.png", page.lines[0], "hello world")
result = promote_personal_model("alice")
print(result.promoted, result.message)
lines = read("next_page.png", "alice")
for line in lines:
    print(line.text, line.source)
    for word in line.words:
        print(word.text, word.decided_by)
```

## Promotion proof

The Lean model compares integer `(errors, total)` scores by exact
cross-multiplication:

- `promotion_improves_heldout`: a promoted model has a strictly lower
  held-back error rate.
- `promotion_keeps_printed_no_worse`: a promoted model does not worsen the
  printed error rate.
- `worse_heldout_refused` and `worse_printed_refused`: candidates that fail
  either condition are refused.
- `promotion_iff`: the executable Boolean is exactly the two-part rule.

`tests/test_handwriting_promotion_lean.py` compiles the proof and differentially
checks 300 random cases plus boundary equalities against
`organ.handwriting.promotion.should_promote`.  The proof is about the rule,
not about the classifier's generalization; the measurement below supplies
that empirical evidence.

## Measurement

Input: the registered `iam-handwriting-lines` subset (4,000 writer-labelled
IAM lines; `style` identifies the writer).  For each of six writers with at
least 50 lines, the first lines supplied up to 500 marks and five following
lines were held out and never marked.  The general baseline is a
leave-one-writer-out model trained on the other selected writers using the
same shape features and classifier.  CER ignores whitespace.

| Writer | Held-out lines | Ref chars | General CER | 50 marks | 200 marks | 500 marks |
|---|---:|---:|---:|---:|---:|---:|
| w000 | 5 | 189 | 0.6931 | 0.8307 | 0.8307 | 0.6825 |
| w150 | 5 | 179 | 0.7095 | 0.7765 | 0.7542 | 0.6983 |
| w151 | 5 | 196 | 0.7602 | 0.8520 | 0.8418 | 0.7755 |
| w152 | 5 | 168 | 0.7381 | 0.8631 | 0.7440 | 0.7321 |
| w153 | 5 | 161 | 0.7081 | 0.7950 | 0.7702 | 0.7453 |
| w154 | 5 | 166 | 0.6747 | 0.7651 | 0.7048 | 0.6566 |

At 500 marks, 4 of 6 writers improved over the general shape baseline
(w000, w150, w152, w154); w151 and w153 did not.  At 50 and 200 marks most
writers were worse than the general baseline.  Those are the measured
numbers, including the bad ones.

Full-pipeline check with the installed TrOCR reader on the same held-out
lines (general HTR `before`, conservative personal override `after`):

| Writer | HTR CER | 50 marks | 200 marks | 500 marks | mean HTR ms | mean read ms |
|---|---:|---:|---:|---:|---:|---:|
| w000 | 0.2711 | 0.2711 | 0.2711 | 0.2711 | 748.9 | 9.6 |
| w150 | 0.2083 | 0.2083 | 0.2083 | 0.2083 | 885.7 | 8.3 |
| w151 | 0.2638 | 0.2638 | 0.2638 | 0.2638 | 804.3 | 5.2 |
| w152 | 0.1931 | 0.1931 | 0.1931 | 0.1931 | 891.4 | 9.4 |
| w153 | 0.1313 | 0.1313 | 0.1313 | 0.1313 | 732.7 | 7.3 |
| w154 | 0.1089 | 0.1089 | 0.1089 | 0.1089 | 695.7 | 9.1 |

The conservative override did not change full-pipeline CER on these lines;
TrOCR remains the stronger reader on IAM.  The personal shape reader's gain
is real but has not yet translated into a full-pipeline gain on this data.

Printed-control CER (shape labels on a rendered alphabet/digit control;
shape-level, not the HTR pipeline):

| Writer | General | 50 marks | 200 marks | 500 marks |
|---|---:|---:|---:|---:|
| w000 | 0.9516 | 0.9516 | 1.0000 | 0.9677 |
| w150 | 0.9516 | 0.9839 | 0.9839 | 0.9677 |
| w151 | 0.9516 | 1.0000 | 0.9677 | 0.9839 |
| w152 | 0.9516 | 0.9839 | 0.9839 | 0.9839 |
| w153 | 0.9516 | 0.9677 | 0.9516 | 0.9516 |
| w154 | 0.9516 | 0.9355 | 0.9194 | 0.9355 |

These raw candidates are frequently no better than the printed control, so
the promotion gate refuses candidates that worsen the active model.  The
first model has no earlier personal model and is initialised only if it beats
the 100% placeholder; this is a known limitation of the first-model gate.
The deployed reader also leaves confident general words unchanged.  A real
user's marks would be expected to be cleaner than automatic IAM alignment,
but that has not been tested on real users.

Timing and memory (entire six-writer report): peak RSS 161.1 MB; total 34.37 s;
maximum training time per checkpoint 0.0753 s; mean HTR time per held-out page
695.7–891.4 ms; mean personal read step 5.2–9.6 ms.  This is CPU-only and far
below the 2 GB runtime budget.

## Dataset and licence

Registered with `/data/rebar-datasets/register.py` as `iam-handwriting-lines`
(84.5 MB, 4,000 rows).  Source: Hugging Face `cyttic/iam-lines-real`, a
writer-labelled line subset of the IAM Handwriting Database.  The mirror has
no licence field.  The underlying IAM database is research/non-commercial
use only; the `Teklia/IAM-line` mirror card claims MIT, so check before any
redistribution.  The official IAM page timed out during this check; this
licence caveat is recorded rather than silently assuming redistribution
rights.

## Reproduce

```bash
# One-time export (system python has pyarrow; the repo virtualenv does not).
python3 training/export_iam_lines.py \
  /data/rebar-datasets/iam-handwriting-lines/cyttic-iam.parquet \
  /var/tmp/rebar-handwriting-eval

.venv/bin/python training/handwriting_measure.py \
  --eval-dir /var/tmp/rebar-handwriting-eval \
  --out /var/tmp/rebar-handwriting-measurement.json \
  --markdown /var/tmp/rebar-handwriting-measurement.md
```
