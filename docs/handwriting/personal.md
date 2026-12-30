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
4. `promote_personal_model(user)` selects and persists a fixed per-user
   holdout (at least 5 marked lines are needed).  A line in that holdout is
   never trained on by the old or new model; the old model records its
   `training_lines` and the active holdout is stored in `holdout.json`.
   The candidate learns the marked training lines plus augmented printed
   glyphs (the base printed control stays held out).  It replaces the active
   model only when:
   - held-back lines have strictly lower character error than the active
     model (or, for a first model, than the general printed shape reader),
   - the printed alphabet/digit control is no worse, and
   - the candidate shows a consistent shape-to-letter signal and reaches at
     least 15% held-back accuracy; a noise model is never promoted.
   With fewer than 5 marked lines nothing is promoted and the result says how
   many more lines are missing, while the marks remain stored.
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
- `trainKeys_never_heldout` and `disjoint`: a training line is never a
  held-back line; `organ.handwriting.personal.holdout_partition` and
  `holdout_disjoint` are the executable twin.

`tests/test_handwriting_promotion_lean.py` compiles the proof and differentially
checks 300 random promotion cases plus boundary equalities, and random
holdout partitions, against `organ.handwriting.promotion.should_promote` and
the holdout helpers.  The proof is about the rule and partition, not about the
classifier's generalization; the measurement below supplies that evidence.

## Measurement

Input: the registered `iam-handwriting-lines` subset (4,000 writer-labelled
IAM lines; `style` identifies the writer).  Twenty writers with at least 35
lines each were used: up to 500 marks came from lines before the test block,
and the last 10 usable lines were held out and never marked.  The general
shape baseline is leave-one-writer-out over the other 19 writers.  CER
ignores whitespace.  The complete per-writer tables are in
[measurement-20.md](measurement-20.md).

**Measured result (failure):**

- Shape reader: at 500 marks only 2 of 20 writers improved over the general
  shape baseline; at 50 and 200 marks none did.
- Full pipeline: at 50 marks 2 of 20 writers improved (w341, w551), 18 were
  unchanged and none were worse.  At 200 and 500 marks no writer changed.
  The personal model did not beat TrOCR on any writer.
- Peak RSS: 389.1 MB.  Total measurement time: 181.04 s.  Maximum training
  time per checkpoint: 0.0600 s.  Mean HTR time was 603–698 ms per page and
  the personal read step was 4.5–19.6 ms.  This is CPU-only and below the
  2 GB budget.

The conservative override keeps confident general words, so it cannot
degrade the full pipeline in this run, but it also rarely triggers; the
personal shape model is not yet good enough on IAM cursive to beat TrOCR.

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
  --min-lines 35 --test-lines 10 \
  --out /var/tmp/rebar-handwriting-measurement.json \
  --markdown /var/tmp/rebar-handwriting-measurement.md
```
