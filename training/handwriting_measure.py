#!/usr/bin/env python3
"""Writer-held-out measurement for the personal handwriting feature.

The input is a JSONL manifest (one line per handwritten text line) with
``writer``, ``image``, ``text``, and optional ``index`` fields.  Images live
next to the manifest under ``images/``.  The registered IAM subset used by
the report can be read with ``pyarrow`` and exported in this shape.

For each writer the first lines supply up to ``max_marks`` marks (aligned
from the known transcription to the segmented character cells).  The next
``test_lines`` lines are held out and never marked.  A leave-one-writer-out model
is the general shape reader; the personal models are trained from the first
50, 200, and 500 marks.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.handwriting.personal import (  # noqa: E402
    predict_features,
    printed_control_examples,
    save_model,
    train_model_from_marks,
)
from organ.handwriting.read import read  # noqa: E402
from organ.handwriting.shapes import (  # noqa: E402
    align_text_to_shapes,
    segment_line,
)


def _normalise_prediction_model(model: dict[str, Any]) -> dict[str, Any]:
    # train_model_from_marks already carries the NumPy arrays; saved models
    # are normalised by predict_features itself.
    return model


def _predict(model: dict[str, Any], features: Sequence[float]) -> str:
    return predict_features(model, features)[0]


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def _normalise_line(text: str) -> str:
    return " ".join((text or "").split())


def _cer(predictions: Iterable[str], references: Iterable[str]) -> tuple[int, int, float]:
    errors = 0
    total = 0
    for prediction, reference in zip(predictions, references):
        errors += _levenshtein(prediction, reference)
        total += len(reference)
    return errors, total, (errors / total if total else 0.0)


def _load_manifest(eval_dir: Path) -> list[dict[str, Any]]:
    manifest = eval_dir / "lines.jsonl"
    if not manifest.is_file():
        raise SystemExit(f"missing manifest: {manifest}")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row.setdefault("index", 0)
        row["image_path"] = eval_dir / "images" / row["image"]
        if not row["image_path"].is_file():
            raise SystemExit(f"missing image: {row['image_path']}")
    return rows


def _aligned_pool(
    rows: Sequence[dict[str, Any]], max_marks: int
) -> tuple[list[dict[str, Any]], int]:
    pool: list[dict[str, Any]] = []
    used = 0
    for row in rows:
        if len(pool) >= max_marks:
            break
        line = segment_line(row["image_path"])
        aligned = align_text_to_shapes(line, row["text"], image=row["image_path"])
        for item in aligned:
            pool.append({"label": item.char, "features": list(item.features)})
        used += 1
    return pool, used


def _test_cells(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []
    for row in rows:
        line = segment_line(row["image_path"])
        aligned = align_text_to_shapes(line, row["text"], image=row["image_path"])
        tests.append(
            {
                "row": row,
                "reference": "".join(item.char for item in aligned),
                "features": [item.features for item in aligned],
            }
        )
    return tests


def _shape_cer(model: dict[str, Any], tests: Sequence[dict[str, Any]]) -> dict[str, Any]:
    predictions = []
    references = []
    per_line = []
    for test in tests:
        prediction = "".join(_predict(model, features) for features in test["features"])
        reference = test["reference"]
        predictions.append(prediction)
        references.append(reference)
        per_line.append(
            {
                "image": test["row"]["image"],
                "reference": reference,
                "prediction": prediction,
                "edit_distance": _levenshtein(prediction, reference),
                "reference_chars": len(reference),
            }
        )
    errors, total, rate = _cer(predictions, references)
    return {
        "errors": errors,
        "reference_chars": total,
        "cer": rate,
        "lines": per_line,
    }


def _printed_cer(model: dict[str, Any]) -> dict[str, Any]:
    examples = printed_control_examples()
    predictions = [_predict(model, features) for features, _label in examples]
    references = [label for _features, label in examples]
    errors, total, rate = _cer(predictions, references)
    return {"errors": errors, "reference_chars": total, "cer": rate}


def _htr_batch(
    rows: Sequence[dict[str, Any]],
    binary: Path,
    model_dir: Path,
) -> dict[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="handwriting_htr_") as tmp:
        manifest = Path(tmp) / "manifest.jsonl"
        output = Path(tmp) / "out.jsonl"
        with manifest.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"image": str(row["image_path"])}) + "\n")
        subprocess.run(
            [
                str(binary),
                "batch",
                "--manifest",
                str(manifest),
                "--out",
                str(output),
                "--model-dir",
                str(model_dir),
            ],
            check=True,
            timeout=600,
            capture_output=True,
            text=True,
        )
        results: dict[str, dict[str, Any]] = {}
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            results[Path(record["image"]).name] = record
        return results


def _full_pipeline(
    writer: str,
    rows: Sequence[dict[str, Any]],
    htr: dict[str, dict[str, Any]],
    model: dict[str, Any],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="handwriting_measure_") as tmp:
        os.environ["REBAR_DATA_ROOT"] = tmp
        save_model("measure", model, data_root=tmp)
        before_lines: list[str] = []
        after_lines: list[str] = []
        references: list[str] = []
        before_lines_raw: list[str] = []
        after_lines_raw: list[str] = []
        elapsed: list[float] = []
        htr_elapsed: list[float] = []
        for row in rows:
            htr_row = htr[row["image"]]
            htr_elapsed.append(float(htr_row.get("htr_ms") or 0.0))
            line = segment_line(row["image_path"])
            bbox = list(line.bbox)

            def general_reader(_page: Any, htr_row: dict[str, Any] = htr_row, bbox: list[int] = bbox) -> dict[str, Any]:
                return {
                    "lines": [
                        {
                            "line_index": 1,
                            "text": htr_row.get("htr_text") or "",
                            "confidence": float(htr_row.get("htr_confidence") or 0.0),
                            "bbox": bbox,
                        }
                    ]
                }

            started = time.perf_counter()
            result = read(
                row["image_path"],
                "measure",
                general_reader=general_reader,
                data_root=tmp,
            )[0]
            elapsed.append((time.perf_counter() - started) * 1000.0)
            reference = _normalise_line(row["text"])
            references.append(reference)
            before_lines_raw.append(_normalise_line(htr_row.get("htr_text") or ""))
            after_lines_raw.append(_normalise_line(result.text))
        errors_b, total_b, rate_b = _cer(before_lines_raw, references)
        errors_a, total_a, rate_a = _cer(after_lines_raw, references)
        _, _, _ = _cer([], [])
        return {
            "before_errors": errors_b,
            "after_errors": errors_a,
            "reference_chars": total_b,
            "before_cer": rate_b,
            "after_cer": rate_a,
            "mean_page_ms": sum(elapsed) / len(elapsed) if elapsed else 0.0,
            "mean_htr_ms": sum(htr_elapsed) / len(htr_elapsed) if htr_elapsed else 0.0,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--writers", default="", help="comma-separated writer ids (default: all with >= min-lines)")
    parser.add_argument("--min-lines", type=int, default=50)
    parser.add_argument("--test-lines", type=int, default=5)
    parser.add_argument("--mark-counts", default="50,200,500")
    parser.add_argument("--max-marks", type=int, default=500)
    parser.add_argument("--no-htr", action="store_true")
    parser.add_argument("--htr-bin", type=Path, default=ROOT / "models" / "htr" / "rebar-htr")
    parser.add_argument(
        "--htr-model-dir",
        type=Path,
        default=ROOT / "models" / "htr" / "trocr-small-handwritten",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    mark_counts = [int(x) for x in args.mark_counts.split(",") if x.strip()]
    if max(mark_counts) > args.max_marks:
        raise SystemExit("--mark-counts cannot exceed --max-marks")
    rows = _load_manifest(args.eval_dir)
    by_writer: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_writer[row["writer"]].append(row)
    for writer_rows in by_writer.values():
        writer_rows.sort(key=lambda row: row.get("index", 0))
    writers = [
        writer
        for writer, writer_rows in sorted(by_writer.items())
        if len(writer_rows) >= args.min_lines
    ]
    if args.writers:
        writers = [writer for writer in args.writers.split(",") if writer in by_writer]

    data: dict[str, dict[str, Any]] = {}
    for writer in writers:
        train_rows = by_writer[writer]
        pool, used = _aligned_pool(train_rows, args.max_marks)
        test_rows = train_rows[used:used + args.test_lines]
        if not test_rows:
            continue
        tests = _test_cells(test_rows)
        data[writer] = {
            "train_lines": used,
            "test_rows": test_rows,
            "pool": pool,
            "tests": tests,
        }

    general_pool: list[dict[str, Any]] = []
    for writer in writers:
        if writer not in data:
            continue
        general_pool.extend(data[writer]["pool"])
    general_model = train_model_from_marks(general_pool, user="general")
    started_all = time.perf_counter()

    htr_results: dict[str, dict[str, Any]] = {}
    all_test_rows: list[dict[str, Any]] = []
    for writer in writers:
        if writer in data:
            all_test_rows.extend(data[writer]["test_rows"])
    if not args.no_htr and args.htr_bin.is_file() and args.htr_model_dir.is_dir():
        try:
            htr_results = _htr_batch(all_test_rows, args.htr_bin, args.htr_model_dir)
        except (OSError, subprocess.SubprocessError, ValueError):
            htr_results = {}

    report: dict[str, Any] = {
        "eval_dir": str(args.eval_dir),
        "mark_counts": mark_counts,
        "writers": {},
        "peak_rss_mb": 0.0,
        "total_seconds": 0.0,
        "htr_available": bool(htr_results),
    }

    for writer in writers:
        if writer not in data:
            continue
        info = data[writer]
        general_metrics = _shape_cer(general_model, info["tests"])
        printed_general = _printed_cer(general_model)
        checkpoints: dict[str, Any] = {}
        for count in mark_counts:
            subset = info["pool"][:count]
            started = time.perf_counter()
            model = train_model_from_marks(subset, user=writer)
            train_seconds = time.perf_counter() - started
            metrics = _shape_cer(model, info["tests"])
            printed = _printed_cer(model)
            checkpoints[str(count)] = {
                "marks": len(subset),
                "shape_cer": metrics["cer"],
                "shape_errors": metrics["errors"],
                "reference_chars": metrics["reference_chars"],
                "improvement": general_metrics["cer"] - metrics["cer"],
                "printed_cer": printed["cer"],
                "printed_errors": printed["errors"],
                "printed_chars": printed["reference_chars"],
                "train_seconds": train_seconds,
                "model_id": model.get("model_id"),
            }
        entry: dict[str, Any] = {
            "train_lines": info["train_lines"],
            "test_lines": len(info["tests"]),
            "test_images": [test["row"]["image"] for test in info["tests"]],
            "reference_chars": general_metrics["reference_chars"],
            "general_shape_cer": general_metrics["cer"],
            "general_printed_cer": printed_general["cer"],
            "checkpoints": checkpoints,
        }
        if htr_results:
            entry["full_pipeline"] = {}
            for count in mark_counts:
                subset = info["pool"][:count]
                model = train_model_from_marks(subset, user=writer)
                entry["full_pipeline"][str(count)] = _full_pipeline(
                    writer, info["test_rows"], htr_results, model
                )
        report["writers"][writer] = entry
        print(
            "%-6s test_lines=%d general=%.4f %s"
            % (
                writer,
                len(info["tests"]),
                general_metrics["cer"],
                " ".join(
                    "%d=%.4f" % (
                        count,
                        checkpoints[str(count)]["shape_cer"],
                    )
                    for count in mark_counts
                ),
            ),
            flush=True,
        )

    report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    report["total_seconds"] = time.perf_counter() - started_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    if args.markdown:
        lines = [
            "# Personal handwriting measurement",
            "",
            "Shape-reader character error rate on lines never marked (whitespace ignored).",
            "The general baseline is a leave-one-writer-out model trained on the other",
            "selected writers; personal models use the first 50/200/500 marks of that writer.",
            "",
            "| Writer | Held-out lines | Ref chars | General CER | 50 marks | 200 marks | 500 marks |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for writer in writers:
            entry = report["writers"].get(writer)
            if not entry:
                continue
            cells = [
                "%.4f" % entry["checkpoints"][str(count)]["shape_cer"]
                for count in mark_counts
            ]
            lines.append(
                "| %s | %d | %d | %.4f | %s |"
                % (
                    writer,
                    entry["test_lines"],
                    entry["reference_chars"],
                    entry["general_shape_cer"],
                    " | ".join(cells),
                )
            )
        lines += [
            "",
            "Timing / memory:",
            "",
            "- Peak RSS: %.1f MB" % report["peak_rss_mb"],
            "- Total measurement time: %.2f s" % report["total_seconds"],
            "- Training per checkpoint: %.4f s max"
            % max(
                entry["checkpoints"][str(count)]["train_seconds"]
                for entry in report["writers"].values()
                for count in mark_counts
            ),
        ]
        if any("full_pipeline" in entry for entry in report["writers"].values()):
            lines += [
                "",
                "Full pipeline (general HTR is the `before` reader; personal override is",
                "the `after` reader).  The conservative reader leaves high-confidence",
                "general words unchanged, so `after` must not be worse:",
                "",
                "| Writer | HTR CER | 50 marks | 200 marks | 500 marks | mean HTR ms | mean read ms |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for writer in writers:
                entry = report["writers"].get(writer)
                if not entry or "full_pipeline" not in entry:
                    continue
                first = entry["full_pipeline"][str(mark_counts[0])]
                cells = [
                    "%.4f" % entry["full_pipeline"][str(count)]["after_cer"]
                    for count in mark_counts
                ]
                lines.append(
                    "| %s | %.4f | %s | %.1f | %.1f |"
                    % (
                        writer,
                        first["before_cer"],
                        " | ".join(cells),
                        first["mean_htr_ms"],
                        first["mean_page_ms"],
                    )
                )
        lines += [
            "",
            "Printed-control CER (shape labels on a rendered alphabet/digit control):",
            "",
            "| Writer | General | 50 marks | 200 marks | 500 marks |",
            "|---|---:|---:|---:|---:|",
        ]
        for writer in writers:
            entry = report["writers"].get(writer)
            if not entry:
                continue
            cells = [
                "%.4f" % entry["checkpoints"][str(count)]["printed_cer"]
                for count in mark_counts
            ]
            lines.append(
                "| %s | %.4f | %s |"
                % (writer, entry["general_printed_cer"], " | ".join(cells))
            )
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
