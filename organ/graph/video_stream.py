# Proven in proofs/RebarWriter.lean
"""CPU event-triggered keyframe + audio graph streaming into TurnGraph."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from typing import Any

from organ.graph.parallel_fanout import ReadOnlyOrganTask, run_parallel_readonly
from organ.graph.turn_graph import TurnGraph

_VIDEO_AUDIO_SUBTYPES = frozenset(
    {"video_keyframe", "audio_transcript", "audio_chunk", "video_audio"}
)


def _flatten_numeric(frame: Sequence[Any]) -> list[float]:
    """Flatten a 1D or 2D numeric sequence into a flat list of floats."""
    if not frame:
        return []
    first = frame[0]
    if isinstance(first, (bytes, bytearray, memoryview)):
        out: list[float] = []
        for row in frame:
            out.extend(float(v) for v in row)
        return out
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes, bytearray)):
        out = []
        for row in frame:
            out.extend(float(v) for v in row)
        return out
    return [float(v) for v in frame]


def scene_change_score(
    frame_a: Sequence[Any] | bytes | bytearray | memoryview,
    frame_b: Sequence[Any] | bytes | bytearray | memoryview,
) -> float:
    """Compute normalized mean absolute difference in [0.0, 1.0] between two frames.

    Works on raw ``bytes``/``bytearray``/``memoryview``, flat numeric sequences,
    or 2D numeric lists without requiring OpenCV.
    """
    if isinstance(frame_a, (bytes, bytearray, memoryview)) and isinstance(
        frame_b, (bytes, bytearray, memoryview)
    ):
        if frame_a == frame_b:
            return 0.0
        len_a = len(frame_a)
        len_b = len(frame_b)
        max_len = max(len_a, len_b)
        if max_len == 0:
            return 0.0
        common = min(len_a, len_b)
        diff_sum = sum(abs(a - b) for a, b in zip(frame_a, frame_b))
        diff_sum += (max_len - common) * 255
        score = diff_sum / (max_len * 255.0)
        return 0.0 if score < 0.0 else (1.0 if score > 1.0 else score)

    if isinstance(frame_a, (bytes, bytearray, memoryview)):
        vals_a = [float(v) for v in frame_a]
        is_byte_scale = True
    else:
        vals_a = _flatten_numeric(frame_a)
        is_byte_scale = False

    if isinstance(frame_b, (bytes, bytearray, memoryview)):
        vals_b = [float(v) for v in frame_b]
        is_byte_scale = True
    else:
        vals_b = _flatten_numeric(frame_b)

    len_a = len(vals_a)
    len_b = len(vals_b)
    max_len = max(len_a, len_b)
    if max_len == 0:
        return 0.0
    if len_a == len_b and vals_a == vals_b:
        return 0.0

    max_val = max(
        max((abs(v) for v in vals_a), default=0.0),
        max((abs(v) for v in vals_b), default=0.0),
    )
    if is_byte_scale or (1.0 < max_val <= 255.0):
        scale = 255.0
    elif max_val > 255.0:
        scale = max_val
    else:
        scale = 1.0

    common = min(len_a, len_b)
    diff_sum = sum(abs(a - b) for a, b in zip(vals_a, vals_b))
    diff_sum += (max_len - common) * scale
    score = diff_sum / (max_len * scale)
    return 0.0 if score < 0.0 else (1.0 if score > 1.0 else score)


def _wrap_sensory_task(
    organ_name: str,
    field_name: str,
    fn: Callable[[Any], Any],
    arg: Any,
    ts_sec: float,
    delta: float,
) -> ReadOnlyOrganTask:
    def _run() -> tuple[str, dict[str, Any]]:
        result = fn(arg)
        base: dict[str, Any] = {
            "subtype": "video_keyframe",
            "organ": organ_name,
            "ts_sec": ts_sec,
            "delta": delta,
        }
        if isinstance(result, dict):
            base.update(result)
            if field_name not in base:
                base[field_name] = result
        else:
            base[field_name] = result
        return ("ok", base)

    return ReadOnlyOrganTask(name=organ_name, fn=_run)


class VideoStreamOrgan:
    """Event-triggered keyframe + audio streaming organ backed by TurnGraph."""

    def __init__(self) -> None:
        self.last_keyframe: Sequence[Any] | bytes | bytearray | memoryview | None = None
        self.frames_seen: int = 0
        self.keyframes_processed: int = 0
        self.frames_skipped: int = 0

    def process_frame(
        self,
        frame: Sequence[Any] | bytes | bytearray | memoryview,
        ts_sec: float,
        graph: TurnGraph,
        *,
        detect_fn: Callable[[Any], Any] | None = None,
        ocr_fn: Callable[[Any], Any] | None = None,
        audio_chunk: Any = None,
        audio_fn: Callable[[Any], Any] | None = None,
        threshold: float = 0.05,
        for_: str = "",
        move: str = "video_stream",
    ) -> dict[str, Any]:
        """Process a video frame (and optional audio chunk) into ``graph``.

        Static frames below ``threshold`` with no ``audio_chunk`` are skipped
        without invoking any sensory callable. Otherwise, provided sensory
        callables execute concurrently via ``run_parallel_readonly``.
        """
        ts_val = float(ts_sec)
        self.frames_seen += 1

        if self.last_keyframe is None:
            delta = 1.0
        else:
            delta = scene_change_score(self.last_keyframe, frame)

        if delta < threshold and audio_chunk is None:
            self.frames_skipped += 1
            return {
                "skipped": True,
                "ts_sec": ts_val,
                "delta": delta,
                "node_ids": [],
            }

        if self.last_keyframe is None or delta >= threshold:
            self.last_keyframe = frame
        self.keyframes_processed += 1

        tasks: list[ReadOnlyOrganTask] = []
        if detect_fn is not None:
            tasks.append(
                _wrap_sensory_task(
                    "video_detect", "objects", detect_fn, frame, ts_val, delta
                )
            )
        if ocr_fn is not None:
            tasks.append(
                _wrap_sensory_task("video_ocr", "ocr_text", ocr_fn, frame, ts_val, delta)
            )
        if audio_fn is not None and audio_chunk is not None:
            tasks.append(
                _wrap_sensory_task(
                    "video_audio", "transcript", audio_fn, audio_chunk, ts_val, delta
                )
            )

        if tasks:
            node_ids = run_parallel_readonly(
                tasks,
                graph,
                max_workers=len(tasks),
                for_=for_,
                move=move,
            )
        else:
            node_id = graph.add(
                "evidence",
                {
                    "subtype": "video_keyframe",
                    "organ": "video_stream",
                    "status": "done",
                    "ts_sec": ts_val,
                    "delta": delta,
                },
                move,
                for_=for_,
            )
            node_ids = [node_id]

        return {
            "skipped": False,
            "ts_sec": ts_val,
            "delta": delta,
            "node_ids": node_ids,
        }

    def query_window(
        self,
        graph: TurnGraph,
        start_sec: float,
        end_sec: float,
        query_text: str = "",
    ) -> list[dict[str, Any]]:
        """Return live TurnGraph video/audio nodes within ``[start_sec, end_sec]``."""
        start_val = float(start_sec)
        end_val = float(end_sec)
        needle = query_text.strip().lower()

        matches: list[dict[str, Any]] = []
        for node_id, node in graph.nodes(live_only=True).items():
            data = node.get("data")
            if not isinstance(data, dict):
                continue
            subtype = str(data.get("subtype", ""))
            if subtype not in _VIDEO_AUDIO_SUBTYPES:
                continue
            raw_ts = data.get("ts_sec")
            if not isinstance(raw_ts, (int, float)):
                continue
            ts_val = float(raw_ts)
            if ts_val < start_val or ts_val > end_val:
                continue
            if needle:
                haystack = json.dumps(data, default=str).lower()
                if needle not in haystack:
                    continue
            matches.append(
                {
                    "id": node_id,
                    "kind": node["kind"],
                    "ts_sec": ts_val,
                    "data": data,
                }
            )

        matches.sort(key=lambda item: (item["ts_sec"], item["id"]))
        return matches
