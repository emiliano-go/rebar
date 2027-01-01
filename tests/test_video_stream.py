"""Tests for organ.graph.video_stream."""
from __future__ import annotations

import threading
import time

from organ.graph.turn_graph import TurnGraph
from organ.graph.video_stream import VideoStreamOrgan, scene_change_score


def test_scene_change_score_formats_and_speed() -> None:
    # Flat floats in [0, 1]
    assert scene_change_score([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]) == 0.0
    assert scene_change_score([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]) == 1.0

    # 2D numeric lists
    grid_a = [[0, 0], [0, 0]]
    grid_b = [[255, 255], [0, 0]]
    assert abs(scene_change_score(grid_a, grid_b) - 0.5) < 1e-6

    # Raw bytes + <1ms latency check on 64x64 frame
    buf_a = bytes([10] * 4096)
    buf_b = bytes([10] * 4096)
    t0 = time.perf_counter()
    score_same = scene_change_score(buf_a, buf_b)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert score_same == 0.0
    assert elapsed_ms < 5.0  # fast path is sub-millisecond

    buf_c = bytes([255] * 256)
    buf_d = bytes([0] * 256)
    assert scene_change_score(buf_c, buf_d) == 1.0


def test_static_frames_skipped_with_zero_sensory_calls() -> None:
    graph = TurnGraph()
    organ = VideoStreamOrgan()

    calls = {"detect": 0, "ocr": 0, "audio": 0}

    def detect_fn(frame):
        calls["detect"] += 1
        return ["desk"]

    def ocr_fn(frame):
        calls["ocr"] += 1
        return "IDLE"

    def audio_fn(chunk):
        calls["audio"] += 1
        return "silence"

    base_frame = bytes([40] * 64)

    # First frame always triggers (delta == 1.0)
    res1 = organ.process_frame(
        base_frame, 1.0, graph, detect_fn=detect_fn, ocr_fn=ocr_fn
    )
    assert res1["skipped"] is False
    assert res1["delta"] == 1.0
    assert len(res1["node_ids"]) == 2
    assert calls == {"detect": 1, "ocr": 1, "audio": 0}

    # Static frames below threshold must skip without waking any sensory organ
    slightly_noisy = bytes([41] * 64)  # delta = 1/255 ~= 0.0039 < 0.05
    for idx in range(5):
        res = organ.process_frame(
            slightly_noisy,
            2.0 + idx,
            graph,
            detect_fn=detect_fn,
            ocr_fn=ocr_fn,
            audio_fn=audio_fn,
            threshold=0.05,
        )
        assert res["skipped"] is True
        assert res["node_ids"] == []
        assert res["delta"] < 0.05

    assert calls == {"detect": 1, "ocr": 1, "audio": 0}
    assert organ.frames_seen == 6
    assert organ.keyframes_processed == 1
    assert organ.frames_skipped == 5


def test_scene_change_wakes_sensory_organs_in_parallel() -> None:
    graph = TurnGraph()
    organ = VideoStreamOrgan()

    # Initial frame
    frame0 = bytes([0] * 64)
    organ.process_frame(frame0, 0.0, graph)

    # Barrier(3) proves all three sensory callables execute concurrently.
    barrier = threading.Barrier(3, timeout=2.0)

    def detect_fn(frame):
        barrier.wait()
        return ["person", "red_mug"]

    def ocr_fn(frame):
        barrier.wait()
        return "EXIT DOOR 4"

    def audio_fn(chunk):
        barrier.wait()
        return f"heard:{chunk.decode('utf-8')}"

    frame1 = bytes([200] * 64)
    res = organ.process_frame(
        frame1,
        12.5,
        graph,
        detect_fn=detect_fn,
        ocr_fn=ocr_fn,
        audio_chunk=b"alarm",
        audio_fn=audio_fn,
    )

    assert res["skipped"] is False
    assert res["ts_sec"] == 12.5
    assert res["delta"] > 0.5
    assert len(res["node_ids"]) == 3

    nodes = graph.nodes()
    detect_node = nodes[res["node_ids"][0]]["data"]
    ocr_node = nodes[res["node_ids"][1]]["data"]
    audio_node = nodes[res["node_ids"][2]]["data"]

    assert detect_node["subtype"] == "video_keyframe"
    assert detect_node["ts_sec"] == 12.5
    assert detect_node["objects"] == ["person", "red_mug"]

    assert ocr_node["subtype"] == "video_keyframe"
    assert ocr_node["ocr_text"] == "EXIT DOOR 4"

    assert audio_node["subtype"] == "video_keyframe"
    assert audio_node["transcript"] == "heard:alarm"


def test_query_window_retrieves_event_from_ten_seconds_ago() -> None:
    graph = TurnGraph()
    organ = VideoStreamOrgan()

    # t = 5.0s: early event
    organ.process_frame(
        bytes([10] * 32),
        5.0,
        graph,
        detect_fn=lambda _: ["chair"],
        ocr_fn=lambda _: "LOBBY",
    )

    # t = 20.0s: target event (10 seconds before t = 30.0s)
    organ.process_frame(
        bytes([220] * 32),
        20.0,
        graph,
        detect_fn=lambda _: ["delivery_courier", "package"],
        ocr_fn=lambda _: "PARCEL #42",
        audio_chunk=b"bell",
        audio_fn=lambda _: "Doorbell rang at front entrance",
    )

    # t = 30.0s: current event
    organ.process_frame(
        bytes([30] * 32),
        30.0,
        graph,
        detect_fn=lambda _: ["empty_hall"],
    )

    # Retrospective query for 10 seconds ago ([19.0, 21.0])
    window_all = organ.query_window(graph, 19.0, 21.0)
    assert len(window_all) == 3
    assert all(item["ts_sec"] == 20.0 for item in window_all)

    # Case-insensitive text filter
    parcel_hits = organ.query_window(graph, 15.0, 25.0, query_text="parcel #42")
    assert len(parcel_hits) == 1
    assert parcel_hits[0]["data"]["ocr_text"] == "PARCEL #42"

    doorbell_hits = organ.query_window(graph, 15.0, 25.0, query_text="DOORBELL")
    assert len(doorbell_hits) == 1
    assert doorbell_hits[0]["data"]["transcript"] == "Doorbell rang at front entrance"
