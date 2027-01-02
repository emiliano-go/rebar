# Web Research & Multimodal Organs

## 1. Multi-Hop Web Research (`web_multihop.py`, `web_passage_reranker.py`)
- **IRCoT Multi-Hop Loop:** decomposes complex factual queries, runs parallel search fanout (`parallel_fanout.py`), and uses `SharedJEPAOrgans` to decide when to stop hopping.
- **Cross-Encoder Reranker:** `organ/web_passage_reranker.py` scores `(query, passage)` pairs with `longest_first` truncation in `model/rust_encoder.py`.
- **Hygiene & Grounding:** `organ/web_hop_hygiene.py` rejects mid-word truncations and ungrounded snippets before they enter `TurnGraph`.

## 2. Vision, Handwriting, Audio, Video & 3D Physics
- **Vision (`model/vision_tower.py`, `organ-rs/`):** native Rust ONNX vision classifier + object detection (`dfine`, `owlv2`) + chart geometry (`visual_chart_geom.py`).
- **Handwriting Recognition (`htr-rs/`, `organ/graph/handwriting_loop.py`):** pure-Rust TrOCR handwriting pipeline.
- **Audio & Video (`organ/graph/audio_organ.py`, `organ/graph/video_stream.py`):** local speech/audio and streaming video frame ingestion into `TurnGraph`.
- **3D Mesh & Physics (`organ/graph/mesh_physics.py`):** topology and physics validation for 3D modeling workflows (e.g. Sculta MCP).
- **Cross-Modal Verification (`organ/graph/perception_crosscheck.py`):** cross-checks visual, audio, and text evidence before committing.
