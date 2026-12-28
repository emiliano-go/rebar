"""The torch SigLIP / CLIP loader, for training and measurement scripts only.

The served path runs model/vision_tower.py and never imports this module.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from organ.visual_core import _CLIP_LOCK, ImagePayload, _detect_vision_backend
from organ.visual_encoding import _read_preproc_config, pixel_array

_LOADED: list = []


def _model_folder() -> str:
    """REBAR_VISION_MODEL, else the repository's .cache/vision-encoder."""
    import os

    folder = os.environ.get("REBAR_VISION_MODEL") or str(
        Path(__file__).resolve().parents[1] / ".cache" / "vision-encoder")
    if not (Path(folder) / "config.json").is_file():
        raise FileNotFoundError(f"no vision checkpoint in {folder}; set REBAR_VISION_MODEL")
    return folder


def _load_local_clip() -> Tuple[str, Any, Any, str, Dict[str, Any]]:
    with _CLIP_LOCK:
        if not _LOADED:
            import torch
            from transformers import AutoModel, AutoTokenizer

            folder = _model_folder()
            backend = _detect_vision_backend(folder)
            preproc = _read_preproc_config(folder, backend)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            model = AutoModel.from_pretrained(folder, local_files_only=True).to(device).eval()
            _LOADED.extend([backend, model, tokenizer, device, preproc])
        return tuple(_LOADED)


def _image_to_pixel_values(image: ImagePayload, preproc: Dict[str, Any], device: str) -> Any:
    """`[1, 3, H, W]` float32 tensor."""
    import torch

    return torch.from_numpy(pixel_array(image, preproc)).to(device)


def _extract_pooler(out: Any) -> Any:
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out
