"""Object boxes from a frozen SigLIP image tower, scored against text labels. No trained weights.

Each of the 14x14 patch tokens is pooled on its own through the tower's attention-pooling
head (a single key, so attention weight 1), projected into the joint image-text space, and
compared with the label's text embedding. Per label, the similarity grid is upsampled, the
region around each peak is cut at a fixed fraction of that peak, and the bounding box of
that region is returned with the peak's calibrated score (SigLIP logit scale and bias).

Boxes come from a coarse grid, so they are approximate. The locator returns up to
`max_per_label` peaks per label, each with its own score, and returns low scores too; the
caller (organ/internal/scene.py) decides what is low enough to call missing.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

from organ.internal.scene import Detection

#: Side of the square input the processor resizes to (SigLIP 224 checkpoints).
INPUT_SIDE = 224
#: Resolution the patch-similarity grid is upsampled to before cutting regions.
UPSAMPLE = 112
#: A region is the connected cells at or above this fraction of its own peak (tuned on
#: synthetic seeds 1000-1029, not on the held-out seeds).
REGION_FRACTION = 0.9


class LocateError(ValueError):
    """Image or label input could not be used. `reason` is a snake_case code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _flood(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """4-connected cells of `mask` reachable from `seed`."""
    region = np.zeros_like(mask)
    stack = [seed]
    region[seed] = True
    h, w = mask.shape
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not region[nr, nc]:
                region[nr, nc] = True
                stack.append((nr, nc))
    return region


class SigLIPLocator:
    """Callable locator: (image bytes, labels) -> detections. Loads the model once, on CPU."""

    def __init__(self, model_dir: str, max_per_label: int = 3,
                 region_fraction: float = REGION_FRACTION) -> None:
        if max_per_label < 1:
            raise LocateError("bad_count", "max_per_label must be at least 1")
        if not 0.0 < region_fraction < 1.0:
            raise LocateError("bad_fraction", "region_fraction must be in (0, 1)")
        self._max = max_per_label
        self._fraction = region_fraction
        self._proc = SiglipProcessor.from_pretrained(model_dir, local_files_only=True)
        self._model = SiglipModel.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32).eval()
        self._scale = float(self._model.logit_scale.detach().exp())
        self._bias = float(self._model.logit_bias.detach())
        self._text: dict[str, torch.Tensor] = {}

    def _text_embeddings(self, labels: Sequence[str]) -> torch.Tensor:
        missing = [x for x in labels if x not in self._text]
        if missing:
            tok = self._proc(text=list(missing), padding="max_length", return_tensors="pt")
            with torch.inference_mode():
                emb = F.normalize(self._model.get_text_features(**tok).pooler_output, dim=-1)
            for label, vec in zip(missing, emb):
                self._text[label] = vec
        return torch.stack([self._text[x] for x in labels])

    def _patch_embeddings(self, image: bytes) -> tuple[torch.Tensor, tuple[int, int]]:
        try:
            pil = Image.open(io.BytesIO(image)).convert("RGB")
        except (OSError, ValueError) as exc:
            raise LocateError("bad_image", "image bytes could not be decoded") from exc
        pixels = self._proc(images=pil, return_tensors="pt")["pixel_values"]
        vision = self._model.vision_model
        with torch.inference_mode():
            patches = vision(pixel_values=pixels).last_hidden_state[0]  # (N, D), post-LN
            head = vision.head
            attn = head.attention
            dim = patches.shape[-1]
            v = F.linear(patches, attn.in_proj_weight[2 * dim:], attn.in_proj_bias[2 * dim:])
            v = F.linear(v, attn.out_proj.weight, attn.out_proj.bias)
            pooled = v + head.mlp(head.layernorm(v))
            pooled = F.normalize(pooled, dim=-1)
        return pooled, pil.size

    def __call__(self, image: bytes, labels: Sequence[str]) -> list[Detection]:
        if not labels:
            raise LocateError("bad_labels", "at least one label is required")
        text = self._text_embeddings(labels)
        patches, (width, height) = self._patch_embeddings(image)
        side = int(round(patches.shape[0] ** 0.5))
        cos = (patches @ text.T).T.reshape(len(labels), 1, side, side)
        out: list[Detection] = []
        for i, label in enumerate(labels):
            out.extend(self._label_boxes(label, cos[i, 0], width, height))
        return out

    def _label_boxes(self, label: str, grid: torch.Tensor, width: int,
                     height: int) -> list[Detection]:
        up = F.interpolate(grid[None, None], size=(UPSAMPLE, UPSAMPLE), mode="bilinear",
                           align_corners=False)[0, 0].numpy()
        span = up.max() - up.min()
        norm = (up - up.min()) / span if span > 0 else np.zeros_like(up)
        used = np.zeros(up.shape, dtype=bool)
        cell = INPUT_SIDE / UPSAMPLE
        found: list[Detection] = []
        for _ in range(self._max):
            if used.all():
                break
            masked = np.where(used, -1.0, norm)
            peak = np.unravel_index(int(np.argmax(masked)), masked.shape)
            region = _flood(~used & (norm >= self._fraction * norm[peak]), peak)
            rows, cols = np.nonzero(region)
            r0, r1 = rows.min(), rows.max() + 1
            c0, c1 = cols.min(), cols.max() + 1
            used[r0:r1, c0:c1] = True  # suppress the whole box, not just the region
            x0 = c0 * cell * width / INPUT_SIDE
            x1 = c1 * cell * width / INPUT_SIDE
            y0 = r0 * cell * height / INPUT_SIDE
            y1 = r1 * cell * height / INPUT_SIDE
            box = (
                int(np.floor(x0)), int(np.floor(y0)),
                max(int(np.ceil(x1)), int(np.floor(x0)) + 1),
                max(int(np.ceil(y1)), int(np.floor(y0)) + 1),
            )
            score = _sigmoid(float(up[peak]) * self._scale + self._bias)
            found.append(Detection(label, box, score))
        return found
