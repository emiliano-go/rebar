"""Export a local SigLIP or CLIP checkpoint to the tower folder model/vision_tower.py loads.

Export only: needs torch and transformers, which the serving path never imports.
usage: export_vision_tower.py HF_FOLDER OUT_FOLDER   (OUT: <REBAR_ONNX_MODELS>/vision_tower)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

OPSET = 17


def _pooled(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


class Image(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return _pooled(self.model.get_image_features(pixel_values=pixel_values))


class Text(torch.nn.Module):
    def __init__(self, model, masked: bool) -> None:
        super().__init__()
        self.model = model
        self.masked = masked

    def forward(self, input_ids, attention_mask):
        if self.masked:
            return _pooled(self.model.get_text_features(input_ids=input_ids,
                                                        attention_mask=attention_mask))
        # SigLIP reads every position; the zero term keeps the input in the graph
        features = _pooled(self.model.get_text_features(input_ids=input_ids))
        return features + 0.0 * attention_mask.sum()


def export(folder: Path, out: Path) -> None:
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((folder / "config.json").read_text())
    pre = json.loads((folder / "preprocessor_config.json").read_text())
    kind = str(config["model_type"]).lower()
    if kind == "siglip" and ("siglip2" in str(folder).lower()
                             or int(config.get("text_config", {}).get("vocab_size", 0)) >= 200000):
        kind = "siglip2"
    siglip = kind.startswith("siglip")
    model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float32,
                                      attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(out / "tokenizer.json"))

    size = pre.get("size") or {}
    if isinstance(size, int):
        size = {"height": size, "width": size}
    height = int(size.get("height") or size.get("shortest_edge") or 224)
    width = int(size.get("width") or size.get("shortest_edge") or 224)
    limit = int(tokenizer.model_max_length)
    max_length = limit if 16 <= limit <= 256 else (64 if siglip else 77)

    ids = torch.ones(2, max_length, dtype=torch.long)
    pixels = torch.rand(2, 3, height, width)
    with torch.no_grad():
        dim = int(Image(model).eval()(pixels[:1]).shape[-1])
        torch.onnx.export(Image(model).eval(), (pixels,), str(out / "image.onnx"),
                          input_names=["pixel_values"], output_names=["features"],
                          dynamic_axes={"pixel_values": {0: "batch"}, "features": {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
        torch.onnx.export(Text(model, not siglip).eval(), (ids, torch.ones_like(ids)),
                          str(out / "text.onnx"), input_names=["input_ids", "attention_mask"],
                          output_names=["features"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                        "attention_mask": {0: "batch", 1: "seq"},
                                        "features": {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    scale = getattr(model, "logit_scale", None)
    bias = getattr(model, "logit_bias", None)
    mean = (0.5, 0.5, 0.5) if siglip else (0.48145466, 0.4578275, 0.40821073)
    std = (0.5, 0.5, 0.5) if siglip else (0.26862954, 0.26130258, 0.27577711)
    (out / "meta.json").write_text(json.dumps({
        "backend": kind, "dim": dim, "width": width, "height": height,
        "mean": pre.get("image_mean") or mean, "std": pre.get("image_std") or std,
        "rescale": pre.get("rescale_factor") or 1.0 / 255.0,
        "max_length": max_length, "padding": "max_length" if siglip else "longest",
        "pad_id": int(tokenizer.pad_token_id), "pad_token": tokenizer.pad_token,
        "logit_scale": float(scale.exp()) if scale is not None else 1.0,
        "logit_bias": float(bias) if bias is not None else 0.0,
    }, indent=1))
    print(f"exported {folder.name}: {kind} dim {dim}", flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
