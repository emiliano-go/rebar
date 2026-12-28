"""Export the object detectors (model/detect.py) to ONNX fp32.

Export only: needs torch and transformers, which the serving path never imports. Writes
  OUT/dfine/model.onnx
  OUT/owlv2/model.onnx and OUT/owlv2/tokenizer.json
usage: export_detectors.py WEIGHTS_DIR OUT
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OPSET = 17


class DFine(torch.nn.Module):
    def __init__(self, folder: Path) -> None:
        super().__init__()
        from transformers import DFineForObjectDetection

        self.model = DFineForObjectDetection.from_pretrained(folder, local_files_only=True).eval()
        from model.detect import COCO

        labels = self.model.config.id2label
        if tuple(labels[i] for i in range(len(labels))) != COCO:
            raise SystemExit(f"{folder} does not have the expected 80 classes")

    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values)
        return out.logits, out.pred_boxes


class Owl(torch.nn.Module):
    def __init__(self, folder: Path) -> None:
        super().__init__()
        from transformers import Owlv2ForObjectDetection

        self.model = Owlv2ForObjectDetection.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager").eval()

    def forward(self, pixel_values, input_ids, attention_mask):
        out = self.model(pixel_values=pixel_values, input_ids=input_ids,
                         attention_mask=attention_mask)
        return out.logits, out.pred_boxes


def save(module, args, names, dynamic, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=names,
                          output_names=["logits", "pred_boxes"], dynamic_axes=dynamic,
                          opset_version=OPSET, dynamo=False)
    print(f"exported {path}", flush=True)


def main() -> None:
    from transformers import AutoTokenizer

    weights, out = Path(sys.argv[1]), Path(sys.argv[2])
    save(DFine(weights / "dfine-small-obj2coco").eval(), (torch.rand(1, 3, 640, 640),),
         ["pixel_values"], {}, out / "dfine" / "model.onnx")
    owl = weights / "owlv2-base-patch16-ensemble"
    ids = torch.ones(2, 16, dtype=torch.long)
    save(Owl(owl).eval(), (torch.rand(1, 3, 960, 960), ids, torch.ones_like(ids)),
         ["pixel_values", "input_ids", "attention_mask"],
         {"input_ids": {0: "queries"}, "attention_mask": {0: "queries"},
          "logits": {2: "queries"}}, out / "owlv2" / "model.onnx")
    AutoTokenizer.from_pretrained(owl, local_files_only=True).backend_tokenizer.save(
        str(out / "owlv2" / "tokenizer.json"))


if __name__ == "__main__":
    main()
