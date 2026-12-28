"""Write a trained web passage reranker (reranker.pt) as a model folder the Rust encoder loads.

Export only: needs torch and transformers, which the serving path never imports.
usage: export_web_passage_reranker.py reranker.pt OUT_FOLDER
then:  export_onnx_encoders.py ONNX_ROOT OUT_FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path


def write(state: dict, base: str, out: Path) -> None:
    """The folder layout of model.rust_encoder.Ranker: encoder, head and tokenizer."""
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    encoder = {k: v.contiguous() for k, v in state.items()
               if not k.startswith(("classifier.", "bert.pooler."))}
    head = {k.replace("bert.pooler.dense", "pooler"): v.contiguous() for k, v in state.items()
            if k.startswith(("classifier.", "bert.pooler."))}
    save_file(encoder, str(out / "model.safetensors"), metadata={"format": "pt"})
    save_file(head, str(out / "head.safetensors"))
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    config.architectures = ["BertModel"]
    config.save_pretrained(out)
    AutoTokenizer.from_pretrained(base, local_files_only=True).backend_tokenizer.save(
        str(out / "tokenizer.json"))


def main() -> None:
    import torch

    checkpoint = torch.load(sys.argv[1], map_location="cpu")
    write(checkpoint["state_dict"], checkpoint["base_model"], Path(sys.argv[2]))


if __name__ == "__main__":
    main()
