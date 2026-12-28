"""Export the BERT / RoBERTa encoders of a model folder to ONNX fp32 for the ONNX Runtime encoder.

The graph runs the folder's own weights with the same arithmetic as encoder-rs: the HF layers
(post-norm blocks, exact GELU), the relaxed loop of the last two layers when the model has one,
and the requested layer outputs joined along the features. Attention takes a padding mask, so
padded batches give the same token states as one unpadded sequence. The HF-pattern graph is
then fused by onnxruntime's BERT optimizer (Attention, SkipLayerNormalization, BiasGelu).
The standalone torch module `Encoder` is the reference the parity check compares against.

Export only. Needs torch, which the serving path never imports. Writes
  OUT/<folder name>/model.onnx and OUT/<folder name>/meta.json
usage: export_onnx_encoders.py OUT_ROOT FOLDER [FOLDER ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

OPSET = 17


def _prefix(state: dict) -> str:
    for p in ["", "bert.", "roberta.", "encoder."]:
        if f"{p}embeddings.word_embeddings.weight" in state:
            return p
    raise SystemExit("no word embeddings in the file")


class Encoder(torch.nn.Module):
    def __init__(self, state: dict, config: dict, layers_out: list[int]) -> None:
        super().__init__()
        p = _prefix(state)
        self.heads = int(config["num_attention_heads"])
        self.hidden = int(config["hidden_size"])
        self.eps = float(config.get("layer_norm_eps", 1e-12))
        self.first_position = int(config["pad_token_id"]) + 1 if config.get(
            "model_type") == "roberta" else 0
        self.layers_out = layers_out
        n_layers = int(config["num_hidden_layers"])
        self.p = {k: torch.nn.Parameter(v.float(), requires_grad=False) for k, v in state.items()}
        self.prefix = p
        self.n_layers = n_layers
        self.loop = "loop.step" in state
        if self.loop:
            self.passes = state["loop.step"].shape[0]
            self.has_adapter = "loop.down" in state
        for name in self.p:
            pass
        # register under a safe name
        self.names = {k: k.replace(".", "_") for k in self.p}
        for k, v in self.p.items():
            self.register_parameter(self.names[k], v)

    def w(self, key: str) -> torch.Tensor:
        return self._parameters[self.names[key]]

    def linear(self, x, name):
        return F.linear(x, self.w(name + ".weight"), self.w(name + ".bias"))

    def norm(self, x, name):
        return F.layer_norm(x, (self.hidden,), self.w(name + ".weight"), self.w(name + ".bias"),
                            self.eps)

    def block(self, x, i: int, mask_add):
        at = f"{self.prefix}encoder.layer.{i}"
        b, length, _ = x.shape
        width = self.hidden // self.heads

        def split(t):
            return t.reshape(b, length, self.heads, width).permute(0, 2, 1, 3)

        q = split(self.linear(x, f"{at}.attention.self.query"))
        k = split(self.linear(x, f"{at}.attention.self.key"))
        v = split(self.linear(x, f"{at}.attention.self.value"))
        scores = torch.matmul(q, k.transpose(2, 3)) * (1.0 / float(width) ** 0.5) + mask_add
        chances = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(chances, v).permute(0, 2, 1, 3).reshape(b, length, self.hidden)
        x1 = self.norm(x + self.linear(mixed, f"{at}.attention.output.dense"),
                       f"{at}.attention.output.LayerNorm")
        fed = self.linear(F.gelu(self.linear(x1, f"{at}.intermediate.dense")),
                          f"{at}.output.dense")
        return self.norm(x1 + fed, f"{at}.output.LayerNorm")

    def forward(self, input_ids, attention_mask, token_type_ids):
        b, length = input_ids.shape
        positions = torch.arange(length, dtype=torch.long) + self.first_position
        p = self.prefix
        x = (self.w(f"{p}embeddings.word_embeddings.weight")[input_ids]
             + self.w(f"{p}embeddings.position_embeddings.weight")[positions][None]
             + self.w(f"{p}embeddings.token_type_embeddings.weight")[token_type_ids])
        x = self.norm(x, f"{p}embeddings.LayerNorm")
        mask_add = (1.0 - attention_mask[:, None, None, :].float()) * -1e9
        kept = {}
        for i in range(self.n_layers):
            x = self.block(x, i, mask_add)
            if i + 1 in self.layers_out:
                kept[i + 1] = x
        if self.layers_out:
            return torch.cat([kept[n] for n in self.layers_out], dim=-1)
        if self.loop:
            x = self.repeat(x, mask_add)
        return x

    def repeat(self, hidden, mask_add):
        last = list(range(max(self.n_layers - 2, 0), self.n_layers))
        step = self.w("loop.step")
        gate_w, gate_b = self.w("loop.gate.weight"), self.w("loop.gate.bias")
        for k in range(self.passes):
            state = hidden
            for i in last:
                state = self.block(state, i, mask_add)
            delta = state - hidden
            if self.has_adapter:
                delta = delta + torch.matmul(torch.matmul(state, self.w("loop.down")[k]),
                                             self.w("loop.up")[k])
            gate = torch.sigmoid(F.linear(hidden, gate_w, gate_b))
            hidden = hidden + gate * step[k] * delta
        return hidden


class HFEncoder(torch.nn.Module):
    """The export graph: HF layers from the folder's own weights, plus the loop and outputs."""

    def __init__(self, folder: Path, config: dict, layers_out: list[int]) -> None:
        super().__init__()
        from transformers import AutoModel

        self.base = AutoModel.from_pretrained(folder, attn_implementation="eager",
                                              dtype=torch.float32).eval()
        self.first_position = int(config["pad_token_id"]) + 1 if config.get(
            "model_type") == "roberta" else 0
        self.layers_out = layers_out
        state = load_file(str(folder / "model.safetensors"))
        self.loop = "loop.step" in state
        if self.loop:
            self.register_buffer("step", state["loop.step"].float())
            self.register_buffer("gate_w", state["loop.gate.weight"].float())
            self.register_buffer("gate_b", state["loop.gate.bias"].float())
            self.has_adapter = "loop.down" in state
            if self.has_adapter:
                self.register_buffer("down", state["loop.down"].float())
                self.register_buffer("up", state["loop.up"].float())

    def forward(self, input_ids, attention_mask, token_type_ids):
        length = input_ids.shape[1]
        positions = (torch.arange(length, dtype=torch.long) + self.first_position)[None].expand_as(
            input_ids)
        h = self.base.embeddings(input_ids=input_ids, token_type_ids=token_type_ids,
                                 position_ids=positions)
        from transformers.masking_utils import create_bidirectional_mask

        add = create_bidirectional_mask(config=self.base.config, inputs_embeds=h,
                                        attention_mask=attention_mask)
        layers = list(self.base.encoder.layer)
        kept = {}
        for i, layer in enumerate(layers):
            h = layer(h, attention_mask=add)
            if i + 1 in self.layers_out:
                kept[i + 1] = h
        if self.layers_out:
            return torch.cat([kept[n] for n in self.layers_out], dim=-1)
        if self.loop:
            last = layers[max(len(layers) - 2, 0):]
            for k in range(self.step.shape[0]):
                state = h
                for layer in last:
                    state = layer(state, attention_mask=add)
                delta = state - h
                if self.has_adapter:
                    delta = delta + torch.matmul(torch.matmul(state, self.down[k]), self.up[k])
                gate = torch.sigmoid(F.linear(h, self.gate_w, self.gate_b))
                h = h + gate * self.step[k] * delta
        return h


class FullHF(torch.nn.Module):
    """The plain HF model, last layer: the form the optimizer fuses into Attention ops."""

    def __init__(self, folder: Path) -> None:
        super().__init__()
        from transformers import AutoModel

        self.base = AutoModel.from_pretrained(folder, attn_implementation="eager",
                                              dtype=torch.float32).eval()

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.base(input_ids=input_ids, attention_mask=attention_mask,
                         token_type_ids=token_type_ids).last_hidden_state


def export_fused(folder: Path, out_root: Path) -> None:
    """HF-pattern graph, unfused export, then the BERT optimizer's fusion into model.onnx."""
    import onnx
    from onnxruntime.transformers import optimizer

    config = json.loads((folder / "config.json").read_text())
    state = load_file(str(folder / "model.safetensors"))
    layers_out: list[int] = []
    if (folder / "reasoner.json").exists():
        layers_out = [int(x) for x in json.loads((folder / "reasoner.json").read_text())["layers"]]
    width = int(config["hidden_size"]) * (len(layers_out) if layers_out else 1)
    out = out_root / folder.name
    out.mkdir(parents=True, exist_ok=True)
    plain = not layers_out and "loop.step" not in state
    module = (FullHF(folder) if plain else HFEncoder(folder, config, layers_out)).eval()
    ids = torch.ones(2, 12, dtype=torch.long)
    raw = out / "raw.onnx"
    with torch.no_grad():
        torch.onnx.export(
            module, (ids, torch.ones_like(ids), torch.zeros_like(ids)), str(raw),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["hidden"],
            dynamic_axes={k: {0: "batch", 1: "seq"} for k in
                          ["input_ids", "attention_mask", "token_type_ids", "hidden"]},
            opset_version=OPSET, dynamo=False,
        )
    fused = optimizer.optimize_model(str(raw), model_type="bert",
                                     num_heads=int(config["num_attention_heads"]),
                                     hidden_size=int(config["hidden_size"]), opt_level=1)
    fused.save_model_to_file(str(out / "model.onnx"), use_external_data_format=False)
    raw.unlink()
    (out / "raw.onnx.data").unlink(missing_ok=True)
    ops = {}
    for n in onnx.load(str(out / "model.onnx"), load_external_data=False).graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    (out / "meta.json").write_text(json.dumps({
        "width": width, "layers": layers_out, "loop": "loop.step" in state,
        "source": folder.name, "hidden": int(config["hidden_size"]), "opset": OPSET,
        "fused_ops": {k: ops[k] for k in ops if k in ("Attention", "SkipLayerNormalization",
                                                     "BiasGelu", "Softmax", "MatMul")},
    }, indent=1))
    print(f"exported {folder.name} (fused): width {width} loop {'loop.step' in state} "
          f"layers {layers_out} ops {ops.get('Attention', 0)} Attention", flush=True)


def export(folder: Path, out_root: Path) -> None:
    config = json.loads((folder / "config.json").read_text())
    state = load_file(str(folder / "model.safetensors"))
    layers_out: list[int] = []
    meta_path = folder / "reasoner.json"
    if meta_path.exists():
        layers_out = [int(x) for x in json.loads(meta_path.read_text()).get("layers", [])]
    if layers_out and "loop.step" in state:
        raise SystemExit("layer outputs with a loop are not an export case")
    enc = Encoder(state, config, layers_out).eval()
    width = enc.hidden * (len(layers_out) if layers_out else 1)
    out = out_root / folder.name
    out.mkdir(parents=True, exist_ok=True)
    ids = torch.ones(2, 12, dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            enc, (ids, torch.ones_like(ids), torch.zeros_like(ids)), str(out / "model.onnx"),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["hidden"],
            dynamic_axes={k: {0: "batch", 1: "seq"} for k in
                          ["input_ids", "attention_mask", "token_type_ids", "hidden"]},
            opset_version=OPSET, dynamo=False,
        )
    (out / "meta.json").write_text(json.dumps({
        "width": width, "layers": layers_out, "loop": "loop.step" in state,
        "source": folder.name, "hidden": enc.hidden, "opset": OPSET,
    }, indent=1))
    print(f"exported {folder.name}: width {width} loop {'loop.step' in state} layers {layers_out}",
          flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for f in sys.argv[2:]:
        export_fused(Path(f).resolve(), root)
