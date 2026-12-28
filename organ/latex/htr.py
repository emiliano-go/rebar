"""Handwriting recognition for single text-line images with TrOCR-small
(microsoft/trocr-small-handwritten, torch weights). CPU only.

Optional LoRA adapter: pass adapter_dir produced by organ/latex/finetune.py.
Only the base model or base+adapter is used; nothing is silently swapped."""
from __future__ import annotations

import os
from typing import List, Optional

from PIL import Image

DEFAULT_MODEL = "/data/agent-work/latex/models/trocr-small-handwritten"


class TrOCRLines:
    def __init__(self, model_dir: str = DEFAULT_MODEL, adapter_dir: Optional[str] = None):
        import torch
        from transformers import (TrOCRProcessor, VisionEncoderDecoderModel,
                                  ViTImageProcessor, XLMRobertaTokenizerFast)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        self.torch = torch
        # Fast tokenizer from the checkpoint's tokenizer.json (XLM-R vocabulary);
        # loaded explicitly so AutoTokenizer's tiktoken path is never taken.
        tok = XLMRobertaTokenizerFast(tokenizer_file=os.path.join(model_dir, "tokenizer.json"))
        img = ViTImageProcessor.from_pretrained(model_dir)
        self.processor = TrOCRProcessor(image_processor=img, tokenizer=tok)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).eval()
        self.adapter = None
        if adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir).eval()
            self.adapter = adapter_dir

    def recognize(self, images: List[Image.Image], batch: int = 8, max_new_tokens: int = 96) -> List[str]:
        out: List[str] = []
        for i in range(0, len(images), batch):
            imgs = [im.convert("RGB") for im in images[i:i + batch]]
            px = self.processor(images=imgs, return_tensors="pt").pixel_values
            with self.torch.no_grad():
                ids = self.model.generate(px, max_new_tokens=max_new_tokens, num_beams=1)
            out.extend(t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True))
        return out


SPECIAL_IDS = (0, 1, 2)  # <s>, <pad>, </s> in the TrOCR vocabulary


def _words_from_tokens(tok, ids, probs):
    """Group sentencepiece tokens into words. A token starting with the
    space marker begins a new word; a word's confidence is its least likely
    token. Returns [(word, min_prob)]."""
    words = []
    for i, p in zip(ids, probs):
        piece = tok.convert_ids_to_tokens(int(i))
        if piece is None or int(i) in SPECIAL_IDS:
            continue
        if piece.startswith("▁") or not words:
            words.append([piece.lstrip("▁"), p])
        else:
            words[-1][0] += piece
            words[-1][1] = min(words[-1][1], p)
    return [(w, float(p)) for w, p in words if w]


def recognize_scored(self, images, max_new_tokens: int = 96):
    """Greedy decode with per-token probabilities.
    Returns a list of dicts: text, words [(word, min_prob)]."""
    out = []
    for im in images:
        px = self.processor(images=im.convert("RGB"), return_tensors="pt").pixel_values
        with self.torch.no_grad():
            g = self.model.generate(px, max_new_tokens=max_new_tokens, num_beams=1,
                                    output_scores=True, return_dict_in_generate=True)
        seq = g.sequences[0].tolist()[1:]
        probs = []
        for t, s in enumerate(g.scores):
            pr = self.torch.softmax(s[0].float(), -1)
            probs.append(float(pr[seq[t]]))
        seq = seq[:len(probs)]
        words = _words_from_tokens(self.processor.tokenizer, seq, probs)
        text = " ".join(w for w, _ in words)
        out.append({"text": text, "words": words})
    return out


def nbest_texts(self, image, beams: int = 4, max_new_tokens: int = 96):
    px = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    with self.torch.no_grad():
        ids = self.model.generate(px, max_new_tokens=max_new_tokens, num_beams=beams,
                                  num_return_sequences=beams)
    return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


def forced_score(self, image, texts):
    """Image support for candidate texts: mean log-probability per target token
    of each text under the recognizer, given the image (teacher forcing).
    Higher is better support. Targets are the text tokens plus </s>."""
    tok = self.processor.tokenizer
    px = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    res = []
    for t in texts:
        enc = tok(t, add_special_tokens=True, return_tensors="pt").input_ids[0]
        tgt = enc[1:]                                   # drop <s>, keep </s>
        dec_in = self.torch.cat([self.torch.tensor([2]), tgt[:-1]])
        with self.torch.no_grad():
            logits = self.model(pixel_values=px, decoder_input_ids=dec_in[None]).logits[0]
        lp = self.torch.log_softmax(logits.float(), -1)
        val = lp[self.torch.arange(len(tgt)), tgt].mean().item()
        res.append(val)
    return res


TrOCRLines.recognize_scored = recognize_scored
TrOCRLines.nbest_texts = nbest_texts
TrOCRLines.forced_score = forced_score
