#!/usr/bin/env python3
"""Minimal CPU static-embedding verifier backend.

Loads the cached minishlab/potion-base-8M model (WordPiece vocab + one
29528x256 embedding matrix stored as safetensors) with numpy only, so the
pairwise verifier experiments run without torch, a GPU or a model server.
This is a verifier *proxy*: a real 3M-style pairwise render verifier is not
available on this machine.
"""
from __future__ import annotations

import glob
import json
import os
import struct
import unicodedata

import numpy as np

HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")
DEFAULT_REPO = "models--minishlab--potion-base-8M"


def _snapshot_file(repo, name):
    hits = glob.glob(os.path.join(HF_HUB, repo, "snapshots", "*", name))
    if not hits:
        raise FileNotFoundError(os.path.join(HF_HUB, repo, "snapshots", "*", name))
    return sorted(hits)[0]


def _read_safetensors(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        out = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            fh.seek(8 + n + start)
            raw = fh.read(end - start)
            dtype = {"F32": np.float32, "F16": np.float16}[meta["dtype"]]
            out[key] = np.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).copy()
        return out


def _is_punctuation(ch):
    cp = ord(ch)
    return (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126)


def _is_cjk(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


class StaticEmbedder:
    def __init__(self, repo=DEFAULT_REPO):
        tok = json.load(open(_snapshot_file(repo, "tokenizer.json"), encoding="utf-8"))
        model = tok["model"]
        self.vocab = model["vocab"]
        self.lowercase = bool((tok.get("normalizer") or {}).get("lowercase", True))
        self.strip_accents = bool((tok.get("normalizer") or {}).get("strip_accents",
                                                                  self.lowercase))
        self.max_chars = int(model.get("max_input_chars_per_word", 100))
        self.unk = self.vocab.get("[UNK]", 1)
        self.cls = self.vocab.get("[CLS]", 2)
        self.sep = self.vocab.get("[SEP]", 3)
        tensors = _read_safetensors(_snapshot_file(repo, "model.safetensors"))
        self.emb = tensors["embeddings"].astype(np.float32)

    # -- tokenizer ---------------------------------------------------------
    def _normalize(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or (cp < 32 and ch not in "\t\n\r"):
                continue
            if _is_cjk(cp):
                out.append(" " + ch + " ")
            else:
                out.append(ch)
        text = "".join(out)
        if self.strip_accents:
            text = "".join(c for c in unicodedata.normalize("NFD", text)
                           if unicodedata.category(c) != "Mn")
        if self.lowercase:
            text = text.lower()
        return text

    def _pre_tokenize(self, text):
        words = text.strip().split()
        pieces = []
        for word in words:
            buf = ""
            for ch in word:
                if _is_punctuation(ch):
                    if buf:
                        pieces.append(buf)
                        buf = ""
                    pieces.append(ch)
                else:
                    buf += ch
            if buf:
                pieces.append(buf)
        return pieces

    def _wordpiece(self, word):
        if len(word) > self.max_chars:
            return [self.unk]
        pieces = []
        start = 0
        while start < len(word):
            end = len(word)
            matched = None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    matched = self.vocab[sub]
                    break
                end -= 1
            if matched is None:
                return [self.unk]
            pieces.append(matched)
            start = end
        return pieces

    def tokenize(self, text):
        ids = []
        for word in self._pre_tokenize(self._normalize(text)):
            ids.extend(self._wordpiece(word))
        return ids

    # -- embedding ---------------------------------------------------------
    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = np.zeros((len(texts), self.emb.shape[1]), dtype=np.float32)
        for i, text in enumerate(texts):
            ids = self.tokenize(text)
            if not ids:
                continue
            vec = self.emb[np.asarray(ids, dtype=np.int64)].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm:
                vec = vec / norm
            out[i] = vec
        return out

    def cosine(self, a, b):
        va = self.embed(a)
        vb = self.embed(b)
        return float((va * vb).sum())


if __name__ == "__main__":
    e = StaticEmbedder()
    print("vocab", len(e.vocab), "dim", e.emb.shape)
    print("tokens", e.tokenize("How many items of clothing did I return to the store?"))
    pairs = [
        ("How many shirts did I buy?", "I bought three shirts at the mall."),
        ("How many shirts did I buy?", "The weather was cold and rainy."),
        ("How many plants did I acquire?", "I got a fern and a cactus from the nursery."),
    ]
    for a, b in pairs:
        print(round(e.cosine(a, b), 4), a, "||", b)
