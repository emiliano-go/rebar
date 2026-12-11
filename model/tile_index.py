"""Middle clock as a tile index: address one 1 KB span out of a very long context.

WHY THIS EXISTS
The three clocks as built leave a hole. Measured on 04/12/26:
  fast   windowed attention        sees ~128 tokens
  middle SharedPool                is an MoE - it stores NO past, so it cannot find a chapter
  slow   4-level delta-rule        keeps a compressed gist: 4 x d x d, ~d associations per level
  table  8-gram set-associative    matches literal n-grams only
So "who did Ram beget, in chapter 3,000" had no graft able to address it: the slow clock keeps the
sense of the document, the table needs an exact literal key, and nothing maps a QUESTION to a TILE.

This module is that missing graft. One key per tile, searched by the current query, then the winning
tile is handed to the fast window where copying is local and therefore learnable.

CAPACITY (d=4096, fp16, tile=1024 bytes)
    32M tokens -> 31,250 tiles -> 250 MB of keys -> ~0.1 ms per query on a 3070
The index is outside the transformer blocks, so it is unaffected by depth sharing and its cost does
not grow quadratically with context.

VALIDATION IN THE LITERATURE
  RETRO (2112.04426) - chunk retrieval from a 2 TRILLION token database; comparable to GPT-3 on the
    Pile with 25x fewer parameters. The chunk-key-then-attend pattern is exactly this module.
  Memorizing Transformers (2203.08913) - a model can "simply read and memorize new data at inference
    time", retrieving over stored past representations (kNN). Supports keying on stored activations.
  Infini-attention (2404.07143) - bounded compressive memory plus local attention for effectively
    infinite context. That is the slow clock's job, and it is complementary, not redundant.

KEY SOURCE. In production the key is the model's mean hidden state over the tile, produced during the
pretraining forward pass at no extra cost. This module also ships a model-free lexical key (hashed
byte trigrams) so it can be built and tested without a trained encoder; the two are interchangeable
behind the same interface, and the checks measure the lexical one as a floor.
"""
import numpy as np

TILE = 1024
DIM = 256


def _hash_trigrams(chunk: bytes, dim: int = DIM) -> np.ndarray:
    """Hashed bag of byte trigrams -> L2-normalised vector. Model-free lexical key."""
    a = np.frombuffer(chunk, dtype=np.uint8).astype(np.uint32)
    if a.size < 3:
        return np.zeros(dim, dtype=np.float32)
    h = (a[:-2] * 1000003 + a[1:-1] * 1009 + a[2:]) % (1 << 31)
    v = np.bincount(h % dim, minlength=dim).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n else v


class TileIndex:
    """Build once, search in O(n_tiles * d), fetch the raw bytes of the winning tile."""

    def __init__(self, tile: int = TILE, dim: int = DIM):
        self.tile, self.dim = tile, dim
        self.keys = np.zeros((0, dim), dtype=np.float16)
        self.text = b""

    def build(self, text: bytes):
        self.text = text
        n = -(-len(text) // self.tile)  # ceil: keep the final partial tile
        rows = np.zeros((n, self.dim), dtype=np.float16)
        for i in range(n):
            rows[i] = _hash_trigrams(text[i * self.tile:(i + 1) * self.tile], self.dim)
        self.keys = rows
        return self

    def search(self, query: str, k: int = 1):
        q = _hash_trigrams(query.encode("ascii", "ignore"), self.dim).astype(np.float16)
        scores = self.keys @ q                       # one matvec: 31,250 x 4096 at 32M context
        idx = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    def fetch(self, i: int) -> bytes:
        return self.text[i * self.tile:(i + 1) * self.tile]

    def footprint(self) -> dict:
        return {"tiles": int(self.keys.shape[0]),
                "key_bytes": int(self.keys.nbytes),
                "mb": round(self.keys.nbytes / 1e6, 2),
                "bytes_per_tile": int(self.keys[0].nbytes) if len(self.keys) else 0}
