"""Why does the class bm25 return all-zero? Inspect the sparse column slice semantics."""
import numpy as np
from lexical_index import LexicalIndex
doc = (b"alpha beta gamma delta\n" * 40 + b"beta omega sigma\n" * 40 +
       b"gamma zeta warranty charged\n" * 40)
L = LexicalIndex(64, method="bm25").build(doc)
print("counts format:", L._counts.format, "shape:", L._counts.shape)
col = L._counts[:, 1]
print("sliced format:", col.format, "indices[:6]:", col.indices[:6], "data[:6]:", col.data[:6])
print("bm25 search 'warranty charged':", L.search("warranty charged", k=3, method="bm25"))
