"""The tiny hashed cross-encoder student for the reader reranker.

The teacher is a 22M MiniLM cross-encoder. The student has to run on CPU inside
the Rust organ, so it cannot carry a 30k-token WordPiece embedding table: it
uses the archive's own tokenizer and hashes tokens into fixed buckets. What it
loses in language priors it gets back from distillation on in-domain pairs,
which is the point of phase 1.

The feature spec is a contract with `organ-rs/src/reader.rs`, not a private
detail. Every number and every hash below has an identical counterpart in
Rust, and the parity fixtures live in both test files:

    dim        32      embedding width
    q_buckets  16384   question token buckets   (32 * 16384 = 524k params)
    d_buckets  16384   passage token buckets    (32 * 16384 = 524k params)
    i_buckets  65536   question x passage buckets (65k params)
    token_cap  48      tokens kept per side

The interaction index is deliberately decomposable::

    idx = ((fnv1a(q) * FNV_PRIME) ^ fnv1a(d)) % i_buckets

Hashing the concatenated string would be one line in Rust but impossible to
vectorise in a training batch, and the two sides must agree exactly or the
exported weights score differently from the trained ones. Both languages
compute the same mix, so the parity test can pin it.

No owner text is stored here: the module handles weights and token hashes.
"""

import array
import json
import os
import re
import struct
import sys

FEATURE_SPEC = "hash-ce-v1"
DIM = 32
Q_BUCKETS = 16384
D_BUCKETS = 16384
I_BUCKETS = 65536
TOKEN_CAP = 48
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MAGIC = b"ORGRDR1\x00"
EXPORT_VERSION = 1
PARAM_CAP = 3_000_000

_WORD = re.compile(r"\w+", re.UNICODE)


def fnv1a(data):
    """FNV-1a 64, the archive's hash (organ-rs/src/learned.rs)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    value = FNV_OFFSET
    for byte in data:
        value ^= byte
        value = (value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return value


def tokenize(text):
    """The Rust `token::tokenize` contract: word runs, lowercased, len >= 2.

    The tokenizer drops one-character tokens and keeps unicode word characters
    (underscore included), which is exactly what `tokenize_both` does before
    stemming. CJK bigrams are not reproduced here; the owner archive is Latin
    text and the Rust side is the authority at serving time.
    """
    out = []
    for match in _WORD.findall(str(text or "").lower()):
        if len(match) >= 2:
            out.append(match)
    return out[:TOKEN_CAP]


def token_bucket(token, buckets):
    return fnv1a(token) % buckets


def interaction_index(hash_q, hash_d, buckets=I_BUCKETS):
    """The decomposable question x passage mix shared with Rust."""
    return (((hash_q * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF) ^ hash_d) % buckets


def encode(text, buckets, cap=TOKEN_CAP):
    """Token bucket ids and raw token hashes for one side of a pair."""
    tokens = tokenize(text)[:cap]
    hashes = [fnv1a(token) for token in tokens]
    return {"tokens": tokens, "hashes": hashes,
            "buckets": [h % buckets for h in hashes]}


def params(spec=None):
    spec = spec or {}
    dim = spec.get("dim", DIM)
    return (spec.get("q_buckets", Q_BUCKETS) * dim
            + spec.get("d_buckets", D_BUCKETS) * dim
            + spec.get("i_buckets", I_BUCKETS) + 1)


def spec_dict():
    return {"feature_spec": FEATURE_SPEC, "version": EXPORT_VERSION,
            "dim": DIM, "q_buckets": Q_BUCKETS, "d_buckets": D_BUCKETS,
            "i_buckets": I_BUCKETS, "token_cap": TOKEN_CAP,
            "hash_prime": FNV_PRIME, "params": params()}


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def build_model(seed=7):
    """The trainable student. Imported lazily so this module stays torch-free."""
    import torch
    from torch import nn

    class HashCrossEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(seed)
            self.q_emb = nn.Embedding(Q_BUCKETS, DIM)
            self.d_emb = nn.Embedding(D_BUCKETS, DIM)
            self.i_w = nn.Embedding(I_BUCKETS, 1)
            self.bias = nn.Parameter(torch.zeros(1))
            for emb in (self.q_emb, self.d_emb, self.i_w):
                nn.init.normal_(emb.weight, std=0.02)

        def forward(self, q_ids, d_ids, q_mask, d_mask, i_idx, i_mask):
            """Score a batch of pairs.

            q_ids/d_ids: [B, L] bucket ids; masks: [B, L] 0/1; i_idx: [B, Lq, Ld]
            interaction buckets; i_mask: [B, Lq, Ld] 0/1 for valid pairs.
            """
            q = self.q_emb(q_ids)
            d = self.d_emb(d_ids)
            q = (q * q_mask.unsqueeze(-1)).sum(1) / q_mask.sum(1, keepdim=True).clamp(min=1)
            d = (d * d_mask.unsqueeze(-1)).sum(1) / d_mask.sum(1, keepdim=True).clamp(min=1)
            base = (q * d).sum(-1)
            inter = self.i_w(i_idx).squeeze(-1)
            inter = (inter * i_mask).sum((1, 2)) / i_mask.sum((1, 2)).clamp(min=1)
            return base + inter + self.bias

    return HashCrossEncoder()


def collate(group_rows, device="cpu"):
    """Pad a list of [positive, negative...] rows into the model's tensors.

    Each row is {"question_buckets", "doc_buckets"} already encoded; the
    interaction indices are built here by broadcasting the two hash lists.
    """
    import torch
    qs = [row["question_buckets"] for row in group_rows]
    ds = [row["doc_buckets"] for row in group_rows]
    qh = [row["question_hashes"] for row in group_rows]
    dh = [row["doc_hashes"] for row in group_rows]
    b = len(group_rows)
    lq = max(1, max(len(x) for x in qs))
    ld = max(1, max(len(x) for x in ds))

    def pad(seqs, width, fill=0):
        out = torch.full((b, width), fill, dtype=torch.long)
        for i, seq in enumerate(seqs):
            if seq:
                out[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    q_ids = pad(qs, lq)
    d_ids = pad(ds, ld)
    # Bucket 0 is a real bucket, so the mask uses sequence length, not id.
    q_mask = torch.zeros((b, lq), dtype=torch.long)
    d_mask = torch.zeros((b, ld), dtype=torch.long)
    for i, seq in enumerate(qs):
        q_mask[i, :len(seq)] = 1
    for i, seq in enumerate(ds):
        d_mask[i, :len(seq)] = 1
    # Hashes are full 64-bit values, so the mix runs in uint64 (wrapping,
    # like Rust's wrapping_mul) before it becomes a torch index.
    import numpy as np
    def pad_u64(seqs, width):
        out = np.zeros((b, width), dtype=np.uint64)
        for i, seq in enumerate(seqs):
            if seq:
                out[i, :len(seq)] = np.asarray(seq, dtype=np.uint64)
        return out
    hq = pad_u64(qh, lq)
    hd = pad_u64(dh, ld)
    with np.errstate(over="ignore"):
        mixed = (hq[:, :, None] * np.uint64(FNV_PRIME)) ^ hd[:, None, :]
    i_idx = torch.from_numpy((mixed % np.uint64(I_BUCKETS)).astype(np.int64))
    i_mask = (q_mask.unsqueeze(2) * d_mask.unsqueeze(1))
    return {"q_ids": q_ids.to(device), "d_ids": d_ids.to(device),
            "q_mask": q_mask.to(device), "d_mask": d_mask.to(device),
            "i_idx": i_idx.to(device), "i_mask": i_mask.to(device)}


def warm_start(model, tokens, embeddings, dim=DIM):
    """Initialise the hashed token tables from pretrained token vectors.

    Random hashed embeddings have to learn that "tide" and "water" are related
    from a few hundred questions, which is exactly what they cannot do. The
    teacher already knows it: project its vocab embedding matrix to `dim` by
    PCA, assign each archive token the projected vector of its wordpiece
    source, and average collisions per bucket. The interaction table stays
    zero, so the student starts as a semantic bag-of-words and learns the
    cross terms from there.

    `tokens` and `embeddings` are parallel (one row per token string); nothing
    is read from an eval split unless the caller puts it there.
    """
    import numpy as np
    import torch
    if len(tokens) != len(embeddings):
        raise ValueError("tokens and embeddings must be parallel")
    if not tokens:
        raise ValueError("no tokens to warm start from")
    matrix = np.asarray(embeddings, dtype=np.float64)
    matrix = matrix - matrix.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    projected = matrix @ vt[:dim].T
    if projected.shape[1] < dim:  # fewer tokens than dim: pad, do not fail
        projected = np.pad(projected, ((0, 0), (0, dim - projected.shape[1])))
    norms = np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
    projected = projected / norms
    for buckets, table in ((Q_BUCKETS, model.q_emb), (D_BUCKETS, model.d_emb)):
        acc = np.zeros((buckets, dim), dtype=np.float64)
        count = np.zeros(buckets, dtype=np.float64)
        for token, vector in zip(tokens, projected):
            bucket = fnv1a(token) % buckets
            acc[bucket] += vector
            count[bucket] += 1
        count = np.maximum(count, 1)[:, None]
        acc = acc / count
        acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-8)
        with torch.no_grad():
            table.weight.copy_(torch.from_numpy(acc.astype(np.float32)))
    return model


def train_student(rows, epochs=30, lr=1e-3, temperature=2.0, seed=7,
                  device="cuda", log=print, dropout=0.0, weight_decay=1e-5,
                  use_interaction=True, eval_fn=None, model=None):
    """Distil the teacher's per-candidate scores into the hashed student.

    `rows` are groups: {"question", "docs": [text...], "scores": [float...]}
    where docs[0] is the positive and scores are the teacher logits. The loss
    is a KL between the two softmaxes at `temperature` plus a pairwise margin
    on the positive, so the student learns both the shape of the list and the
    fact that the first document must outrank the rest.
    """
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    model = (model if model is not None else build_model(seed)).to(device)
    if not use_interaction:
        for param in model.i_w.parameters():
            param.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                           lr=lr, weight_decay=weight_decay)
    prepared = []
    for row in rows:
        enc_q = encode(row["question"], Q_BUCKETS)
        docs = [encode(text, D_BUCKETS) for text in row["docs"]]
        if not docs:
            continue
        prepared.append({
            "question_buckets": enc_q["buckets"],
            "question_hashes": enc_q["hashes"],
            "doc_buckets": [d["buckets"] for d in docs],
            "doc_hashes": [d["hashes"] for d in docs],
            "targets": torch.tensor(row["scores"], dtype=torch.float),
        })
    losses = []
    best = (-1, -1.0, None)
    for epoch in range(epochs):
        total, count = 0.0, 0
        order = torch.randperm(len(prepared))
        for start in range(0, len(order), 16):
            batch = [prepared[i] for i in order[start:start + 16]]
            # Groups have different candidate counts; pad every group to the
            # batch's widest one and mask the padding out of both losses. The
            # pad repeats the positive text, so a bug in the mask cannot
            # invent a negative out of nothing.
            width = max(len(row["doc_buckets"]) for row in batch)
            flat = []
            teacher = torch.full((len(batch), width), -1e4)
            mask = torch.zeros((len(batch), width))
            for i, row in enumerate(batch):
                n = len(row["doc_buckets"])
                texts = row["doc_buckets"] + [row["doc_buckets"][0]] * (width - n)
                hashes = row["doc_hashes"] + [row["doc_hashes"][0]] * (width - n)
                for j in range(width):
                    flat.append({"question_buckets": row["question_buckets"],
                                 "question_hashes": row["question_hashes"],
                                 "doc_buckets": texts[j],
                                 "doc_hashes": hashes[j]})
                teacher[i, :n] = row["targets"][:n]
                mask[i, :n] = 1
            tensors = collate(flat, device=device)
            if dropout:
                # Token dropout, not weight dropout: the failure mode here is
                # memorising one question's exact token set, and dropping
                # tokens forces the score to survive without any one of them.
                keep = (torch.rand_like(tensors["q_mask"], dtype=torch.float)
                        >= dropout).long()
                tensors["q_mask"] = tensors["q_mask"] * keep
                keep = (torch.rand_like(tensors["d_mask"], dtype=torch.float)
                        >= dropout).long()
                tensors["d_mask"] = tensors["d_mask"] * keep
                tensors["i_mask"] = (tensors["q_mask"].unsqueeze(2)
                                     * tensors["d_mask"].unsqueeze(1))
            logits = model(**tensors).view(len(batch), width)
            teacher = teacher.to(device)
            mask = mask.to(device)
            kl = F.kl_div(
                F.log_softmax(logits / temperature, dim=1),
                F.softmax(teacher / temperature, dim=1),
                reduction="batchmean") * temperature * temperature
            margin = F.relu(1.0 - (logits[:, :1] - logits[:, 1:]))
            margin = (margin * mask[:, 1:]).sum() / mask[:, 1:].sum().clamp(min=1)
            loss = kl + margin
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            count += 1
        losses.append(total / max(1, count))
        if log and (epoch % 5 == 0 or epoch == epochs - 1):
            log("student epoch %d loss %.4f" % (epoch, losses[-1]))
        if eval_fn is not None:
            metric = eval_fn(model)
            if metric > best[1]:
                best = (epoch, metric, {k: v.detach().clone()
                                        for k, v in model.state_dict().items()})
                if log:
                    log("student epoch %d val %.4f (best)" % (epoch, metric))
    if eval_fn is not None and best[2] is not None:
        model.load_state_dict(best[2])
        if log:
            log("student restored epoch %d (val %.4f)" % (best[0], best[1]))
    return model, losses


def weights_to_numpy(model):
    """State dict as plain float32 arrays, in the export order."""
    import numpy as np
    state = model.state_dict()
    return {
        "q_emb": state["q_emb.weight"].detach().cpu().numpy().astype(np.float32),
        "d_emb": state["d_emb.weight"].detach().cpu().numpy().astype(np.float32),
        "i_w": state["i_w.weight"].detach().cpu().numpy().reshape(-1).astype(np.float32),
        "bias": state["bias"].detach().cpu().numpy().reshape(-1).astype(np.float32),
    }


def export_model(path, weights, spec=None):
    """Write the serving artifact: magic, JSON header, then little-endian f32.

    The format is intentionally boring: a header a human can read and four
    flat arrays in a fixed order. Rust reads it with `f32::from_le_bytes`, and
    the Python reader below is what the test uses to check the round-trip
    without torch.
    """
    header = dict(spec_dict())
    if spec:
        header.update(spec)
    header["params"] = params(header)
    if header["params"] > PARAM_CAP:
        raise ValueError("student has %d parameters, cap is %d"
                         % (header["params"], PARAM_CAP))
    if sys.byteorder != "little":
        raise RuntimeError("the serving format is little-endian f32")
    order = ["q_emb", "d_emb", "i_w", "bias"]
    expected = {"q_emb": header["q_buckets"] * header["dim"],
                "d_emb": header["d_buckets"] * header["dim"],
                "i_w": header["i_buckets"], "bias": 1}
    vals = []
    for name in order:
        flat = array.array("f", weights[name].reshape(-1).tolist())
        if len(flat) != expected[name]:
            raise ValueError("%s has %d values, expected %d"
                             % (name, len(flat), expected[name]))
        vals.append(flat)
    raw = json.dumps(header, sort_keys=True).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(raw)))
        handle.write(raw)
        for flat in vals:
            flat.tofile(handle)
    return path


def read_export(path):
    """Parse the serving artifact back; returns (header, {name: array})."""
    with open(path, "rb") as handle:
        magic = handle.read(8)
        if magic != MAGIC:
            raise ValueError("bad reader model magic")
        header_len = struct.unpack("<I", handle.read(4))[0]
        header = json.loads(handle.read(header_len).decode("utf-8"))
        order = ["q_emb", "d_emb", "i_w", "bias"]
        expected = {"q_emb": header["q_buckets"] * header["dim"],
                    "d_emb": header["d_buckets"] * header["dim"],
                    "i_w": header["i_buckets"], "bias": 1}
        out = {}
        for name in order:
            flat = array.array("f")
            flat.fromfile(handle, expected[name])
            out[name] = flat
    return header, out


def score_numpy(header, weights, question, doc):
    """The exported score in pure Python, for parity and for tests.

    It is the reference the Rust `ReaderModel::score` must equal; a test that
    only checks Rust against itself would pass with both sides wrong.
    """
    import numpy as np
    q = encode(question, header["q_buckets"], header["token_cap"])
    d = encode(doc, header["d_buckets"], header["token_cap"])
    dim = header["dim"]
    q_emb = np.asarray(weights["q_emb"], dtype=np.float32).reshape(-1, dim)
    d_emb = np.asarray(weights["d_emb"], dtype=np.float32).reshape(-1, dim)
    i_w = np.asarray(weights["i_w"], dtype=np.float32)
    qv = q_emb[q["buckets"]].mean(0) if q["buckets"] else np.zeros(dim, np.float32)
    dv = d_emb[d["buckets"]].mean(0) if d["buckets"] else np.zeros(dim, np.float32)
    base = float((qv * dv).sum())
    total, count = 0.0, 0
    for hq in q["hashes"]:
        for hd in d["hashes"]:
            total += float(i_w[interaction_index(hq, hd, header["i_buckets"])])
            count += 1
    inter = total / count if count else 0.0
    return base + inter + float(weights["bias"][0])
