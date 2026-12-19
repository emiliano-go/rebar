"""Loss, batching and sampling for intent training."""
import intent_core  # noqa: F401  (bootstrap: path/import setup)
from intent_core import ptr_aux_term
import torch.nn.functional as F
import ledger
from v6 import Rebar6, PersistentIndex, SummaryConv, recon_term
import torch



def masked_loss(logits, ids, mask):
    """Cross-entropy where every sample counts once, however much of it is scored.

    A replayed short pair is scored on every one of the thousand-odd positions in
    its packed stream; a long document is scored on the thirty-five bytes of its
    answer. Averaging over scored positions therefore gives the document about
    three per cent of the gradient, and at that weight "the model cannot read" is
    unfalsifiable — the recipe would have decided it before the model was asked.
    Averaging the per-sample means instead gives each sample the same weight.

    It also leaves the short-only recipe exactly as it was: when every sample has
    the same number of scored positions, the mean of the per-sample means is the
    old mean. The gate holds that.
    """
    # Per row, not one reshape: logits[:, :-1] is a view with a gap between
    # batches, so reshaping it to (-1, 260) copies every logit. Each row's
    # slice is contiguous, and cross-entropy is independent per row with
    # reduction="none", so this is bit-identical to the flattened call while
    # allocating no full copy.
    got = torch.stack([
        F.cross_entropy(logits[b, :-1].float(), ids[b, 1:], reduction="none")
        for b in range(ids.shape[0])])
    weight = mask.float()
    per_sample = (got * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
    return per_sample.mean()


def chunked_logits(model, ids, chunk, pidx):
    """Logits for a window longer than one call, cut at chunk boundaries.

    `state` and `state_out` are the model's own contract for continuing a window,
    so the carry crosses each boundary detached and the next chunk starts where
    the last ended - the same scan a decode loop runs. Without a chunk this is the
    plain call, which is what every earlier run used.
    """
    if not chunk:
        return model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)[0]
    state, out = {}, []
    for at in range(0, ids.shape[1], chunk):
        piece = ids[:, at:at + chunk]
        got, _ = model(piece, ids_cpu=piece.cpu(), persistent_index=pidx,
                       state=state, state_out=state)
        out.append(got)
    return torch.cat(out, dim=1)


def aligned_chunk(chunk, tile):
    """`chunk` when the grafts can carry it across the join, else a launch-time refusal.

    The state a chunk hands to the next one is tile-keyed, so a chunk that does not end
    on a tile boundary is not a smaller graph - it is a state the model refuses. That was
    measured rather than assumed: `cost_probe --chunk 256 --tile 512` at window 32,768
    raised "state of a tile-keyed graft must be tile-aligned: t=256 tile=512" from
    `model/v6.py` while sweeping chunk shapes (plan section 2.46). The refusal is correct
    and it arrives too late - a run has already loaded its data and built its streams by
    the time the first step asks - so the same rule is asked here, before the model sees
    a byte. `chunk` 0 is one call for the whole window and has no join, so it is legal at
    any tile.
    """
    chunk, tile = int(chunk or 0), int(tile or 0)
    if chunk and tile and chunk % tile:
        raise SystemExit(
            "--chunk %d is not a multiple of the tile %d: the state a chunk hands "
            "across its join is tile-keyed, so the model refuses a chunk that does not "
            "end on a tile boundary instead of stepping it" % (chunk, tile))
    return chunk


def chunked_loss(model, batch, mask, chunk, pidx):
    """One step's loss with the forward cut into graph boundaries.

    A window is not a call. The peak of a step is 17-40 MB for every tile of graph
    it holds, so 8,192 bytes in one call dies at 7 GiB where the same window cut
    into 1,024-byte pieces costs 0.78 GB (plan sections 2.21 and 2.22). The cut is
    worth having only if it is loss-neutral, so this reproduces `masked_loss`
    rather than approximating it: the per-sample reach is counted from the mask
    before the model runs, each chunk adds its share of the same per-sample mean,
    and the backward runs per chunk so no chunk's graph outlives its own share.

    Logits at position p predict byte p+1, so a chunk covering [at, to) scores
    targets at+1..to through all of its logits, and the next chunk starts at `to`:
    every target is scored exactly once with no overlap. The window's last byte
    has no successor to score it, which is the same byte `masked_loss` cannot
    score either.
    """
    B, T = batch.shape
    reach = mask.float().sum(dim=1).clamp(min=1)
    state = {}
    total = torch.zeros((), device=batch.device)
    parts, sizes = [], []
    for at in range(0, T - 1, chunk):
        to = min(at + chunk, T - 1)
        if to <= at:
            break
        piece = batch[:, at:to]
        logits, _ = model(piece, ids_cpu=piece.cpu(), persistent_index=pidx,
                          state=state, state_out=state)
        ys = batch[:, at + 1:min(to + 1, T)]
        got = F.cross_entropy(logits[:, :ys.shape[1]].reshape(-1, 260).float(),
                              ys.reshape(-1), reduction="none")
        got = got.view(B, -1)
        w = mask[:, at:at + got.shape[1]].float()
        share = ((got * w).sum(dim=1) / reach).mean()
        # The reconstruction term joins the backward but not the reported loss: it is
        # the same optimisation step, and a loss column that silently included it
        # could not be compared with any run that came before. Whether it was on is a
        # recipe field on the record instead, and recon_term returns None when the
        # weight is zero, so nothing here fires unless a caller asked for it.
        term = recon_term(getattr(model, "recon_weight", 0.0),
                          getattr(model, "recon_parts", None))
        aux = ptr_aux_term(model)
        # The reconstruction column is a step's number, not a chunk's. The forward
        # resets its accumulator on every call, so keeping only what the last chunk
        # left would report one chunk's joins as the whole step's evidence - and the
        # last chunk of a window is the one holding the fewest evicted positions. The
        # term still joins each chunk's own backward above; this only collects the
        # values the column is read from.
        parts.extend(p.detach() for p in
                     (getattr(model, "recon_parts", None) or []))
        sizes.extend(getattr(model, "recon_sizes", None) or [])
        _loss = share
        if term is not None:
            _loss = _loss + term
        if aux is not None:
            _loss = _loss + aux
        _loss.backward()
        total = total + share.detach()
    model.recon_parts = parts
    model.recon_sizes = sizes
    return total




def record_run(a, record):
    """Append one record to the log, or nothing at all when the log is switched off."""
    ledger.append(record, a.runlog)


def _stacked_long(long_rows, want_aux):
    """The long pool as three tensors, built once instead of per step.

    The step used to rebuild each chosen row from Python int lists and copy it
    into the batch, mask and aux tensors one row at a time. The values are the
    same; only the allocation moves out of the loop. Mask is uint8 and aux int32
    because they are 0/1 and source positions: keeping them as int64 would spend
    eight bytes where one and four are enough, which is the same waste the aux
    skip in intent_build removes.
    """
    if not long_rows:
        return None, None, None
    ids = torch.tensor([row[0] for row in long_rows], dtype=torch.long)
    mask = torch.tensor([row[1] for row in long_rows], dtype=torch.uint8)
    aux = None
    if want_aux:
        if any(row[2] is None for row in long_rows):
            raise ValueError(
                "pointer aux was requested but the long pool was built "
                "without it: build it with want_aux=True")
        aux = torch.tensor([row[2] for row in long_rows], dtype=torch.int32)
    return ids, mask, aux


class BatchSource:
    """A step's batch, drawn from tensors that are stacked once.

    Holds the packed short streams and the long pool as tensors plus the two
    reusable buffers (mask, aux). `draw` indexes the streams and copies only the
    long rows the step actually picked, so a step allocates one small batch
    tensor and no seq-length Python list. The buffers are refilled in place;
    every consumer (masked_loss, chunked_loss, the model) only reads them.
    """

    def __init__(self, streams, long_rows, batch, seq, dev, want_aux=False,
                 short_masks=None, short_aux=None):
        self.streams = torch.tensor(streams, dtype=torch.long)
        self.n = int(self.streams.shape[0])
        self.short_mask = (torch.tensor(short_masks, dtype=torch.float32)
                           if short_masks is not None else None)
        self.short_aux = (torch.tensor(short_aux, dtype=torch.long)
                          if short_aux is not None else None)
        self.long_ids, self.long_mask, self.long_aux = _stacked_long(
            long_rows, want_aux)
        self.batch = int(batch)
        self.seq = int(seq)
        self.dev = dev
        self.mask = torch.ones((self.batch, self.seq - 1), device=dev)
        self.aux = (torch.full((self.batch, self.seq), -1, device=dev,
                              dtype=torch.long) if want_aux else None)

    def draw(self, indices, long_picks=()):
        batch = self.streams.index_select(0, indices).to(self.dev)
        if self.short_mask is not None:
            self.mask.copy_(self.short_mask.index_select(0, indices).to(self.dev))
        else:
            self.mask.fill_(1)
        if self.aux is not None:
            if self.short_aux is not None:
                self.aux.copy_(self.short_aux.index_select(0, indices).to(self.dev))
            else:
                self.aux.fill_(-1)
        for slot, row in long_picks:
            batch[slot].copy_(self.long_ids[row])
            self.mask[slot].copy_(self.long_mask[row])
            if self.aux is not None:
                self.aux[slot].copy_(self.long_aux[row])
        return batch, self.mask, self.aux


def draw_step(source, order, ptr, pick, long_share):
    """One step's draw, with the loop's RNG order kept exactly.

    `order` is reshuffled at the same point the old list was, and `pick` is
    consumed once per slot whenever a long pool exists - including when
    long_share is 0, where the old loop still drew and rejected. That is what
    makes a run's batch sequence reproducible from its seed.
    """
    if ptr + source.batch > len(order):
        order = torch.randperm(source.n)
        ptr = 0
    indices = order[ptr:ptr + source.batch]
    long_picks = []
    if source.long_ids is not None and len(source.long_ids):
        for slot in range(source.batch):
            if pick.random() < long_share:
                long_picks.append(
                    (slot, pick.randrange(len(source.long_ids))))
    batch, mask, aux = source.draw(indices, long_picks)
    return batch, mask, aux, order, ptr + source.batch
