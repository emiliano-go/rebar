"""What the GPU is worth to this model, and where it is worth nothing.

Why this exists: the audit looked slow next to training and the conclusion
drawn was that the GPU does not help the audit. It helps nowhere near as much
as that reading suggests, and the difference is batch size rather than device.

This checkpoint is 3.1 M parameters. At batch 1 a forward pass is a pile of
small matmuls plus kernel launches, so the GPU's advantage is cancelled by the
launch cost and the measurement below lands near 1.1x - which is what "the
audit does not need the GPU" was really observing, while the audit was also
decoding one row at a time. At batch 32 the same arithmetic on the same weights
is about 7-8x faster per row, because 32 rows amortise one launch and fill the
arithmetic units the batch-1 case leaves idle. Training looked fast for exactly
this reason: it runs batch 2 x 8,448 bytes, which is already a matrix.

So the claims gated here are a pair, and the second is only meaningful next to
the first: batching is what buys throughput on either device, and the GPU only
pays once the batch is large enough to cover its launch cost. A future change
that removes the batching, or a deployment that moves the audit onto CUDA while
keeping one row per call, is a regression this catches.

The figures are throughput of the block arithmetic alone. The index is left out
on purpose: it mutates per decode and a device copy of it would price the copy,
not the model. This is a measurement of where the arithmetic is cheaper, which
is the question that was actually being asked.

Run it with no GPU present and it still gates the batching half.
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for path in (PARENT, os.path.join(PARENT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

LENGTH = 512     # the length the audit's prompts actually reach
BATCH = 32       # wide enough to amortise a launch, narrow enough for 8 GB
REPS = 3         # three passes: enough to leave the launch noise behind
BATCHED_GAIN = 2.0    # per-row, one device against itself
DEVICE_GAIN = 1.5     # per-row, the GPU against the CPU at the same batch
FLAT = 2.0            # batch 1: the state the audit is actually in


def _bench(model, torch, ids, reps=REPS):
    """Milliseconds for one pass, with the device quiet before and after."""
    with torch.no_grad():
        model(ids, ids_cpu=ids)
        if ids.is_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(reps):
            model(ids, ids_cpu=ids)
        if ids.is_cuda:
            torch.cuda.synchronize()
    return (time.perf_counter() - started) / reps * 1000.0


def main():
    os.environ.setdefault("REBAR_DECODER", "1")
    try:
        import intent_decoder
    except ImportError as error:
        print("DEVICE-BATCH-SKIP no decoder here: %s" % error)
        return 0
    if not intent_decoder.available():
        print("DEVICE-BATCH-SKIP no checkpoint at %s" % intent_decoder._ckpt())
        return 0

    model, torch, _pidx, _base = intent_decoder._load()
    params = sum(p.numel() for p in model.parameters())
    gate("the probe measures the audit's own weights",
         params > 0, params)

    ids = torch.randint(0, 250, (BATCH, LENGTH))
    one = ids[:1]

    cpu_one = _bench(model, torch, one) / 1.0
    cpu_many = _bench(model, torch, ids) / BATCH
    gate("batching buys throughput on the CPU too",
         cpu_one / cpu_many > BATCHED_GAIN, (cpu_one, cpu_many))

    print("  cpu  batch  1  %8.2f ms/row" % cpu_one)
    print("  cpu  batch %2d  %8.2f ms/row  %.1fx" % (BATCH, cpu_many,
                                                     cpu_one / cpu_many))

    if not torch.cuda.is_available():
        print("DEVICE-BATCH-SKIP no CUDA, the batching half still held")
        return 1 if FAILS else 0

    wide = model.to("cuda")
    gpu_one = _bench(wide, torch, one.to("cuda"))
    gpu_many = _bench(wide, torch, ids.to("cuda")) / BATCH
    model.to("cpu")

    gate("one row at a time is not what a GPU is for",
         cpu_one / gpu_one < FLAT, (cpu_one, gpu_one))
    gate("a full batch is where the GPU pays",
         cpu_many / gpu_many > DEVICE_GAIN, (cpu_many, gpu_many))
    gate("the batching gain is not a device artefact",
         gpu_one / gpu_many > BATCHED_GAIN, (gpu_one, gpu_many))

    print("  gpu  batch  1  %8.2f ms/row  %.1fx vs cpu" % (gpu_one,
                                                          cpu_one / gpu_one))
    print("  gpu  batch %2d  %8.2f ms/row  %.1fx vs cpu, %.1fx vs its own batch 1"
          % (BATCH, gpu_many, cpu_many / gpu_many, gpu_one / gpu_many))

    if FAILS:
        print("DEVICE-BATCH-FAILED %d of %d" % (len(FAILS), len(SEEN)))
        return 1
    print("DEVICE-BATCH-OK")
    return 0


SEEN = []
FAILS = []


def gate(what, ok, detail=""):
    SEEN.append(what)
    if not ok:
        FAILS.append(what)
        print("FAIL %s %r" % (what, detail))
    else:
        print("ok   %s" % what)


if __name__ == "__main__":
    sys.exit(main())
