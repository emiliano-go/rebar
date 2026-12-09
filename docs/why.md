<!-- hand written -->

# Why the parts are shaped as they are

Five choices look strange from outside: computing on the processor when the
machine has a GPU, a window measured in bytes instead of millions, a corpus that
lives on disk instead of in context, an answer that cannot be invented, and
memory figures small enough to look like a mistake. Each section below states the
choice, the number behind it, the alternative that was rejected, and what the
choice costs. Every figure is one a suite or a benchmark recorded, and the module
or suite that produces it is named, so a reader can re-take the measurement
rather than trust this page.

## 1. The processor first, with a GPU path that exists

The machine this was developed on has an RTX 3070 in it, and the served path does
not use it. Measured on that machine, same model, same bytes, batch of one:

| what runs | processor | graphics card |
|---|---|---|
| one forward over 64 bytes | 11.9 ms | 15.0 ms |
| the deployment's decode loop | 182 tokens/s | 62 tokens/s |
| the deployment's prefill loop | 3,138 tokens/s | 32 tokens/s |
| what the weights occupy | 12.4 MB of memory | 22 MB of vram |

The graphics card loses every row, and the reason is arithmetic against
overhead: 3.08 million parameters at a batch of one is a set of kernels whose
work is microseconds each, and every one of them costs a launch and a
synchronisation that is milliseconds. The card only wins when the batch pays for
the launches, and batching is the thing a personal organ does not have: it serves
one person, one request at a time.

The approved escape hatch is built and is not this loop: `model/rebarloop.py`
and `model/rebarloop_fast.py` run on CUDA with static shapes, a ring-buffer KV
window and one set of permanently shaped kernels, specifically so the whole step
can be captured as a CUDA graph. That is the shape where a card pays, one graph
covering many tokens with no per-operation launch, and it is what the research
and training runs use. The comparison in the table above is the deployment's own
per-operation loop, which is the honest comparison for the deployment's own
workload.

Two further reasons, both about installation rather than speed. The Rust port
links nothing but libc, so the served decoder has no CUDA runtime to satisfy and
no driver version to track; and the second machine this system was measured on is
a 2014 ultrabook with no card in it at all, which is not a corner case but the
target class. See [TIERS.md](TIERS.md) for that machine's figures.

What it costs: single-thread throughput and nothing else. There is no batch
scaling, and a deployment that served many people at once would want the graphed
path for exactly the reason the single-request path does not.

## 2. A window of 128 bytes, and the 16k that is not there

The attention window is 128 bytes, and a position also sees the four sinks and
the rest of its own 64-byte tile, so its reach sawtooths between 128 and 192
bytes depending on where in the tile it sits (`model/v2.py`, `_attn_mask`, and
the anchor rule `block64`). Eight layers compose that to about 1.3 KB of text
that the network can actually use, which is the figure the reach probes froze
before any window work (`research/scripts/reach_probe.py`: the dense window dies
past about 1.3 KB, 8 layers times 160 B).

There is no 16k window anywhere in the running system, and it is worth saying
where the number comes from, because it is a real 16k: it is the training
sequence length that `model/v5.py` notes as the whole memory bill under gradient
checkpointing, and it is the 8k, 16k, 32k ladder in `research/scripts/track.py`
and `research/scripts/statecap.py`. That ladder asked whether a wider window
buys task state across a long context. What it found, and what the design acts
on, is that the cheaper move is to keep the track near: state capacity is about
1 KB at a 2 KB window, and refreshing the fact inside the recent context holds
where leaving it behind collapses. So the model keeps a small window and the
system keeps state close, instead of paying quadratic attention to carry a
document.

What the small window buys is the property the whole tier ladder depends on:
cost per byte does not grow with context. `model/rebarloop.py` states it as the
anti-transformer curve, every piece of state bounded so one byte costs the same
at byte 10 and at byte 10 million. `model/kvcache.py` carries exactly the keys
any byte may look at, 193 at most whatever the length, and the port in
`decoder-rs/` does one pass over that same carried set per byte.

What it costs: the network genuinely forgets past its reach. Anything older than
about a kilobyte has to be fetched, not attended, which is the reason for the
next section.

## 3. The corpus stays on disk, and one kilobyte enters at a time

`model/tile_index.py` is how a document is addressed without being loaded. The
text is cut into 1 KB tiles, each tile gets one key, and a question is answered
by one matrix-vector product against the tile keys, after which the winning
tile's raw bytes are fetched and placed in front of the model, inside the window
where copying is local and therefore learnable.

The arithmetic that makes this the shape: 32 million tokens become 31,250 tiles,
whose keys at 256 dimensions in half precision are 16 MB. The corpus itself is
never held: it sits in the files where it already was, and a kilobyte of it is in
the model's hands at a time. The module's own note records the literature this
follows, RETRO's chunk retrieval, Memorizing Transformers reading a stored past,
Infini-attention's bounded memory with local attention, and its capacity table
assumes a 4,096-wide model; at this model's 128 it is smaller still.

Two key sources exist behind one interface. In production the key is the model's
own mean hidden state over the tile, produced during the pretraining forward at
no extra cost. Shipped is a model-free lexical key, a hashed bag of byte
trigrams, so the mechanism can be built and tested without a trained encoder;
`lexical_parity_test.py` measures it as a floor rather than a substitute.

What it costs: a retrieval error is an answer error. A wrong tile is a wrong
citation, which is why every answer about records carries its archive, record
and window, and why an abstention carries no citation at all.

## 4. An answer cannot be invented, because invention has no route

This is not a property of the network. It is the arrangement around it, and the
network has no trusted path through it:

| Gate | What it makes impossible | Where |
|---|---|---|
| Abstain first | The network replaces the rules. It is only asked after the doorman abstains, for reasons it names | `tool_system/intent_decoder.py` |
| Grammar | A proposal with a shape the pipeline cannot read | `tool_system/grammar.py`, an FSM with strict UTF-8 continuation |
| Copy | A value the user did not say: numbers must be exact, words within an edit distance | intent decoder, copy gate |
| Replay | A proposal that could not pass the same validators, confirm gates, access rules and journal as a typed request | intent decoder, replay |
| Evidence | An answer with nothing behind it: a stored answer names its archive, record and window, and an abstention cites nothing | `hallucination_test.py` |

The failure this product exists to prevent is a confident sentence with nothing
behind it, in either direction: a personal answer invented from a web page, a
guess or a plausible record, and equally an abstention that cites evidence it
does not have. Both suites measure it rather than assert it.
`hallucination_test.py` checks eight invariants over the turn path.
`hallucination_measure_test.py` puts questions to a store that holds some of the
answers and not others, and counts the four cells: of four questions the store
can answer, four are answered; of thirteen it cannot, thirteen are refused and
none is invented, including two deliberately unanswerable qualifiers (a
spending question about a submarine) that once answered with the unqualified
total, which is right arithmetic for the wrong question. Both suites record zero
failures in [reference/suites.md](reference/suites.md).

A rate over a small corpus is not a proof, which is why the corpus is printed
with its cells. What is proven is the invariant: no answer about the store
exists without records to cite, and no abstention carries a citation.

What it costs: it abstains far more often than a large model would, and eleven
battery misses stay open by name in [limits.md](limits.md). That is the trade,
and it is the trade the product chose.

## 5. Small enough to live on the machine you own

| what | size | measured by |
|---|---|---|
| parameters | 3,079,826 | `MODEL.md` |
| the published file | 12,364,092 bytes | release checksum |
| the rules layer, resident | 22 MB | `footprint_test.py` |
| the whole organ, resident | 52 to 55 MB | `footprint_test.py`, the served service |
| the weights, if they were on a card | 22 MB of vram | the batch-one measurement above |

Every figure here is a consequence of the four choices above rather than a
target: a byte-level model needs no tokenizer table, a 128-wide 8-layer stack is
3 million parameters, a carried window is 200 keys, a corpus on disk is not
resident, and a decoder with no runtime behind it is 44 MB instead of 566. The
ladder that results is in [TIERS.md](TIERS.md): the engine at 22 MB, the model at
44 MB in its own process and 55 MB served.

What it costs, stated plainly: reach, world knowledge and coverage. This is an
organ that answers about your records and refuses the rest, not a general
assistant. And the limit that remains open: a 1999-class machine is still not
measured, and with the model tier at 52 MB rather than the 566 MB it used to be,
memory is no longer the reason it would be ruled out.

## Where each claim is checked

| Claim | Gate |
|---|---|
| The processor path and the graphics card path propose the same bytes | `decoder_rs_test.py` |
| Tokens per second per backend, per window, per machine | `throughput_test.py` |
| Resident set per tier, measured in separate processes | `footprint_test.py` |
| An answer carries evidence, an abstention does not | `hallucination_test.py` |
| An unknown question is refused, not answered | `hallucination_measure_test.py` |
| The lexical tile key matches the reference implementation | `lexical_parity_test.py` |
| Every number above matches the code | `gen_docs_test.py` |
