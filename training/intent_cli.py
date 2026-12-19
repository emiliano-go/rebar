"""Command line flags for intent training."""
import intent_core  # noqa: F401  (bootstrap: path/import setup)
from intent_core import _summary_rates_arg
import argparse





def _parse_args():
    ap = argparse.ArgumentParser()
    _add_core_args(ap)
    _add_geometry_args(ap)
    _add_pointer_args(ap)
    _add_kl_copy_args(ap)
    _add_data_args(ap)
    _add_run_args(ap)
    _add_think_args(ap)
    a = ap.parse_args()
    return a, ap, _validate_args(a, ap)


def _add_core_args(ap):
    """Add the inputs, outputs and optimisation flags."""
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_intent.pt")
    ap.add_argument("--data", default="/data/ornith-byte/intent")
    # Shape sweep: read the architecture from an explicit shape instead of the
    # hardcoded shipped one. Defaults keep 128x8x4 bit-identical.
    ap.add_argument("--d", type=int, default=None,
                    help="model width; default 128 (the shipped arm)")
    ap.add_argument("--layers", type=int, default=None,
                    help="block count; default 8 (the shipped arm)")
    ap.add_argument("--heads", type=int, default=None,
                    help="attention heads; default 4 (the shipped arm)")


def _add_geometry_args(ap):
    """Add the attention geometry, carry and summary compression flags."""
    ap.add_argument("--use_index", action="store_true",
                    help="index-graft variant: live PersistentIndex during "
                         "training; its trained state ships with the ckpt")
    ap.add_argument("--window", type=int, default=128,
                    help="per-layer attention reach in bytes; 128 is the "
                         "shipped number and leaves every existing run "
                         "bit-identical, because 128 is also the default the "
                         "model already carries")
    ap.add_argument("--carry", type=int, default=0,
                    help="keys carried across tile joins; defaults to "
                         "--window, and must not be smaller than it or every "
                         "tile join is a discontinuity (see copy_train.py)")
    ap.add_argument("--allow-regauge", action="store_true",
                    dest="allow_regauge",
                    help="narrow or widen the reach of a warm checkpoint on "
                         "purpose; without it a --window/--carry that disagrees "
                         "with the checkpoint's own geometry is refused")
    ap.add_argument("--device", default="auto",
                    help="`auto` uses CUDA when it is present and the CPU "
                         "otherwise; a determinism gate pins `cpu`, because the "
                         "delivered tier is a CPU tier")
    ap.add_argument("--no-deterministic", dest="deterministic",
                    action="store_false",
                    help="let cuBLAS and the kernels pick their own reductions:"
                         " faster, and two runs of the same recipe stop being "
                         "comparable, so every later stage loses its baseline")
    ap.add_argument("--tile", type=int, default=0,
                    help="the forward's own unit; 0 keeps the model's 64. A "
                         "supertile is 4.6x faster and 5.8x smaller at the same "
                         "window and is the same arithmetic over a wider visible "
                         "prefix, but it is a model change when sequences exceed "
                         "the window, so it is recorded in the run and the skill "
                         "is re-gated after (plan sections 2.22, 2.23, item 20)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="cut the forward into graph boundaries this many bytes "
                         "wide; 0 is one call for the whole window. The peak of a "
                         "step is 17-40 MB for every tile of graph it holds, so an "
                         "8,192-byte window dies at 7 GiB in one call where the "
                         "same window costs 0.78 GB cut into 1,024-byte pieces "
                         "(plan sections 2.21, 2.22, item 21). Measured 09/12/26: "
                         "0.58 GB peak with the allocator reset at window 8,192, "
                         "tile 512, batch 2. It is NOT quite loss-neutral - "
                         "4.465889 in one call against 4.451546 cut at 128 and "
                         "4.449511 at 256, at seq 512, so the cut keeps about "
                         "0.3%% more reach than the single call and the claim that "
                         "it is neutral by construction was wrong. It changes no "
                         "semantics the model can see beyond that reach, which is "
                         "why it is adopted with the number recorded rather than "
                         "asserted. It must be a multiple of the tile, because the "
                         "state a chunk hands across its join is tile-keyed and the "
                         "model refuses a chunk that does not end on a tile boundary "
                         "- refused here, before the run loads its data (section 2.46)")
    ap.add_argument("--sink", type=int, default=None,
                    help="keys kept from the *start* of the carry at each tile "
                         "join, beside the most recent win_kv - the attention "
                         "sink StreamingLLM shows window attention collapsing "
                         "without. 0 is the old truncation exactly and is the "
                         "default for every run that does not set it (item 26c)")
    ap.add_argument("--recon-weight", type=float, default=0.0,
                    dest="recon_weight",
                    help="weight on the attention-reconstruction loss for the carried "
                         "summaries (item 26d). 0 is off, and leaves both the join's "
                         "arithmetic and the objective exactly as they were.")
    ap.add_argument("--summary-tiles", type=int, default=None, dest="summary_tiles",
                    help="summarised slots carried beside the window at each tile "
                         "join: the evicted middle is mean-pooled in groups of "
                         "--summary-rate and the most recent --summary-tiles summaries "
                         "ride beside the sink and the recent keys (item 26d). 0 "
                         "is keep_keys exactly, and unset leaves whatever the "
                         "checkpoint carried. Carrying summaries without the "
                         "attention-reconstruction loss measures an untrained "
                         "summary - the control that loss has to beat, not a "
                         "mechanism credited in advance")
    ap.add_argument("--summary-rate", type=int, default=None, dest="summary_rate",
                    help="how many evicted keys pool into one summary; 1 keeps "
                         "them verbatim, 2 halves the slots. Ignored unless "
                         "--summary-tiles is set")
    ap.add_argument("--summary-rates", type=_summary_rates_arg, default=None,
                    dest="summary_rates",
                    help="comma-separated compression ratios sampled per step "
                         "(item 26d, after Activation Beacon), e.g. 2,4,8. One conv "
                         "per rate is built before the optimizer, and a single-rate "
                         "checkpoint's compressor migrates onto its own rate. Unset "
                         "is the fixed --summary-rate, exactly as before")


def _add_pointer_args(ap):
    """Add the pointer head and its priors flags."""
    ap.add_argument("--pointer-head", action="store_true", dest="pointer_head",
                    help="learned pointer over source positions (pointer-"
                         "generator style): content matching trained directly "
                         "by the value-byte loss. Chunked training carries "
                         "detached key history across chunk boundaries in "
                         "state, so matches reach back across chunks")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="per-block gradient checkpointing (recompute in "
                         "backward): trades ~30% step time for activation "
                         "memory - required for chunk=0 joint training "
                         "at seq8192 on an 8GB card (OOM-measured)")
    ap.add_argument("--ptr-only-steps", type=int, default=0,
                    dest="ptr_only_steps",
                    help="freeze every non-pointer parameter for the first "
                         "N steps (the head calibrates against the warm "
                         "trunk's representations before joint training "
                         "reshapes them). Full-graph (chunk=0) short-seq "
                         "runs use this to form matching before the "
                         "chunked long phase; diagnosis Round 103")
    ap.add_argument("--ptr-aux-weight", type=float, default=0.0,
                    dest="ptr_aux_weight",
                    help="weight on the direct pointer CE at known value "
                         "source positions (0 = mixture gradient only)")
    ap.add_argument("--ptr-prompt-mask", action="store_true",
                    dest="ptr_prompt_mask",
                    help="restrict pointer source keys to prompt bytes, "
                         "excluding the target region the model itself "
                         "generates (matches greedy decode, where the "
                         "pointer attending its own bytes feeds repetition)")
    ap.add_argument("--ptr-variant", default="", dest="ptr_variant",
                    help="comma-free string of composed pointer priors: "
                         "'rel' (log-distance bias ptr_rel_bias), 'state' "
                         "(copy-state cursor kernel ptr_state_kernel), or "
                         "both joined by '+'. Empty is the shipped head")
    ap.add_argument("--ptr-rel-init", type=float, default=None,
                    dest="ptr_rel_init",
                    help="initialize ptr_rel_bias to slope*[0..7] (bucket b "
                         "is distance 2**b; 0.5 is the hand-set distant-match "
                         "prior that measured 9/16 copied). Learnable after")
    ap.add_argument("--ptr-cursor-init", type=float, default=None,
                    dest="ptr_cursor_init",
                    help="initialize ptr_state_kernel to w*[0,.5,1,.5,0] "
                         "(triangular cursor prior; 2.0 measured 14/16 copied "
                         "at inference). Learnable after")
    ap.add_argument("--ptr-lr", type=float, default=0.0, dest="ptr_lr",
                    help="learning rate for the pointer head's own parameters "
                         "(ptr_q/ptr_k/ptr_gate), cosine-decayed to 0.1x over "
                         "the run while the trunk keeps --lr. 0 (the default "
                         "when --pointer-head is on) is 1e-3, the rate the "
                         "MQAR-QA probe proved on this head: at the trunk's "
                         "fine-tune rate the head's gradient is three orders "
                         "below the trunk's and 2,400 steps leave it at init "
                         "(s2p8k, measured on its checkpoints)")


def _add_kl_copy_args(ap):
    """Add the KL anchor and hardwired copy table flags."""
    ap.add_argument("--kl-anchor", default="",
                    help="checkpoint to hold the distribution against: a "
                         "frozen copy of the arm this run started from, added "
                         "as --kl-weight * KL(arm || anchor) on the scored "
                         "positions. The reported loss stays cross-entropy, "
                         "the way it does for the reconstruction term")
    ap.add_argument("--kl-weight", type=float, default=0.0,
                    help="weight of the anchor KL term; 0 (default) adds "
                         "nothing and is bit-identical to a run without it")
    ap.add_argument("--copy-beta-init", type=float, default=None,
                    dest="copy_beta_init",
                    help="initial strength of the hardwired copy bonus (the "
                         "learned copy_beta starts at 30 when unset). The "
                         "bonus is a hard logit add, so 30 forces the copied "
                         "byte wherever an n-gram match exists: fine for an "
                         "OOV-copy arm and hostile to ordinary repeats. "
                         "Recorded in the weights, applied before the "
                         "optimizer is built")
    ap.add_argument("--copy-ngram", type=int, default=0, dest="copy_ngram",
                    help="hardwired induction bias over this many trailing bytes "
                         "(1..8): the byte that followed the last previous "
                         "occurrence of the current n-gram gets a learned logit "
                         "bonus. 0 is off and bit-identical. Applies on the "
                         "full-sequence forward; chunked training sees matches "
                         "within a chunk only")
    ap.add_argument("--summary-ramp", type=int, default=0, dest="summary_ramp",
                    help="open the summarised-slot budget over this many steps, from "
                         "one slot to --summary-tiles (item 26d, after Proteus). A "
                         "static bottleneck lets early bytes sit in the state before "
                         "the compressor can write anything worth carrying. 0 is off "
                         "and leaves the geometry exactly as it was")


def _add_data_args(ap):
    """Add the data pools, loss masking and carry detachment flags."""
    ap.add_argument("--detach-carry", action="store_true", dest="detach_carry",
                    help="cut the carry's graph at the tile join, so the backward "
                         "pass does not hold one window's keys once per tile. Measured "
                         "09/12/26: a 32,768-byte training step at tile 512, chunk "
                         "1,024 and batch 1 peaked near 4.25 GB against 1.58 GB for a "
                         "forward pass at the same window, and that gap is retention "
                         "rather than attention (plan section 2.42). It is a recipe "
                         "change - the carry stays differentiable inside a tile and "
                         "not across tiles - so the skill is re-gated after any run "
                         "that uses it")
    ap.add_argument("--long", default="",
                    help="directory holding long-document train.jsonl and "
                         "val.jsonl; each example is a document window plus the "
                         "question, and only the target bytes are scored")
    ap.add_argument("--long-share", type=float, default=0.5,
                    help="fraction of each batch drawn from the long-document "
                         "pool; the rest replays short pairs, so a window is not "
                         "bought by trading away the 82-byte skill")
    ap.add_argument("--value-only", action="store_true",
                    help="supervise only the target bytes that were read out of "
                         "the document, not the sentence around them, where the "
                         "corpus records them. The template is most of the "
                         "target and is already known, so a loss over all of it "
                         "is mostly a loss on what the stage can already write")
    ap.add_argument("--value-only-short", action="store_true",
                    dest="value_only_short",
                    help="apply the value-only mask to packed short intent "
                         "streams too: score slot-value bytes plus [10,EOT], not "
                         "the prompt or the template known to the stage")
    ap.add_argument("--target-only-short", action="store_true",
                    dest="target_only_short",
                    help="score the whole canonical target body (template plus "
                         "slot value) and its terminators on packed short intent "
                         "streams, not the paraphrased prompt: a targeted loss "
                         "for exactness when the template, not the anchor, is "
                         "what the model gets wrong")
    ap.add_argument("--oov-data", default="",
                    help="directory holding train_oov.jsonl; defaults to "
                         "--data when --oov-share is positive")
    ap.add_argument("--oov-share", type=float, default=0.0,
                    help="target fraction of training streams drawn from the "
                         "OOV pool (0 disables; e.g. 0.2 oversamples OOV rows to "
                         "20%% of stream draws). Legacy runs (new mix flags off) "
                         "follow --value-only-short; with --replay-share or "
                         "--oov-full-share set, this is the OOV value-only pool "
                         "and --oov-full-share selects whole-target OOV streams")
    ap.add_argument("--replay-share", type=float, default=0.0,
                    help="fraction of the final short-stream mix drawn from a "
                         "clean full-target replay pool (all bytes scored, "
                         "prompt included); 0 disables")
    ap.add_argument("--replay-data", default="",
                    help="directory holding the clean replay train.jsonl; "
                         "defaults to --data")
    ap.add_argument("--oov-full-share", type=float, default=0.0,
                    dest="oov_full_share",
                    help="fraction of the final short-stream mix drawn from OOV "
                         "rows supervised on the whole target body (prompt "
                         "unscored); 0 disables")


def _add_run_args(ap):
    """Add the checkpoint cadence, run log and validation flags."""
    ap.add_argument("--no-val", action="store_true",
                    help="skip the validation passes; for a gate that compares "
                         "arithmetic rather than accuracy")
    ap.add_argument("--save-every", type=int, default=0, metavar="N",
                    required=True,
                    help="mandatory at launch and must satisfy "
                         "0 < N < --steps: save a step-numbered checkpoint "
                         "every N steps, so an interruption hours in still "
                         "leaves a checkpoint behind")
    ap.add_argument("--resume", default="",
                    help="resume a checkpoint saved with optimizer and loop "
                         "state (a pause checkpoint or a step checkpoint) at "
                         "its recorded step")
    ap.add_argument("--pause-file", default="",
                    help="where SIGTERM/SIGINT writes a resumable checkpoint; "
                         "default <out>.resume.pt")
    ap.add_argument("--val-every", type=int, default=400,
                    help="steps between validation passes (the stage table in "
                         "the plan asks for 100)")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl",
                    help="append one JSON record per run, so the plan's status "
                         "can be read from what the runs said rather than from "
                         "what a report remembered")
    ap.add_argument("--tag", default="",
                    help="free-text label for the run record, e.g. s1-gate")


def _add_think_args(ap):
    """Add the thinking recurrence and trunk freezing flags."""
    ap.add_argument("--think-mode", default="off", dest="think_mode",
                    choices=["off", "naive", "damped", "damped_layer", "loop"],
                    help="inference-time thinking to train for (model/v6.py "
                         "_tile_blocks): off is bit-identical to every "
                         "existing run. damped/damped_layer are the "
                         "sub-stepped refinements of Chen et al. "
                         "arXiv:2605.23872; naive is plain reapplication; "
                         "loop is fixed-K recurrent passes with zero-init "
                         "residual and input-injection gates")
    ap.add_argument("--think-steps", type=int, default=1, dest="think_steps",
                    help="sub-steps K at serving; with --think-random this "
                         "is the maximum sampled per step (Huginn-style: "
                         "random r per sequence so the checkpoint serves "
                         "every K it trained at, Geiping et al. NeurIPS'25)")
    ap.add_argument("--think-anchor", type=float, default=0.0,
                    dest="think_anchor",
                    help="beta in beta*g(x0)+(1-beta)*x_K (Alg.3 eq.16); "
                         "0 is pure damped Euler, 1 is the plain pass")
    ap.add_argument("--think-lo", type=int, default=-1, dest="think_lo",
                    help="first layer of the damped_layer window; -1 keeps "
                         "the model's quarter-depth default")
    ap.add_argument("--think-hi", type=int, default=-1, dest="think_hi",
                    help="last layer of the damped_layer window; -1 keeps "
                         "the model's half-depth default")
    ap.add_argument("--think-random", action="store_true", dest="think_random",
                    help="sample K per step from 1..--think-steps with "
                         "weights favouring small K (1 is the identity "
                         "path, so pre-think behaviour is trained too)")
    ap.add_argument("--freeze-trunk", action="store_true", dest="freeze_trunk",
                    help="train only loop_ parameters; keep every base weight "
                         "frozen so K=1 behaviour is preserved")


def _validate_args(a, ap):
    """Refuse flag combinations that cannot run; returns the effective carry."""
    if not 0 < a.save_every < a.steps:
        ap.error("--save-every must be > 0 and < --steps (%d), got %d: 0 saves "
                 "only at the end and >= steps saves nothing mid-run"
                 % (a.steps, a.save_every))
    if a.think_steps < 1:
        ap.error("--think-steps must be >= 1, got %d: naive thinking runs the "
                 "stack that many times (0 is no pass at all) and --think-random "
                 "samples from 1..--think-steps (an empty range)"
                 % a.think_steps)
    if a.think_mode == "loop" and a.think_random:
        ap.error("--think-random is not supported with --think-mode loop: "
                 "the clean recurrence experiment uses one fixed K")
    if not 0.0 <= a.think_anchor <= 1.0:
        ap.error("--think-anchor must be in [0, 1], got %r: it is the beta in "
                 "beta*g(x0)+(1-beta)*x_K" % a.think_anchor)
    if a.think_lo >= 0 and a.think_hi >= 0 and a.think_lo > a.think_hi:
        ap.error("--think-lo %d is above --think-hi %d: the damped window is "
                 "empty" % (a.think_lo, a.think_hi))
    if a.kl_weight < 0.0:
        ap.error("--kl-weight must be >= 0, got %r" % a.kl_weight)
    if a.kl_weight and not a.kl_anchor:
        ap.error("--kl-weight %.3f needs --kl-anchor: the term is a distance "
                 "to a checkpoint, and there is no default arm to hold"
                 % a.kl_weight)
    if a.kl_weight and a.chunk:
        ap.error("--kl-weight is read from one full forward and --chunk splits "
                 "the forward into graph boundaries; run at --chunk 0 or drop "
                 "the anchor")
    return a.carry or a.window
