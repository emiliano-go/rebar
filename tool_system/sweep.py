"""sweep.py - run the full REBAR suite set with the right environments.

Every env quirk that once produced a false alarm is encoded here:
- rebarcode_test REQUIRES REBAR_VERIFY_PYTHON pointing at a python with
  fastapi installed (the boot venv at /tmp/rebarboot); without it the
  CEGIS gates fail spuriously.
- test_registry_contract.py is the registry contract suite (16 cases).
- facts_prio_test was the documented known-red (5/7) until 08/12/26, when the
  facts store stopped answering a question about one subject with another
  subject's value: it reports 8/8 now.
- corpus_click_test, corpus_flask_test and issues_test report SKIP when the
  verify interpreter is absent, because an environment that is missing is not
  evidence about the engine either way.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_GITHUB = os.path.dirname(os.path.dirname(HERE))
BOOT = os.environ.get("REBAR_VERIFY_PYTHON") or "/tmp/rebarboot/bin/python"
_VENV_CAND = os.path.join(_GITHUB, "accroresolv", ".venv", "bin", "python")
VENV = os.environ.get("REBAR_VENV") or (
    _VENV_CAND if os.path.exists(_VENV_CAND) else sys.executable)
# the tools themselves live in the sibling repository; the engine is here
SIBLING = os.environ.get("REBAR_MCP") or os.path.join(_GITHUB, "rebar-mcp")

SUITES = [
    # (suite, cwd, env, python)
    ("skeleton_test.py", HERE, {}, sys.executable),
    ("scaffold_test.py", HERE, {}, sys.executable),
    ("bash_test.py", HERE, {}, sys.executable),
    ("bash_composite_test.py", HERE, {}, sys.executable),
    ("plan_test.py", HERE, {}, sys.executable),
    ("issues_test.py", HERE, {}, sys.executable),
    ("stdlib_test.py", HERE, {}, sys.executable),
    ("hardening_test.py", HERE, {}, sys.executable),
    ("rebardev_test.py", HERE, {}, sys.executable),
    ("hunt_test.py", HERE, {}, sys.executable),
    ("codegate_test.py", HERE, {}, sys.executable),
    ("rebarpr_test.py", HERE, {}, sys.executable),
    ("tools10.py", HERE, {}, sys.executable),
    ("tool_eval.py", HERE, {}, sys.executable),
    ("help_test.py", HERE, {}, sys.executable),
    ("docs_test.py", HERE, {}, sys.executable),
    ("metrics_docs_test.py", HERE, {}, sys.executable),
    # the copy gate's two halves, which had no standing door at all until now:
    # mcp_client_test held the module's own cases and was never registered, and
    # copygate_refusal_test asks whether the substring tripwire can fire on a
    # sliced field (measured: it cannot, over the battery) and whether a drop is
    # recorded in a form a third party can check (plan sections 2.15 and 10.10).
    ("mcp_client_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("copygate_refusal_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("facts_test.py", HERE, {}, sys.executable),
    ("facts_compound_test.py", HERE, {}, sys.executable),
    # one sentence carrying two requests. The halves are read separately so a
    # compound turn cannot store a record stitched from both, and the gate
    # beside it is the one that says "with Nina and Leo" is a single joint
    # record - which the split must never turn into two meetings.
    ("compound_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("multiarg_test.py", HERE, {"PYTHONPATH": SIBLING}, sys.executable),
    ("multiuser_test.py", HERE, {}, sys.executable),
    ("holes_test.py", HERE, {}, sys.executable),
    ("contacts_test.py", HERE, {}, sys.executable),
    ("injection_test.py", HERE, {}, sys.executable),
    ("totem_test.py", HERE, {}, sys.executable),
    ("codebase_test.py", HERE, {}, sys.executable),
    ("bigrepo_test.py", HERE, {}, sys.executable),
    ("corpus_flask_test.py", HERE, {}, sys.executable),
    ("corpus_click_test.py", HERE, {}, sys.executable),
    ("registry_test.py", HERE, {}, sys.executable),
    ("smalltalk_smoke.py", HERE, {}, sys.executable),
    ("test_registry_contract.py", HERE, {}, sys.executable),
    # the language pack's own gates: English unchanged, an unshipped code
    # refuses, and the deferred Spanish pack measured over a Spanish battery
    # rather than described. It lives beside the pack, not the engine.
    ("lang_test.py", os.path.join(HERE, "..", "model"), {}, sys.executable),
    # what each inference tier costs, measured in one process per tier. It runs
    # under the deployment's interpreter because the tier that matters is the
    # one with the model in it, and the sibling repository supplies rebartools.
    ("footprint_test.py", HERE, {"PYTHONPATH": SIBLING}, VENV),
    # the training recipe has to reproduce itself, or a stage comparison
    # measures the machine instead of the window. It lives beside the trainer,
    # and it takes the cheap shape on the CPU so the sweep needs neither the
    # accelerator nor a full run; the CUDA arm is a command in the plan.
    ("s1_determinism.py", os.path.join(HERE, "..", "training"), {}, VENV),
    # a faster decoder that proposes different bytes is a different tier, so the
    # port is gated against the reference. It runs under the same interpreter as
    # the footprint suite because the comparison needs torch; without it the
    # suite still checks that the port answers and answers the same twice.
    ("decoder_rs_test.py", HERE, {"PYTHONPATH": SIBLING}, VENV),
    # what the two backends cost per token, separately for prefill and decode,
    # because a figure per answer hides which of the two a machine is short of.
    # Same interpreter as the suites above, so both backends can be measured.
    ("throughput_test.py", HERE, {"PYTHONPATH": SIBLING}, VENV),
    # what the reading gate's number can and cannot say. The next stage's
    # decision compares two small counts, so the interval is held to
    # hand-computed values rather than trusted to look reasonable.
    ("eval_interval_test.py", HERE, {"PYTHONPATH": SIBLING}, VENV),
    # the verdict on a stage: two reports in, one exit code out, with the
    # refusals - an unverified skill, an unreadable report, a bar no count can
    # clear - gated as hard as the passes.
    ("stage_gate_test.py", HERE, {}, sys.executable),
    # the decoder's input ceiling: 120 bytes by default, settable for
    # measurement, and a refused request proven to cost no model load. Pure
    # python, because the point is what happens before the model is touched.
    ("decoder_ceiling_test.py", HERE, {}, sys.executable),
    # the selector the copy gate has no counterpart for: a value that is a slice of
    # the source, its width, its candidate count, and where it sits. Pure arithmetic,
    # no model, so the repository's own interpreter runs it.
    ("spanselect_test.py", HERE, {}, sys.executable),
    # the reading path: a proposed template, a value copied out of the page, and the
    # validator still to pass. It runs on stubs because the scores and the gate are both
    # callables, so the composition is gated without a model or a controller.
    ("pointer_test.py", HERE, {}, sys.executable),
    # the frame the copy control was missing: an unseen value inside an edit or a
    # delete. What is gated is the invariant (no value was ever taught) and the
    # instrument itself, on three decoders whose answers are known without a
    # model - echo copies everything, nothing copies none, and a decoder that
    # writes a memorised item in the value's place copies none while showing up
    # in its own column, because that one proposes removing the wrong thing.
    ("oov_edit_test.py", HERE, {}, sys.executable),
    # the three shapes that are not single-needle retrieval, gated on what makes
    # each worth generating: a named invoice among complete decoys, a total that
    # is the sum of purchases rather than one of them, and two halves of an answer
    # that are placed apart. It also holds the family that was written, probed and
    # then left out of FAMILIES, so --mix named it while no corpus contained it.
    ("long_tasks_test.py", HERE, {}, sys.executable),
    # the comparison every accuracy figure in this program is scored with. It is
    # one module rather than a copy per harness precisely so the training
    # evaluator and the long-document harness cannot disagree about what "the
    # same command" means, and this pins its rules in a second, with no model.
    ("text_norm_test.py", os.path.join(HERE, "..", "training"), {},
     sys.executable),
    # the control that measures whether a value the corpus never taught can be
    # copied. Its validity rests on the scoring and training value pools sharing
    # nothing with each other or with the corpus's lists, and the first version
    # of it had five scoring values that were in the lists - so this gate is the
    # only thing standing between the column and a quiet memory test. It costs a
    # handful of doorman calls and no model.
    ("oov_rows_test.py", os.path.join(HERE, "..", "training"), {},
     sys.executable),
    # what the long-document training path scores and what it shows: the mask,
    # the slice around the answer, and that an all-ones mask is the old loss. It
    # needs torch, because the last two gates compare the masked and unmasked
    # arithmetic rather than describing them.
    ("long_train_test.py", os.path.join(HERE, "..", "training"), {}, VENV),
    # the document shapes that exist to stop a stage flattering itself: an
    # aggregation whose total is in the text, a multi-hop whose halves drifted
    # together, a question that carries its own answer. Hermetic - slots come from
    # the module's own lists, so no live organ is needed to check a corpus.
    ("long_docs_test.py", os.path.join(HERE, "..", "training"), {}, VENV),
    # the driver that runs a stage's three measurements in order and hands back the
    # gate's own verdict. Its gates are strings and fixtures - no model is loaded -
    # because what it gets wrong is a path, a flag or a carried number, and each of
    # those produces a verdict with no error printed.
    ("stage_verdict_test.py", os.path.join(HERE, "..", "training"), {},
     sys.executable),
    # the rank arithmetic behind the copy ceiling: whether the byte that had to be
    # read is inside the model's reach or absent from it. The gates run on
    # hand-built tensors because the model is expensive and the arithmetic is where
    # an error would read as a fact about the model instead of a fact about a bug.
    ("copy_ceiling_test.py", os.path.join(HERE, "..", "training"), {},
     VENV),
    # the conditional-capacity pool, which is the model's only branch on tensor
    # values. A host read there cost 96 synchronisations per forward on a card
    # shared with a trainer, 142 ms of a 204 ms call (plan section 2.31), and that
    # is invisible on a cpu - so the gate that runs here is the sync count, which
    # fails on the bug rather than describing it.
    ("pool_dense_test.py", os.path.join(HERE, "..", "model"), {}, VENV),
    # the carried-key stepper at a wider window, because it is what makes a stage
    # gate affordable and it is a second implementation of the same mask. It also
    # pins the served 128-byte window to the arithmetic that shipped, and needs
    # the base checkpoint rather than a stage one.
    ("stepper_window_test.py", os.path.join(HERE, "..", "training"), {}, VENV),
    # the auditor of a long run, because its gates are about the shape of a claim
    # rather than a number. A curve that sorts checkpoints as text draws itself
    # backwards, and one that compares a checkpoint scored on fewer rows than its
    # baseline reports a difference that is really a shorter corpus - both would
    # be read as findings about a model instead of bugs in an auditor.
    ("skill_curve_test.py", os.path.join(HERE, "..", "training"), {}, VENV),
    ("rebarcode_test.py", HERE, {"REBAR_VERIFY_PYTHON": BOOT}, VENV),
]


def run_one(name, cwd, env, py):
    if py == VENV and not os.path.exists(py):
        return "SKIP", "no venv python at %s" % py
    e = dict(os.environ)
    e.update(env)
    try:
        r = subprocess.run([py, name], cwd=cwd, env=e,
                           capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        return "FAIL", "timeout"
    out = (r.stdout or "").strip().splitlines()
    last = out[-1][:90] if out else (r.stderr or "").strip()[:90]
    return ("ok" if r.returncode == 0 else "FAIL"), last


def main():
    fails = []
    for name, cwd, env, py in SUITES:
        status, last = run_one(name, cwd, env, py)
        print("%-26s %-4s %s" % (name, status, last), flush=True)
        if status == "FAIL":
            fails.append(name)
    status, last = run_one("facts_prio_test.py", HERE, {}, sys.executable)
    print("%-26s KNOWN-RED (documented): %s" % ("facts_prio_test.py", last),
          flush=True)
    print("SWEEP-DONE %d suites, %d fail" % (len(SUITES), len(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
