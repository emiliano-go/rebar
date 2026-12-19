#!/usr/bin/env python3
"""code_intent_grammar_test: the code lane, from command text to gated output.

The code-intent canonical templates were added to the constrained decoder's
grammar source (training/intent_data.CODE_CANONICALS, read by
organ.decoder_ckpt.battery_templates). A template is only useful if it lines
up with the rest of the lane, so this suite pins the three joints:

  A  command coverage: every codegen-eval task command the code lane parses
     (core_py.code_commands) has a canonical form the grammar accepts, in
     both the NFA (Grammar) and the determinized DFA (TrieGrammar) - the two
     paths a constrained decode can take.
  B  spec: the spec tail of a request (signature/example) is read by
     code_spec, and the command part alone still parses - the tail must not
     poison the command, and the merged signature must reach the generated
     file.
  C  execution + gate: the generate and scaffold engines produce files that
     codegate parses clean (L1). The gate runs on the engines' real output,
     not on a fixture.

No checkpoint, no GPU, no network. Run:
  python3 tool_system/code_intent_grammar_test.py
Exit 0 = all gates pass.
"""
import ast
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import code_spec  # noqa: E402
import codegate  # noqa: E402
import codegen_eval as ev  # noqa: E402
from core_py import code_commands as cc  # noqa: E402
from organ import decoder as D  # noqa: E402
from organ import grammar as G  # noqa: E402

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:220]))


def main():
    work = tempfile.mkdtemp(prefix="code_intent_grammar_",
                           dir=os.environ.get("TMPDIR") or "/var/tmp")
    try:
        archive = ev.materialize_corpus(work)
        tasks = {t["id"]: t for t in ev.build_tasks(archive)}
        templates = D.battery_templates()
        nfa = G.Grammar(templates)
        trie = G.TrieGrammar(G.dfa_for(tuple(templates)))

        # A: every parsed code command has a grammar-accepted canonical form.
        n_gen = n_scaf = 0
        for tid, task in sorted(tasks.items()):
            gen = cc.generate_command(task["command"])
            scaf = None if gen else cc.scaffold_command(task["command"])
            if gen:
                n_gen += 1
                sample = "generate %s from %s" % (gen["new_name"],
                                                 gen["template"])
            elif scaf:
                n_scaf += 1
                sample = "scaffold %s from %s" % (scaf["name"],
                                                 scaf["templates"])
            else:
                continue
            gate("A grammar accepts %s: %r" % (tid, sample[:56]),
                 nfa.feed(sample) and trie.feed(sample))
        gate("A corpus exercises generate commands", n_gen > 0, n_gen)
        gate("A corpus exercises scaffold commands", n_scaf > 0, n_scaf)

        # B: the spec tail is read, and does not poison the command parse.
        spec_task = tasks["fn_signature_param"]
        spec = code_spec.parse_spec(spec_task["command"])
        gate("B spec: signature parsed", spec["signature"] is not None, spec)
        gate("B spec: example parsed", len(spec["examples"]) == 1, spec)
        command, tail = code_spec.split_spec(spec_task["command"])
        gate("B spec: command part still parses",
             cc.generate_command(command) is not None, command)
        gate("B spec: tail carries the spec", bool(tail), tail)

        # C: engines run, and codegate parses what they wrote.
        for tid, engine in (("fn_rename_control", "template"),
                            ("multi_file_scaffold", "scaffold")):
            sub = ev.ENGINES[engine](tasks[tid])
            gate("C %s: %s engine done" % (tid, engine),
                 sub.get("status") == "done", sub.get("reason"))
            files = sub.get("files") or {}
            gate("C %s: produced files" % tid, bool(files), files.keys())
            for rel, code in sorted(files.items()):
                if not rel.endswith(".py"):
                    continue
                verdict = codegate.verify_python(code)
                gate("C codegate parses %s:%s" % (tid, rel),
                     verdict["parse"] is True, verdict["errors"])

        # B (execution): the requested signature reaches the generated file.
        sub = ev.ENGINES["template"](spec_task)
        code = (sub.get("files") or {}).get(spec_task["entry"], "")
        args = []
        try:
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.FunctionDef) and node.name == "price":
                    args = [a.arg for a in node.args.args]
        except SyntaxError:
            args = []
        gate("B spec: merged signature has the requested parameters",
             args == ["cents", "symbol"], args)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("CODE-INTENT-GRAMMAR-TEST %d pass, %d fail" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
