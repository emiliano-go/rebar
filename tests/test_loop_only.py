"""Organs must be reached through loop moves, not imported directly by serving code.

The scan covers serving-side Python under tool_system/ and core_py/ (excluding
loop_moves itself, fixtures, and tool_system *_test.py scripts). Imports of
organ.graph are allowed because the graph loop is the orchestration layer.

KNOWN is the explicit migration baseline: remove entries as organs get their
own moves; any new organ import fails.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOTS = ('tool_system', 'core_py')

KNOWN = Counter({
    ('core_py/argument_reconcile.py', 'organ.call_binder'): 2,
    ('core_py/code_ground.py', 'organ.grounding'): 1,
    ('core_py/context_answer.py', 'organ.consumer.consumer_span'): 1,
    ('core_py/explain_route.py', 'organ.answer_head'): 2,
    ('core_py/explain_route.py', 'organ.explain'): 1,
    ('core_py/extraction_bind_parts/binder.py', 'organ.call_binder'): 1,
    ('core_py/extraction_bind_parts/lexicons.py', 'organ.call_binder'): 1,
    ('core_py/extraction_bind_parts/names.py', 'organ.call_binder'): 1,
    ('core_py/extraction_bind_parts/readers_place.py', 'organ.call_binder'): 1,
    ('core_py/extraction_bind_parts/readers_value.py', 'organ.call_binder'): 1,
    ('core_py/handle_core.py', 'organ.claim_verify'): 1,
    ('core_py/handle_core.py', 'organ.consumer'): 1,
    ('core_py/handle_core.py', 'organ.cq_chat_fallback'): 1,
    ('core_py/handle_core.py', 'organ.internal.fact_recall'): 1,
    ('core_py/handle_core.py', 'organ.web_research'): 1,
    ('core_py/handle_exec_parts/definition.py', 'organ.consumer'): 1,
    ('core_py/handle_exec_parts/definition.py', 'organ.consumer.consumer_answer'): 1,
    ('core_py/handle_exec_parts/route.py', 'organ.consumer.relation_chain'): 1,
    ('core_py/handle_gates.py', 'organ.consumer'): 5,
    ('core_py/handle_gates.py', 'organ.web_research'): 1,
    ('core_py/handle_gates.py', 'organ.web_weather'): 1,
    ('core_py/registry_api.py', 'organ.claim_verify'): 1,
    ('core_py/registry_api.py', 'organ.cq_chat_fallback'): 1,
    ('core_py/registry_api.py', 'organ.grounded.engine'): 1,
    ('core_py/registry_api.py', 'organ.web_research'): 2,
    ('core_py/shared.py', 'organ.grounding'): 1,
    ('core_py/summarize_cmd.py', 'organ.summarize'): 7,
    ('core_py/window_profiles.py', 'organ.window_profiles'): 1,
    ('tool_system/_mcp_client/host.py', 'organ.semantic_autotrain'): 1,
    ('tool_system/api_cq.py', 'organ.cq_core_backend'): 1,
    ('tool_system/api_cq.py', 'organ.non_generative_pipeline'): 1,
    ('tool_system/api_cq.py', 'organ.ocr_self_train'): 2,
    ('tool_system/api_cq.py', 'organ.pointer_copy_runtime'): 1,
    ('tool_system/api_cq.py', 'organ.visual_organ'): 2,
    ('tool_system/api_get.py', 'organ.pointer_copy_runtime'): 1,
    ('tool_system/api_get.py', 'organ.visual_organ'): 1,
    ('tool_system/api_graph_business.py', 'organ.internal'): 1,
    ('tool_system/api_graph_math.py', 'organ.internal'): 1,
    ('tool_system/api_graph_memory.py', 'organ.internal.fact_recall'): 1,
    ('tool_system/api_graph_planner.py', 'organ.internal'): 1,
    ('tool_system/api_graph_planner.py', 'organ.internal.next_step'): 2,
    ('tool_system/api_graph_reason.py', 'organ.internal'): 1,
    ('tool_system/api_graph_schedule.py', 'organ.internal'): 1,
    ('tool_system/api_mcp_turn.py', 'organ.turn_intent'): 1,
    ('tool_system/api_memory_review.py', 'organ.internal.memory_review'): 1,
    ('tool_system/api_runtime.py', 'organ.grounded.choose'): 1,
    ('tool_system/api_runtime.py', 'organ.grounded.concept'): 1,
    ('tool_system/api_turn.py', 'organ.turn_intent'): 1,
    ('tool_system/api_turn.py', 'organ.visual_organ'): 2,
    ('tool_system/bfcl_arguments.py', 'organ.function_call_head'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.actionability_head'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.call_binder'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.clause_scope_head'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.clause_tagger'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.conversation_head'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.dialogue_state'): 5,
    ('tool_system/bfcl_mt_agent.py', 'organ.method_choice_head'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_case_memory'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_controller'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_dialogue'): 6,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_dry_run'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_embed_rank'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_goal'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_method_rank'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_order_format'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_pending'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_plan'): 5,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_plan_score'): 3,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_reranker'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_retrieval_rank'): 6,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_schema_world'): 4,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_state'): 2,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_turn_retrieval'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_values'): 1,
    ('tool_system/bfcl_mt_agent.py', 'organ.mt_verified_decode'): 2,
    ('tool_system/bfcl_mt_files.py', 'organ.reference_source_head'): 1,
    ('tool_system/bfcl_official.py', 'organ.head_registry'): 1,
    ('tool_system/bfcl_official.py', 'organ.value_completion'): 2,
    ('tool_system/bfcl_shortlist.py', 'organ.function_call_head'): 1,
    ('tool_system/bfcl_step_adapter.py', 'organ.consumer'): 1,
    ('tool_system/bfcl_support.py', 'organ.consumer'): 1,
    ('tool_system/bfcl_support.py', 'organ.relevance_gate'): 1,
    ('tool_system/bfcl_toolset.py', 'organ.toolset_select'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.consumer'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.consumer.fact_payload'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.consumer.memory_answer'): 2,
    ('tool_system/bfcl_v4_official.py', 'organ.head_registry'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.web_cache'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.web_ircot'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.web_reasoning'): 1,
    ('tool_system/bfcl_v4_official.py', 'organ.web_research'): 1,
    ('tool_system/calibration_report.py', 'organ.calibration'): 1,
    ('tool_system/calibration_report.py', 'organ.semantic_route'): 2,
    ('tool_system/dense_route.py', 'organ.dense_route'): 1,
    ('tool_system/grammar.py', 'organ.grammar'): 1,
    ('tool_system/harness_status.py', 'organ.consumer'): 2,
    ('tool_system/longmemeval_run.py', 'organ.consumer.ingest'): 1,
    ('tool_system/mcp_plan.py', 'organ.consumer'): 1,
    ('tool_system/mermaid_eval.py', 'organ.consumer'): 1,
    ('tool_system/method_select_eval.py', 'organ.function_call_head'): 2,
    ('tool_system/method_select_eval.py', 'organ.method_select'): 1,
    ('tool_system/model_api.py', 'organ.consumer'): 1,
    ('tool_system/mt_default_agent.py', 'organ.dialogue_state'): 1,
    ('tool_system/mt_default_agent.py', 'organ.mt_arg_bind'): 3,
    ('tool_system/mt_default_agent.py', 'organ.mt_dialogue'): 2,
    ('tool_system/mt_default_agent.py', 'organ.mt_file_loop'): 1,
    ('tool_system/mt_default_agent.py', 'organ.mt_mode_pipeline'): 1,
    ('tool_system/mt_default_agent.py', 'organ.mt_pipeline'): 2,
    ('tool_system/mt_default_agent.py', 'organ.mt_plan'): 4,
    ('tool_system/mt_default_agent.py', 'organ.mt_probe'): 2,
    ('tool_system/mt_default_agent.py', 'organ.mt_schema_resolver'): 1,
    ('tool_system/mt_default_agent.py', 'organ.mt_value_inventory'): 1,
    ('tool_system/pointer.py', 'organ.pointer'): 1,
    ('tool_system/rebar_cli.py', 'organ.image_organ'): 1,
    ('tool_system/rebar_subagent_check.py', 'organ.research_plan'): 1,
    ('tool_system/rebar_subagent_worker.py', 'organ.research_plan'): 1,
    ('tool_system/rebar_subagents.py', 'organ.research_plan'): 1,
    ('tool_system/rebar_subagents.py', 'organ.subagent_plan'): 1,
    ('tool_system/rebar_subagents.py', 'organ.subagent_route'): 1,
    ('tool_system/repo_agent.py', 'organ.turn_intent'): 2,
    ('tool_system/spanselect.py', 'organ.spanselect'): 1,
})

def _serving_files():
    for base in ROOTS:
        for path in sorted((ROOT / base).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("tool_system/loop_moves/"):
                continue
            if rel.startswith("tool_system/fixtures/") or rel.startswith("core_py/fixtures/"):
                continue
            if rel.endswith("_test.py"):
                continue
            yield path, rel


def _organ_imports(path: Path, rel: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "organ" or name.startswith("organ."):
                    yield rel, name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "organ":
                for alias in node.names:
                    if alias.name == "graph" or alias.name.startswith("graph."):
                        continue
                    yield rel, "organ." + alias.name, node.lineno
            elif module.startswith("organ."):
                yield rel, module, node.lineno


def _violations():
    found = Counter()
    locations = {}
    for path, rel in _serving_files():
        for rel, module, line in _organ_imports(path, rel):
            if module == "organ.graph" or module.startswith("organ.graph."):
                continue
            found[(rel, module)] += 1
            locations.setdefault((rel, module), line)
    return found, locations


def test_no_new_organ_imports_outside_loop():
    found, locations = _violations()
    new = found - KNOWN
    removed = KNOWN - found
    details = []
    if new:
        details.append("new organ imports outside loop_moves:")
        details.extend(
            f"  {rel}:{locations[(rel, module)]}: {module} ({count})"
            for (rel, module), count in sorted(new.items())
        )
    if removed:
        details.append("known violations removed; shrink KNOWN:")
        details.extend(
            f"  {rel}: {module} ({count})"
            for (rel, module), count in sorted(removed.items())
        )
    assert not new and not removed, "\n".join(details)
