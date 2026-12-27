"""Composed planner: router NN dispatches to specialized pipeline expert NNs.

Hard, turn-level routing with a confidence gate and fallback to the general
pipeline expert.  Experts are ordinary PipelineOrgan checkpoints; the router is
a small ModernBERT classification head trained on open/ecosystem data.
"""
from __future__ import annotations

import os
import threading

from organ.mt_pipeline import PipelineOrgan
from organ.mt_router import route, route_tool

DEFAULT_EXPERTS = {
    "general": "models/mt_pipeline/mt_pipeline_v9.pt",
    "filesystem": "models/mt_pipeline/mt_pipeline_fs.pt",
    "trading": "models/mt_pipeline/mt_pipeline_trading.pt",
    "messaging": "models/mt_pipeline/mt_pipeline_messaging.pt",
    "travel": "models/mt_pipeline/mt_pipeline_travel.pt",
}
_LOCK = threading.Lock()
_SINGLETON = None


class ComposedPlanner:
    def __init__(self, experts=None, threshold=0.55):
        overrides = {
            k: os.environ.get("REBAR_MT_EXPERT_" + k.upper())
            for k in DEFAULT_EXPERTS}
        self.experts = {}
        paths = dict(DEFAULT_EXPERTS)
        paths.update({k: v for k, v in (experts or {}).items() if v})
        for name, path in paths.items():
            path = overrides.get(name) or path
            organ = PipelineOrgan(ckpt=path)
            if organ.available():
                self.experts[name] = organ
        self.threshold = float(os.environ.get(
            "REBAR_MT_ROUTER_THRESHOLD", threshold))

    def plan(self, query: str, specs: dict) -> dict:
        cls, conf, probs = route(query)
        name = cls if (cls in self.experts and conf >= self.threshold) else "general"
        if name not in self.experts:
            name = "general"
        organ = self.experts.get(name)
        if organ is None:
            return {}
        offered_specs = specs
        if name != "general" and os.environ.get(
                "REBAR_MT_TOOL_ROUTER", "1") != "0":
            filtered = {}
            for tname, tspec in (specs or {}).items():
                if route_tool(tname, tspec)[0] == name:
                    filtered[tname] = tspec
            if len(filtered) >= 1:
                offered_specs = filtered
        graph = organ.plan(query, offered_specs)
        graph = dict(graph or {})
        graph["route"] = {"class": cls, "confidence": float(conf),
                          "expert": name}
        return graph


def get_composed_planner() -> ComposedPlanner:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = ComposedPlanner()
    return _SINGLETON


def reset_composed_planner() -> None:
    global _SINGLETON
    with _LOCK:
        _SINGLETON = None
