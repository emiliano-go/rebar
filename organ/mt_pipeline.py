"""Inference wrapper for the trained multi-tool pipeline NN."""
from __future__ import annotations

import json
import os
import threading

DEFAULT_PIPELINE_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "mt_pipeline", "mt_pipeline.pt")

_LOCK = threading.Lock()
_SINGLETON = None


class PipelineOrgan:
    def __init__(self, ckpt: str | None = None, device: str | None = None):
        self.ckpt = ckpt or os.environ.get(
            "REBAR_MT_PIPELINE_CKPT", DEFAULT_PIPELINE_CKPT)
        self.device_name = device or os.environ.get(
            "REBAR_MT_PIPELINE_DEVICE",
            "cuda" if _cuda() else "cpu")
        self._model = None

    def available(self) -> bool:
        return bool(self.ckpt) and os.path.isfile(self.ckpt)

    def _get(self):
        if self._model is None:
            import torch
            from model.pipeline_planner import PipelineConfig, PipelinePlanner
            data = torch.load(self.ckpt, map_location=self.device_name)
            cfg = PipelineConfig(**dict(data.get("config") or {}))
            model = PipelinePlanner(cfg).to(self.device_name)
            model.load_state_dict(data["state_dict"], strict=True)
            model.eval()
            self._model = model
        return self._model

    def plan(self, query: str, specs: dict) -> dict:
        """Return `{calls: [tool names], deps: [[earlier indices]]}`."""
        if not self.available() or not specs:
            return {}
        try:
            model = self._get()
            top_k = model.cfg.max_tools
            candidate_all = os.environ.get(
                "REBAR_MT_CANDIDATE_ALL", "0").strip() == "1"
            if os.environ.get("REBAR_MT_CANDIDATE", "0") in ("1", "e5"):
                from organ.mt_candidate import score_all
                scores = score_all(query, specs)
                if candidate_all:
                    top_k = len(specs)
                    model.cfg.max_tools = max(int(model.cfg.max_tools), top_k)
                names = sorted(scores, key=lambda n: (-scores[n], n))[:top_k]
                chosen = {n: specs[n] for n in names}
            elif os.environ.get("REBAR_MT_RERANKER", "") == "1":
                from organ.mt_reranker import rerank
                chosen = rerank(query, specs, top_k=top_k)
            else:
                from organ.mt_retrieval import retrieve_specs
                chosen = retrieve_specs(query, specs, top_k=top_k)
            offered = list(chosen.values())
            if os.environ.get("REBAR_MT_RETRIEVAL_ONLY", "0") == "1":
                return {"calls": list(chosen.keys())[:1], "deps": [[]]}
            row = {"query": str(query or ""), "functions": offered}
            pred = model.sample_plans(
                [row], device=model.device if hasattr(model, "device")
                else self.device_name, sample=False, group=1)[0]
            return {"calls": list(pred["calls"]), "deps": list(pred["deps"])}
        except Exception:
            if os.environ.get("REBAR_MT_PIPELINE_DEBUG", "0") == "1":
                import traceback
                traceback.print_exc()
            return {}


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def get_mt_pipeline() -> PipelineOrgan:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = PipelineOrgan()
    return _SINGLETON


def reset_mt_pipeline() -> None:
    global _SINGLETON
    with _LOCK:
        _SINGLETON = None
