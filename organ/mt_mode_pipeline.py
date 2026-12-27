"""Mode-routed pipeline: single-call expert vs general multi-call expert."""
from __future__ import annotations

import os
import threading

from organ.mt_mode import route_mode
from organ.mt_pipeline import PipelineOrgan

_LOCK = threading.Lock()
_SINGLETON = None


class ModePipelineOrgan:
    def __init__(self):
        self.single = PipelineOrgan(
            ckpt=os.environ.get("REBAR_MT_SINGLE_EXPERT",
                                "models/mt_pipeline/mt_pipeline_single.pt"))
        self.multi = PipelineOrgan(
            ckpt=os.environ.get("REBAR_MT_PIPELINE_CKPT",
                                "models/mt_pipeline/mt_pipeline_v10.pt"))

    def available(self):
        return self.single.available() or self.multi.available()

    def plan(self, query, specs):
        mode, conf = route_mode(query)
        organ = self.single if (mode == 0 and self.single.available()) else self.multi
        if not organ.available():
            organ = self.single if self.single.available() else self.multi
        graph = dict(organ.plan(query, specs) or {})
        graph["mode"] = 0 if organ is self.single else 1
        graph["mode_confidence"] = float(conf)
        return graph


def get_mode_pipeline() -> ModePipelineOrgan:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = ModePipelineOrgan()
    return _SINGLETON


def reset_mode_pipeline():
    global _SINGLETON
    with _LOCK:
        _SINGLETON = None
