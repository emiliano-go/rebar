"""Phase 5.4: a night may not be promoted unless it improves, and a bad night must roll back."""
import copy, hashlib
import torch


class SleepGate:
    def __init__(self, model, bank, key="expertbank"):
        self.model, self.bank, self.key = model, bank, key
        self.best = self._snapshot()
        self.best_score = None
        self.history = []

    def _snapshot(self):
        return {k: v.detach().clone() for k, v in self.bank.state_dict().items()}

    def _restore(self, snap):
        self.bank.load_state_dict({k: v.clone() for k, v in snap.items()})

    def score(self, fn):
        return float(fn())

    def night(self, run, evaluate):
        """run() trains, evaluate() returns a scalar (higher is better).

        The FIRST night only establishes the baseline and is not "promoted" — otherwise a
        first night that made things worse would be recorded as an improvement.
        """
        self._restore(self.best)
        run()
        s = self.score(evaluate)
        if self.best_score is None:
            self.best_score = s
            self.best = self._snapshot()
            self.history.append({"score": s, "promoted": False, "baseline": True})
            return False, s
        promoted = s > self.best_score
        if promoted:
            self.best, self.best_score = self._snapshot(), s
        else:
            self._restore(self.best)          # a bad night cannot survive
        self.history.append({"score": s, "promoted": promoted})
        return promoted, s

    def rollback(self):
        self._restore(self.best)
        return self.best_score
