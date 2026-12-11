"""Tiny MLP policy (features -> tanh hidden layers -> 3 action scores)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import N_ACTIONS, N_FEATURES


def n_params(h1: int, h2: int = 0) -> int:
    n = h1 * N_FEATURES + h1
    if h2 > 0:
        n += h2 * h1 + h2
    last = h2 if h2 > 0 else h1
    return n + N_ACTIONS * last + N_ACTIONS


class MLPPolicy:
    """Parameter layout matches ``mlp_act`` in dino_sim.c exactly."""

    def __init__(self, params: np.ndarray, h1: int = 16, h2: int = 0):
        params = np.asarray(params, dtype=np.float64)
        assert params.size == n_params(h1, h2), (params.size, n_params(h1, h2))
        self.params, self.h1, self.h2 = params, h1, h2
        p, F = 0, N_FEATURES
        self.W1 = params[p:p + h1 * F].reshape(h1, F); p += h1 * F
        self.b1 = params[p:p + h1]; p += h1
        self.layers = [(self.W1, self.b1)]
        last = h1
        if h2 > 0:
            W2 = params[p:p + h2 * h1].reshape(h2, h1); p += h2 * h1
            b2 = params[p:p + h2]; p += h2
            self.layers.append((W2, b2))
            last = h2
        self.Wo = params[p:p + N_ACTIONS * last].reshape(N_ACTIONS, last); p += N_ACTIONS * last
        self.bo = params[p:p + N_ACTIONS]

    def scores(self, x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        for W, b in self.layers:
            a = np.tanh(W @ a + b)
        return self.Wo @ a + self.bo

    def act(self, x: np.ndarray) -> int:
        return int(np.argmax(self.scores(x)))

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path, **meta) -> None:
        np.savez(path, params=self.params, h1=self.h1, h2=self.h2,
                 meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "MLPPolicy":
        d = np.load(path)
        return cls(d["params"], int(d["h1"]), int(d["h2"]))

    def to_js(self) -> dict:
        """Weights as plain lists, for running the policy inside the page."""
        return {"layers": [{"W": W.tolist(), "b": b.tolist()} for W, b in self.layers],
                "Wo": self.Wo.tolist(), "bo": self.bo.tolist()}
