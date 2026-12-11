"""Observation features shared by the simulator and the real browser game.

The C simulator computes the very same numbers in ``features_from_raw``
(dino_sim.c); ``tests/test_parity.py`` checks the two agree bit for bit, so a
policy trained in the simulator sees identical inputs in Chrome.
"""
from __future__ import annotations

import numpy as np

N_FEATURES = 18
N_ACTIONS = 3
ACTIONS = ("run", "jump", "duck")
OBSTACLE_TYPES = {"cactusSmall": 0, "cactusLarge": 1, "pterodactyl": 2}

T_WIDTH = 44.0
T_GROUND_Y = 93.0


def state_to_array(state: dict) -> np.ndarray:
    """Flatten a browser state dict into the raw layout used by the C sim."""
    t = state["trex"]
    obs = [o for o in state["obstacles"] if o["type"] in OBSTACLE_TYPES]
    raw = [t["x"], t["y"], t["jumpVelocity"], float(t["jumping"]), float(t["ducking"]),
           float(t["speedDrop"]), state["speed"], state["distance"], state["runningTime"],
           float(state["crashed"]), float(len(obs))]
    for o in obs:
        raw += [OBSTACLE_TYPES[o["type"]], o["x"], o["y"], o["width"], o["height"], o["speedOffset"]]
    return np.asarray(raw, dtype=np.float64)


def features_from_raw(s: np.ndarray) -> np.ndarray:
    tx, ty, jv, speed = s[0], s[1], s[2], s[6]
    n_obs = int(s[10])
    upcoming = []
    for i in range(n_obs):
        o = s[11 + 6 * i: 17 + 6 * i]
        if o[1] + o[3] > tx:
            upcoming.append(o)
            if len(upcoming) == 2:
                break
    f = np.zeros(N_FEATURES)
    for j in range(2):
        if j >= len(upcoming):
            f[6 * j: 6 * j + 6] = (1.0, 0.0, 0.0, 0.0, 0.0, 2.0)
            continue
        o = upcoming[j]
        s_eff = max(speed + o[5], 1.0)
        f[6 * j + 0] = (o[1] - tx) / 600.0
        f[6 * j + 1] = o[2] / 150.0
        f[6 * j + 2] = o[3] / 75.0
        f[6 * j + 3] = o[4] / 50.0
        f[6 * j + 4] = 1.0 if o[0] == 2 else 0.0
        f[6 * j + 5] = min(max((o[1] - (tx + T_WIDTH)) / s_eff / 60.0, -1.0), 2.0)
    f[12] = speed / 13.0
    f[13] = (T_GROUND_Y - ty) / 100.0
    f[14] = jv / 10.0
    f[15], f[16], f[17] = s[3], s[4], s[5]
    return f


def features(state: dict) -> np.ndarray:
    """Feature vector for a browser state dict (as returned by DinoBrowser)."""
    return features_from_raw(state_to_array(state))
