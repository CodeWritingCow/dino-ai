"""Check the C simulator against the real Chrome Dino game, frame by frame.

For every frame of real play in Chrome we:
  1. load the browser's exact state into the C simulator,
  2. check C features == Python features of the browser state,
  3. step both with the same action and compare the resulting states
     (dino physics, speed, distance, obstacle motion, spawning, collisions).

Usage:  python tests/test_parity.py [--model models/dino_agent.npz] [--frames 6000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dinoai.browser import DinoBrowser  # noqa: E402
from dinoai.features import features  # noqa: E402
from dinoai.policy import MLPPolicy  # noqa: E402
from dinoai.sim import DinoSim  # noqa: E402


def heuristic(f: np.ndarray) -> int:
    tti, is_ptero, y = f[5], f[4], f[1] * 150
    in_air = f[15] > 0
    if is_ptero and y <= 50:
        return 0
    if is_ptero and y == 75 and 0 < tti < 0.35:
        return 2
    if not in_air and 0 < tti < 0.22:
        return 1
    if in_air and f[0] * 600 < -20 and f[14] > 0:
        return 2
    return 0


def compare(a: dict, b: dict) -> list[str]:
    errs = []
    for k in ("x", "y", "jumpVelocity", "jumping", "ducking", "speedDrop"):
        if not np.isclose(float(a["trex"][k]), float(b["trex"][k]), rtol=0, atol=1e-9):
            errs.append(f"trex.{k}: browser={a['trex'][k]} sim={b['trex'][k]}")
    for k in ("speed", "distance", "runningTime", "crashed"):
        if not np.isclose(float(a[k]), float(b[k]), rtol=0, atol=1e-9):
            errs.append(f"{k}: browser={a[k]} sim={b[k]}")
    if len(a["obstacles"]) != len(b["obstacles"]):
        errs.append(f"n_obstacles: browser={len(a['obstacles'])} sim={len(b['obstacles'])}")
    return errs


def sim_state(sim: DinoSim) -> dict:
    r = sim.raw_state()
    n = int(r[10])
    return {"trex": dict(x=r[0], y=r[1], jumpVelocity=r[2], jumping=r[3], ducking=r[4], speedDrop=r[5]),
            "speed": r[6], "distance": r[7], "runningTime": r[8], "crashed": r[9],
            "obstacles": [dict(type=int(r[11 + 6 * i]), x=r[12 + 6 * i]) for i in range(n)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--chrome", default=None, help="path to chrome executable")
    args = ap.parse_args()

    policy = MLPPolicy.load(args.model) if args.model else None
    act = (lambda f: policy.act(f)) if policy else heuristic
    b = DinoBrowser(headless=True, executable_path=args.chrome)
    sim = DinoSim()
    total = feat_err = 0
    mismatches = []
    crashes = []
    b.reset()
    st = b.state
    while total < args.frames:
        f_py = features(st)
        sim.load_browser_state(st)
        f_c = sim.observation()
        if not np.allclose(f_py, f_c, rtol=0, atol=1e-12):
            feat_err += 1
        a = act(f_py)
        _, _, done, info = b.step(a)
        sim.step(a)
        nb, ns = info["state"], sim_state(sim)
        errs = compare(nb, ns)
        # Obstacles that already existed must have moved identically. A freshly
        # spawned one starts at x = width + typeWidth (>= 617); its random type
        # legitimately differs between Chrome's Math.random and the sim's RNG.
        for ob, os_ in zip(nb["obstacles"], ns["obstacles"]):
            if ob["x"] < nb["width"] and not np.isclose(ob["x"], os_["x"]):
                errs.append(f"obstacle x: browser={ob['x']} sim={os_['x']}")
        if errs:
            mismatches.append((total, a, errs))
        total += 1
        st = nb
        if done:
            crashes.append((st["score"], round(st["speed"], 2)))
            b.reset()
            st = b.state
    b.close()
    print(f"frames checked:          {total}")
    print(f"feature mismatches:      {feat_err}")
    print(f"transition mismatches:   {len(mismatches)}")
    print(f"episodes ended (score, speed): {crashes}")
    for m in mismatches[:15]:
        print("  frame", m[0], "action", m[1], m[2])
    sys.exit(1 if (feat_err or mismatches) else 0)


if __name__ == "__main__":
    main()
