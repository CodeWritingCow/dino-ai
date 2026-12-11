"""Train a Dino-playing MLP by neuroevolution in the fast C simulator.

Two optimisers:
  --algo ga  (default) genetic algorithm: elitism + truncation selection +
             Gaussian mutation. Robust to the flat "die at the first cactus"
             plateau that random networks start on.
  --algo es  OpenAI-style ES: antithetic perturbations, rank-shaped fitness,
             Adam. Good for fine-tuning a policy that already works
             (--init models/dino_agent.npz).
Fitness = mean in-game score over a batch of random levels (common to the
whole population each generation). The episode cap grows as the agent improves
(curriculum), and the best policy on a fixed validation set is saved.

    python train.py                       # ~10-20 min on 2 cores
    python train.py --generations 400 --hidden 24 --out models/my_agent.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dinoai.features import N_FEATURES
from dinoai.policy import MLPPolicy, n_params
from dinoai.sim import evaluate_population


class Adam:
    def __init__(self, dim, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = np.zeros(dim), np.zeros(dim), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return self.lr * mh / (np.sqrt(vh) + self.eps)


def centered_ranks(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


def init_params(h1, h2, rng):
    """Xavier-style init in the same flat layout as MLPPolicy / dino_sim.c."""
    parts = []
    dims = [N_FEATURES, h1] + ([h2] if h2 else []) + [3]
    for a, b in zip(dims[:-1], dims[1:]):
        parts += [rng.normal(0, 1 / np.sqrt(a), a * b), np.zeros(b)]
    # Start from "just keep running": otherwise ES tends to settle in the
    # "jump all the time" local optimum (score ~60) and never learns timing.
    parts[-1] = np.array([1.0, 0.0, 0.0])
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ga", "es"], default="ga")
    ap.add_argument("--elite", type=int, default=12, help="GA: top candidates kept unchanged")
    ap.add_argument("--parents", type=int, default=32, help="GA: top candidates allowed to reproduce")
    ap.add_argument("--init", default=None, help="start from a saved policy (.npz)")
    ap.add_argument("--hidden", type=int, default=16, help="units in hidden layer 1")
    ap.add_argument("--hidden2", type=int, default=0, help="units in hidden layer 2 (0 = none)")
    ap.add_argument("--pop", type=int, default=256, help="population size (even)")
    ap.add_argument("--seeds", type=int, default=8, help="random levels per candidate per generation")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--start-frames", type=int, default=3000, help="initial episode cap")
    ap.add_argument("--max-frames", type=int, default=60000, help="final episode cap (60k frames ~ score 19k)")
    ap.add_argument("--val-seeds", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/dino_agent.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    h1, h2 = args.hidden, args.hidden2
    D = n_params(h1, h2)
    if args.init:
        p0 = MLPPolicy.load(args.init)
        h1, h2, D = p0.h1, p0.h2, p0.params.size
        theta = p0.params.copy()
    else:
        theta = init_params(h1, h2, rng)
    opt = Adam(D, args.lr)
    # GA population: start from many independent random networks
    popu = np.stack([theta] + [init_params(h1, h2, rng) if not args.init
                               else theta + args.sigma * rng.standard_normal(D)
                               for _ in range(args.pop - 1)])
    half = args.pop // 2
    cap = args.start_frames
    val_seeds = np.arange(10_000_000, 10_000_000 + args.val_seeds)
    best_val, best_theta = -1.0, theta.copy()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    log = []
    print(f"[{args.algo}] MLP {N_FEATURES}-{h1}{'-' + str(h2) if h2 else ''}-3, {D} params, pop {args.pop} x {args.seeds} levels")
    t0 = time.time()

    for gen in range(1, args.generations + 1):
        seeds = rng.integers(0, 2**62, args.seeds, dtype=np.uint64)
        if args.algo == "es":
            eps = rng.standard_normal((half, D))
            cands = np.concatenate([theta + args.sigma * eps, theta - args.sigma * eps])
            scores, frames = evaluate_population(cands, h1, h2, seeds, cap)
            fit = scores.mean(1)
            w = centered_ranks(fit)
            grad = ((w[:half] - w[half:]) @ eps) / (args.pop * args.sigma)
            theta = theta + opt.step(grad - 0.005 * theta)   # ascent + light weight decay
        else:
            scores, frames = evaluate_population(popu, h1, h2, seeds, cap)
            fit = scores.mean(1) + 1e-3 * frames.mean(1) / cap  # tie-break on survival time
            order = np.argsort(-fit)
            theta = popu[order[0]].copy()                       # current champion
            elite = popu[order[:args.elite]]
            parents = popu[order[:args.parents]]
            kids = parents[rng.integers(0, args.parents, args.pop - args.elite)]
            kids = kids + args.sigma * rng.standard_normal(kids.shape)
            popu = np.concatenate([elite, kids])

        # curriculum: once the best candidates routinely reach the cap, double it
        top = np.argsort(-scores.mean(1))[:max(args.parents, args.pop // 8)]
        survived = (frames[top] >= cap).mean()
        if survived > 0.5 and cap < args.max_frames:
            cap = min(cap * 2, args.max_frames)

        if gen % 5 == 0 or gen == args.generations:
            vs, vf = evaluate_population(theta, h1, h2, val_seeds, args.max_frames)
            val = vs.mean()
            if val > best_val:
                best_val, best_theta = val, theta.copy()
                MLPPolicy(best_theta, h1, h2).save(out, val_mean=float(val), generation=gen)
            log.append(dict(gen=gen, cap=cap, pop_mean=float(fit.mean()), pop_max=float(fit.max()),
                            val_mean=float(val), val_median=float(np.median(vs)),
                            val_min=float(vs.min()), val_full=float((vf >= args.max_frames).mean()),
                            secs=round(time.time() - t0, 1)))
            print(f"gen {gen:4d} | cap {cap:6d} | pop mean {fit.mean():8.1f} max {fit.max():8.1f} | "
                  f"val mean {val:8.1f} median {np.median(vs):8.1f} min {vs.min():7.0f} "
                  f"perfect {100 * (vf >= args.max_frames).mean():5.1f}% | {time.time() - t0:6.0f}s",
                  flush=True)
            if (vf >= args.max_frames).all():
                print("All validation levels survived to the cap - done.")
                break

    out.with_suffix(".log.json").write_text(json.dumps(log, indent=1))
    print(f"best validation mean score {best_val:.1f} -> {out}")


if __name__ == "__main__":
    main()
