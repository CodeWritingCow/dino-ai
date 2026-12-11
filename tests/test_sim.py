"""Fast sanity tests for the C simulator (no browser needed):  python -m pytest tests/"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dinoai.features import features_from_raw  # noqa: E402
from dinoai.policy import MLPPolicy  # noqa: E402
from dinoai.sim import DinoSim, evaluate_population  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_jump_trajectory_matches_chrome():
    # y positions recorded from Chrome 158 for a jump started on the first frame
    chrome = [82, 72, 63, 54, 46, 38, 31, 25, 20, 16, 12, 9, 6, 4, 3, 2, 2, 2, 3, 5, 7, 10,
              13, 17, 22, 27, 33, 39, 46, 54, 62, 71, 80, 90, 93]
    s = DinoSim(); s.reset(0)
    ys = []
    for i in range(len(chrome)):
        s.step(1 if i == 0 else 0)
        ys.append(s.raw_state()[1])
    assert ys == chrome


def test_python_and_c_features_agree():
    s = DinoSim(); s.reset(3)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        assert np.array_equal(features_from_raw(s.raw_state()), s.observation())
        _, _, done, _ = s.step(int(rng.choice(3, p=[0.9, 0.07, 0.03])))
        if done:
            s.reset()


def test_c_and_numpy_policy_agree():
    p = MLPPolicy.load(ROOT / "models" / "dino_agent.npz")
    s = DinoSim(); obs = s.reset(11)
    actions = []
    for _ in range(4000):
        a = p.act(obs); actions.append(a)
        obs, _, done, _ = s.step(a)
        assert not done
    sc, _ = evaluate_population(p.params, p.h1, p.h2, [11], 4000)
    assert sc[0, 0] == s.score


def test_pretrained_agent_is_strong():
    p = MLPPolicy.load(ROOT / "models" / "dino_agent.npz")
    sc, fr = evaluate_population(p.params, p.h1, p.h2, np.arange(100, 132), 30000)
    assert (fr >= 30000).mean() >= 0.95
