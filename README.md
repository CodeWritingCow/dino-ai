# Dino AI: a trained agent for Chrome's Dino game

This project trains a small neural network to play the Chrome offline Dino game (`chrome://dino`). It also includes a Python wrapper that drives the real game through JavaScript, so the agent plays actual Chrome, not a copy.

**Results.** Tested on Chrome 158, the pretrained agent survives on all but a handful of random levels:

| Test | Levels | Length | Result |
|---|---|---|---|
| Simulator stress test | 1,000 random levels | 300,000 frames (about 83 min) | 999 survived to the cap, median score **96,895** |
| Real Chrome, lockstep mode | 3 games | 36,000 frames (10 min) | 3/3 reached the cap with no crash, score **11,088** each |
| Real Chrome, autopilot mode | 1 game | 3 min real time | no crash, ran at top speed (13) from 60 s onward |

`dino_ai_demo.mp4` shows the first 2 minutes and 20 seconds of one real-Chrome run, through night mode and up to top speed.

## How it works

```
 ┌───────────────────────────┐        train (C, ~6M frames/s)      ┌──────────────────────┐
 │ dino_sim.c                │ ◄────────────────────────────────── │ train.py (GA / ES)   │
 │ frame-exact copy of the   │                                      │ evolves a 18-16-3 MLP│
 │ game's physics, spawning  │                                      └──────────┬───────────┘
 │ and collision rules       │                                                 │ models/dino_agent.npz
 └───────────────────────────┘                                                 ▼
 ┌───────────────────────────┐   Playwright    ┌───────────────────────────────────────────┐
 │ dinoai/browser.py         │ ──────────────► │ chrome://dino  +  bridge.js                │
 │ DinoBrowser (gym-style)   │ ◄────────────── │ virtual clock, reads Runner state,         │
 └───────────────────────────┘   state/actions │ calls the game's own Trex methods          │
                                               └───────────────────────────────────────────┘
```

1. **JavaScript bridge (`dinoai/bridge.js`).** The bridge is injected into `chrome://dino`. It reads the live game object (`Runner.getInstance()`): the dino, its speed and the obstacles. It acts through the game's own methods (`startJump`, `setDuck`, `setSpeedDrop`), the same calls a Space or Down key press makes. It also swaps `performance.now` and `requestAnimationFrame` for a virtual clock, so Python can step the unmodified game exactly one 60 FPS frame at a time. That makes runs deterministic, with no lag, and faster than real time when headless.
2. **Simulator (`dinoai/dino_sim.c`).** The simulator is a line-by-line port of the game's update code, taken from Chrome's own source: jump physics, obstacle types, gaps, spawning rules, pterodactyl speed offsets and the two-level collision boxes. `tests/test_parity.py` loads Chrome's state into the simulator on every frame of real play and checks that the next state matches exactly. On 9,000+ frames of play with the agent there were **0 mismatches**.
3. **Training (`train.py`).** Training uses neuroevolution, not gradient-based reinforcement learning: a genetic algorithm evolves the weights of an MLP with 18 inputs (distance and time-to-contact for the next two obstacles, their size and height, the dino's height, velocity and speed), 16 hidden units and 3 outputs (run, jump, duck/fast-drop). Episodes start short and get longer as the population improves. Training takes about 2 minutes on 2 CPU cores. (Plain evolution strategies got stuck in a "jump constantly" local optimum around score 60, so the GA is the default; ES is kept for fine-tuning.) See [Training details](#training-details).

## Setup

```bash
pip install -r requirements.txt
playwright install chromium          # or use your installed Chrome with --channel chrome
```

Or with [uv](https://docs.astral.sh/uv/), which creates a virtual environment for you:

```bash
uv venv
uv pip install -r requirements.txt
uv run playwright install chromium
uv run python play.py                # prefix any command below with `uv run`
```

To run the tests, also install `pytest` (`pip install pytest` or `uv pip install pytest`).

To train you need a C compiler (`gcc` or `clang`; on macOS run `xcode-select --install`). The simulator compiles itself the first time you use it. To play with the pretrained model you only need Playwright.

## Watch it play

```bash
python play.py                         # opens Chrome, the agent plays in real time (Ctrl+C to stop)
python play.py --channel chrome        # use your installed Google Chrome
python play.py --mode lockstep         # Python drives every frame, paced at 60 FPS
python play.py --headless --mode lockstep --fps 0 --games 5 --max-frames 36000   # benchmark
python play.py --record demo.mp4 --max-frames 8400                             # video (needs `pip install imageio-ffmpeg` or ffmpeg on PATH)
```

## Use the wrapper in your own code

```python
from dinoai import DinoBrowser, DinoSim, MLPPolicy

env = DinoBrowser(headless=False, fps=60)   # real Chrome; DinoSim() has the same API
obs = env.reset()                           # 18-feature numpy vector
done = False
while not done:
    action = 1 if 0 < obs[5] < 0.2 else 0   # 0=run 1=jump 2=duck; obs[5] = seconds to contact
    obs, reward, done, info = env.step(action)
print(info["score"])

env.get_state()            # raw dict: trex x/y/velocity, speed, score, obstacles…
env.frame_jpeg()           # current frame as JPEG bytes
env.autopilot(MLPPolicy.load("models/dino_agent.npz"))   # run a policy inside the page
env.close()
```

That hand-written rule scores about 5,000. The trained agent survives the whole run.

## Train your own

```bash
python train.py                                    # GA, writes models/dino_agent.npz
python train.py --max-frames 120000                # settings used for the shipped models/dino_agent.npz
python train.py --max-frames 120000 --val-seeds 128 --out models/my_agent.npz
python train.py --algo es --init models/dino_agent.npz   # fine-tune with evolution strategies
python play.py --model models/my_agent.npz
```

## Training details

The agent is an MLP with 18 inputs, 16 tanh hidden units and 3 outputs (run, jump, duck/fast-drop), 355 weights in all. On each frame it takes the action with the highest output. Training evolves these weights directly in the C simulator, with no backpropagation.

**Genetic algorithm (default, `--algo ga`).** Each generation:

1. Every candidate in the population plays the same set of random levels. `evaluate_population` runs these games in C, in parallel with OpenMP.
2. Fitness is the mean in-game score, plus a tiny bonus for frames survived to break ties.
3. The best candidates (the elite) are copied unchanged into the next generation.
4. The rest of the next generation are copies of randomly chosen top candidates (the parents), with Gaussian noise added to every weight. There is no crossover.

**Curriculum.** Episodes start short. Whenever more than half of the top candidates survive to the frame cap, the cap doubles, up to `--max-frames`.

**Model selection.** Every 5 generations, the current best candidate plays a fixed set of validation levels, and the best one so far is saved. Training stops early once every validation level survives to the cap.

| Flag | Default | Meaning |
|---|---|---|
| `--pop` | 256 | candidates per generation |
| `--seeds` | 8 | random levels each candidate plays per generation |
| `--elite` | 12 | top candidates copied unchanged |
| `--parents` | 32 | top candidates that produce children |
| `--sigma` | 0.1 | standard deviation of the mutation noise |
| `--start-frames` | 3,000 | first frame cap |
| `--max-frames` | 60,000 | final frame cap |
| `--val-seeds` | 64 | validation levels |
| `--generations` | 300 | maximum generations |

**Evolution strategies (`--algo es`).** This option perturbs one network in paired opposite directions, ranks the results and updates the weights with Adam (`--lr 0.03`) and light weight decay. It works best for fine-tuning a model that already plays well (`--init models/dino_agent.npz`).

**The shipped model.** `models/dino_agent.npz` was trained with `--max-frames 120000` and otherwise default settings. Training stopped at generation 50, after about 133 seconds on 2 CPU cores, once all 64 validation levels survived the full 120,000 frames (score 38,390 each). The training log is in `models/dino_agent.log.json`.

## Tests

```bash
python -m pytest tests/test_sim.py                 # simulator vs recorded Chrome physics, C vs Python
python tests/test_parity.py --model models/dino_agent.npz --frames 9000   # frame-by-frame vs real Chrome
```

## Files

| Path | What it is |
|---|---|
| `dinoai/bridge.js` | JS injected into the game: virtual clock, state, actions, autopilot, frame capture |
| `dinoai/browser.py` | `DinoBrowser`, the Python/Playwright wrapper around the real game |
| `dinoai/dino_sim.c` | C simulator and C policy evaluation |
| `dinoai/sim.py` | ctypes bindings, `DinoSim`, `evaluate_population` |
| `dinoai/features.py` | observation features (mirrored in C and JS) |
| `dinoai/policy.py` | `MLPPolicy` (numpy) and save/load |
| `train.py` / `play.py` | training and playing scripts |
| `models/dino_agent.npz` | pretrained agent (355 parameters) and its training log |

## Notes and limits

- **Chrome version.** The bridge was verified against Chrome 158's game code (`Runner.getInstance()`), and older versions using `Runner.instance_` are also handled. If a future Chrome changes the game's physics, run `tests/test_parity.py` to see whether the simulator still matches.
- **Window size.** The game is 600 px wide only when the window is large enough; short windows shrink it to 552 px, which changes where obstacles spawn. `DinoBrowser` uses a 1000×700 viewport and warns if the width isn't 600.
- **Unsupported modes.** Chrome's accessibility "slow mode" and the seasonal alternate game mode (with collectables) change the rules and aren't modelled.
- **Score display.** The in-game counter shows 5 digits, so it maxes out at 99,999.

## License

MIT. See [LICENSE](LICENSE).
