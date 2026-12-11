# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A small MLP (18 inputs → 16 hidden → 3 actions: run/jump/duck) evolved to play Chrome's offline Dino game. Training happens in a frame-exact C port of the game's physics; play happens in real Chrome (`chrome://dino`) driven from Python via Playwright and an injected JS bridge.

## Commands

```bash
pip install -r requirements.txt && playwright install chromium

python -m pytest tests/test_sim.py                              # fast, no browser; needs a C compiler
python -m pytest tests/test_sim.py::test_jump_trajectory_matches_chrome   # single test
python tests/test_parity.py --model models/dino_agent.npz --frames 9000  # sim vs real Chrome, frame by frame (script, not pytest)

python play.py                                  # agent plays in a visible browser (autopilot mode)
python play.py --headless --mode lockstep --fps 0 --games 5 --max-frames 36000   # benchmark
python train.py                                 # GA training (~2 min), overwrites models/dino_agent.npz
python train.py --algo es --init models/dino_agent.npz   # ES fine-tuning
```

There is no linter or build step. `dinoai/sim.py` compiles `dino_sim.c` into `dinoai/dinosim.dll` / `libdinosim.so` / `libdinosim.dylib` on first use, and recompiles whenever the `.c` file is newer (tries `-fopenmp`, falls back without it; honours `$CC`). Playing with the pretrained model needs only Playwright, not a compiler.

## Architecture

Three implementations of the same game/agent logic must stay bit-for-bit identical:

| Logic | Python | C (`dinoai/dino_sim.c`) | JS (`dinoai/bridge.js`) |
|---|---|---|---|
| Observation features | `features.py: features_from_raw` | `features_from_raw` | `featuresJS` |
| MLP forward pass | `policy.py: MLPPolicy` | `play_mlp` / `evaluate_population` | `mlp` (used by in-page autopilot) |
| Game physics | — (real Chrome is the reference) | whole file | — (uses Chrome's own `Runner`) |

Any change to features, the network layout, or the parameter packing must be made in all three places. `tests/test_sim.py` checks Python vs C features and NumPy vs C policy; `tests/test_parity.py` checks the C simulator against live Chrome state each frame. Real Chrome game code (Chrome 158) is the ground truth for the simulator; recorded values (e.g. the jump trajectory in `test_sim.py`) come from it.

Data flow:
- **Raw state layout** is shared: `features.state_to_array` flattens the bridge's state dict into the same array layout the C sim uses (`11` trex/game fields, then `6` fields per obstacle). Only `cactusSmall`, `cactusLarge`, `pterodactyl` obstacles count.
- **`DinoBrowser` (`browser.py`)** injects `bridge.js`, which replaces `performance.now`/`requestAnimationFrame` with a virtual clock so Python can step the unmodified game one 60 FPS frame at a time (lockstep mode). Actions go through the game's own `Trex` methods (`startJump`, `setDuck`, `setSpeedDrop`). Autopilot mode instead runs the MLP inside the page at the browser's frame rate.
- **`DinoSim` (`sim.py`)** wraps the C library via ctypes and exposes the same gym-style API as `DinoBrowser` (`reset`, `step` → `obs, reward, done, info`). `evaluate_population` runs a whole GA population in C (OpenMP-parallel).
- `dinoai/__init__.py` lazily imports `DinoBrowser`/`DinoSim` so neither Playwright nor a compiler is required unless used.
- `models/dino_agent.npz` is the pretrained agent loaded by tests (`test_pretrained_agent_is_strong` asserts ≥95% of seeds survive 30k frames), so retraining over it can break tests.

## Gotchas

- The game is 600 px wide only in a large enough window; narrower windows make it 552 px, which changes obstacle spawn positions and breaks sim parity. `DinoBrowser` uses a 1000×700 viewport for this reason.
- The bridge supports both `Runner.getInstance()` (current) and `Runner.instance_` (older Chrome).
- Chrome's accessibility "slow mode" and the seasonal alternate game mode aren't modelled.
