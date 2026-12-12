"""Python bindings for the C Dino simulator (compiled on first use)."""
from __future__ import annotations

import ctypes as C
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .features import N_FEATURES

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "dino_sim.c"
_LIB_NAME = {"win32": "dinosim.dll", "darwin": "libdinosim.dylib"}.get(sys.platform, "libdinosim.so")
_LIB_PATH = _HERE / _LIB_NAME
_RAW_CAP = 11 + 6 * 8


def _find_cc() -> str | None:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _add_compiler_dll_dir() -> None:
    """Windows: let the DLL find its compiler runtime (e.g. MinGW's libgomp).

    Since Python 3.8, PATH is not searched for a DLL's dependencies, so a
    dinosim.dll built with -fopenmp fails to load unless the compiler's bin
    directory is added explicitly.
    """
    cc = _find_cc()
    cc_path = shutil.which(cc) if cc else None
    if cc_path:
        # Keep the handle referenced: closing it removes the directory again.
        _DLL_DIRS.append(os.add_dll_directory(str(Path(cc_path).resolve().parent)))


_DLL_DIRS: list = []


def _compile() -> None:
    cc = _find_cc()
    if not cc:
        raise RuntimeError(
            "No C compiler found. Install gcc/clang (macOS: `xcode-select --install`; "
            "Windows: MSYS2/MinGW gcc) or set CC. Playing with the pretrained model "
            "in Chrome does not need the simulator.")
    base = [cc, "-O3", "-shared", "-fPIC", "-o", str(_LIB_PATH), str(_SRC), "-lm"]
    # Try with OpenMP (parallel population evaluation), then without.
    for extra in (["-fopenmp"], []):
        r = subprocess.run(base[:2] + extra + base[2:], capture_output=True, text=True)
        if r.returncode == 0:
            return
    raise RuntimeError("Failed to compile dino_sim.c:\n" + r.stderr)


def _load() -> C.CDLL:
    if not _LIB_PATH.exists() or _LIB_PATH.stat().st_mtime < _SRC.stat().st_mtime:
        _compile()
    if sys.platform == "win32":
        _add_compiler_dll_dir()
    lib = C.CDLL(str(_LIB_PATH))
    P, I, L, U = C.c_void_p, C.c_int, C.c_long, C.c_uint64
    # ndpointer makes ctypes reject arrays of the wrong dtype or memory layout.
    D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    UA = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
    lib.game_new.restype = P; lib.game_new.argtypes = [U]
    lib.game_free.argtypes = [P]
    lib.game_reset.argtypes = [P, U]
    lib.game_step.restype = I; lib.game_step.argtypes = [P, I]
    lib.game_score.restype = I; lib.game_score.argtypes = [P]
    lib.game_state.restype = I; lib.game_state.argtypes = [P, D, I]
    lib.game_features.argtypes = [P, D]
    lib.game_load.argtypes = [P, D]
    lib.mlp_n_params.restype = I; lib.mlp_n_params.argtypes = [I, I]
    lib.play_mlp.restype = I; lib.play_mlp.argtypes = [D, I, I, U, L, C.POINTER(L)]
    lib.evaluate_population.argtypes = [D, I, I, I, UA, I, L, D, D]
    return lib


_lib = None


def lib() -> C.CDLL:
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


class DinoSim:
    """Single simulated game with a gym-style API (same as DinoBrowser).

    Actions: 0 = run, 1 = jump, 2 = duck (on the ground) / fast-drop (in the air).
    One step = one 60 FPS frame. Reward = score gained this frame; done on crash.
    """

    def __init__(self, seed: int = 0, max_frames: int | None = None):
        self._l = lib()
        self._g = self._l.game_new(seed)
        self.seed, self.max_frames = seed, max_frames
        self.frames = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
        else:
            self.seed += 1
        self._l.game_reset(self._g, self.seed)
        self.frames = 0
        return self.observation()

    def step(self, action: int):
        before = self.score
        crashed = bool(self._l.game_step(self._g, int(action)))
        self.frames += 1
        done = crashed or (self.max_frames is not None and self.frames >= self.max_frames)
        return self.observation(), self.score - before, done, {"crashed": crashed, "score": self.score}

    def observation(self) -> np.ndarray:
        f = np.zeros(N_FEATURES)
        self._l.game_features(self._g, f)
        return f

    def raw_state(self) -> np.ndarray:
        buf = np.zeros(_RAW_CAP)
        n = self._l.game_state(self._g, buf, _RAW_CAP)
        return buf[:n]

    def load_browser_state(self, st: dict) -> None:
        """Copy a full DinoBrowser state (incl. gap/size/following) into the simulator."""
        from .features import OBSTACLE_TYPES
        t = st["trex"]
        obs = [o for o in st["obstacles"] if o["type"] in OBSTACLE_TYPES]
        v = [t["x"], t["y"], t["jumpVelocity"], t["jumping"], t["ducking"], t["speedDrop"],
             t["reachedMinHeight"], st["speed"], st["distance"], st["runningTime"], st["time"], st["width"], len(obs)]
        for o in obs:
            v += [OBSTACLE_TYPES[o["type"]], o["x"], o["y"], o["size"], o["gap"],
                  o["following"], o["speedOffset"]]
        arr = np.asarray(v, dtype=np.float64)
        self._l.game_load(self._g, arr)

    @property
    def score(self) -> int:
        return self._l.game_score(self._g)

    def __del__(self):
        try:
            self._l.game_free(self._g)
        except Exception:
            pass


def evaluate_population(params: np.ndarray, h1: int, h2: int, seeds, max_frames: int):
    """Score every parameter row on every seed. Returns (scores, frames), shape (P, S)."""
    params = np.ascontiguousarray(params, dtype=np.float64)
    if params.ndim == 1:
        params = params[None]
    P = params.shape[0]
    seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
    S = seeds.size
    scores = np.zeros((P, S)); frames = np.zeros((P, S))
    lib().evaluate_population(params, P, h1, h2, seeds, S, max_frames, scores, frames)
    return scores, frames
