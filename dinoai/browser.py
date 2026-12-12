"""Python wrapper around the real Chrome Dino game (chrome://dino).

Uses Playwright to launch Chrome/Chromium, injects ``bridge.js`` and then
drives the *unmodified* game code from Python.

Two ways to play:

* Lockstep (``reset()`` / ``step()``): a virtual clock replaces
  ``performance.now`` and ``requestAnimationFrame``. Every ``step`` applies an
  action and advances the real game exactly one 60 FPS frame. Deterministic
  timing, no lag from the Python round trip, can run faster than real time
  (headless) or be paced to 60 FPS so you can watch it (``fps=60``).
* Autopilot (``autopilot(policy)``): ships the MLP weights into the page and
  runs the policy inside ``Runner.update`` at the browser's own frame rate,
  exactly like a human player would experience the game.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from .features import features as state_features

BRIDGE_JS = (Path(__file__).resolve().parent / "bridge.js").read_text()


class DinoBrowser:
    def __init__(self, headless: bool = True, executable_path: str | None = None,
                 channel: str | None = None, fps: float | None = None,
                 window_scale: float = 1.0):
        """
        headless:        run without a window. Use False to watch.
        executable_path: path to a Chrome/Chromium binary (optional).
        channel:         Playwright channel, e.g. "chrome" for your installed Google Chrome.
        fps:             in lockstep mode, sleep so steps happen at most this often
                         (60 = real speed). None = as fast as possible.
        """
        self.fps = fps
        self._pw = sync_playwright().start()
        kwargs = {"headless": headless, "args": ["--mute-audio"]}
        if executable_path:
            kwargs["executable_path"] = executable_path
        elif headless and not channel:
            # Playwright's default headless browser is the stripped-down
            # chromium-headless-shell, which has no Dino game on its offline
            # error page. The "chromium" channel runs full Chromium headless.
            channel = "chromium"
        if channel:
            kwargs["channel"] = channel
        self._browser = self._pw.chromium.launch(**kwargs)
        # The game canvas is 600px wide only if the window is tall/wide enough
        # (short windows shrink it to 552px, which changes obstacle spawning).
        self.page = self._browser.new_page(viewport={"width": 1000, "height": 700},
                                           device_scale_factor=window_scale)
        try:
            self.page.goto("chrome://dino", timeout=15000)
        except Exception:
            pass  # offline Chrome raises ERR_INTERNET_DISCONNECTED; the game page is still there
        self.page.wait_for_function("typeof Runner !== 'undefined'", timeout=15000)
        self.page.evaluate(BRIDGE_JS)
        self.page.wait_for_function("window.__dino.ready()", timeout=15000)
        self.page.evaluate("window.__dino.installHook()")  # before any game loop exists
        self._start_game()
        self._last = None
        width = self.page.evaluate("window.__dino.runner().dimensions.width")
        if width != 600:
            import warnings
            warnings.warn(f"Dino canvas is {width}px wide (expected 600); the trained agent "
                          "assumes the standard desktop size.")

    # -- setup -------------------------------------------------------------------
    def _start_game(self):
        """Play the intro once in real time (first Space press), as a human would."""
        if self.page.evaluate("window.__dino.started()"):
            return
        self.page.locator("body").click(position={"x": 5, "y": 5}, force=True)
        self.page.keyboard.press("Space")
        try:
            self.page.wait_for_function("window.__dino.started()", timeout=10000)
        except Exception:
            # Fallback: finish the intro programmatically.
            self.page.evaluate("""() => { const r = window.__dino.runner();
                if (!r.activated) { r.setPlayStatus(true); r.activated = true; r.update(); }
                if (r.playingIntro) r.startGame(); }""")

    def info(self) -> dict:
        return self.page.evaluate("window.__dino.info()")

    # -- gym-style lockstep API ---------------------------------------------------
    def reset(self) -> np.ndarray:
        self.state = self.page.evaluate("window.__dino.reset()")
        self._last = time.perf_counter()
        return state_features(self.state)

    def step(self, action: int, frames: int = 1):
        """Apply ``action`` for ``frames`` frames. Returns (obs, reward, done, info)."""
        if self.fps:
            wait = frames / self.fps - (time.perf_counter() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.perf_counter()
        before = self.state["score"]
        self.state = self.page.evaluate("([a, n]) => window.__dino.step(a, n)", [int(action), frames])
        done = self.state["crashed"]
        return (state_features(self.state), self.state["score"] - before, done,
                {"score": self.state["score"], "crashed": done, "state": self.state})

    def get_state(self) -> dict:
        return self.page.evaluate("window.__dino.state()")

    def frame_jpeg(self, quality: float = 0.85) -> bytes:
        url = self.page.evaluate("(q) => window.__dino.frame(q)", quality)
        return base64.b64decode(url.split(",", 1)[1])

    def screenshot(self, path: str) -> None:
        self.page.locator(".runner-canvas").screenshot(path=path)

    # -- real-time autopilot --------------------------------------------------------
    def autopilot(self, policy, auto_restart: bool = True) -> None:
        """Run ``policy`` (an MLPPolicy) inside the page at native frame rate."""
        self.page.evaluate("([p, ar]) => window.__dino.autopilot(p, ar)",
                           [policy.to_js(), auto_restart])

    def autopilot_scores(self) -> list[int]:
        return self.page.evaluate("window.__dino.autopilotScores || []")

    def stop_autopilot(self) -> None:
        self.page.evaluate("window.__dino.stopAutopilot()")

    # -- realtime helpers for keyboard-style control from Python -----------------
    def press(self, key: str) -> None:
        """Send a real key press (e.g. 'Space', 'ArrowDown') to the page."""
        self.page.keyboard.press(key)

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
