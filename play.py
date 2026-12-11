"""Let the trained agent play the real Chrome Dino game.

    python play.py                    # watch it play in a Chrome window (real-time autopilot)
    python play.py --mode lockstep    # Python drives each frame (paced at 60 FPS)
    python play.py --headless --mode lockstep --fps 0 --games 5   # benchmark, max speed
    python play.py --record demo.mp4  # headless lockstep run saved as a video (needs imageio-ffmpeg or ffmpeg)

Modes
  autopilot  The policy runs inside the page, hooked into the game's own
             update loop, at your monitor's frame rate. Closest to a human player.
  lockstep   Python reads the game state, picks an action and advances the
             game exactly one frame through the JS bridge (virtual clock).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dinoai.browser import DinoBrowser
from dinoai.policy import MLPPolicy


def _ffmpeg_exe() -> str | None:
    """ffmpeg bundled with the optional imageio-ffmpeg package, else one on PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # not installed, or its binary is unavailable on this platform
        return shutil.which("ffmpeg")


def run_lockstep(env: DinoBrowser, policy: MLPPolicy, games: int, max_frames: int,
                 record: str | None) -> list[int]:
    scores = []
    for g in range(games):
        obs = env.reset()
        frames, t0 = 0, time.time()
        tmp = Path(tempfile.mkdtemp()) if record else None
        done = False
        while not done and frames < max_frames:
            obs, _, done, info = env.step(policy.act(obs))
            frames += 1
            if tmp is not None and frames % 2 == 0:          # 30 fps video
                (tmp / f"{frames // 2:07d}.jpg").write_bytes(env.frame_jpeg())
            if frames % 600 == 0:
                print(f"  game {g + 1}: frame {frames:6d}  score {info['score']:6d}  "
                      f"speed {info['state']['speed']:.2f}", flush=True)
        score = env.state["score"]
        scores.append(score)
        why = "crashed" if done else f"stopped at {max_frames} frames"
        print(f"game {g + 1}: score {score} ({why}, {frames} frames, "
              f"{frames / max(time.time() - t0, 1e-9):.0f} frames/s)", flush=True)
        if tmp is not None:
            out = record if games == 1 else f"{Path(record).stem}_{g + 1}{Path(record).suffix}"
            ffmpeg = _ffmpeg_exe()
            if ffmpeg:
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "30",
                                "-i", str(tmp / "%07d.jpg"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", out],
                               check=True)
                shutil.rmtree(tmp, ignore_errors=True)
                print(f"saved {out}")
            else:
                print(f"ffmpeg not found; frames left in {tmp}")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/dino_agent.npz")
    ap.add_argument("--mode", choices=["autopilot", "lockstep"], default="autopilot")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--fps", type=float, default=60, help="lockstep pacing; 0 = as fast as possible")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=10**9)
    ap.add_argument("--record", default=None, help="save an .mp4 of each lockstep game")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium executable")
    ap.add_argument("--channel", default=None, help='Playwright channel, e.g. "chrome" for installed Google Chrome')
    args = ap.parse_args()

    policy = MLPPolicy.load(args.model)
    if args.record:
        args.mode = "lockstep"
    fps = args.fps if args.fps > 0 and not args.record else None
    env = DinoBrowser(headless=args.headless, executable_path=args.chrome, channel=args.channel, fps=fps)
    try:
        if args.mode == "lockstep":
            scores = run_lockstep(env, policy, args.games, args.max_frames, args.record)
            print("scores:", scores)
        else:
            env.autopilot(policy, auto_restart=True)
            print("Autopilot on - the agent is playing in the browser. Ctrl+C to stop.")
            seen = 0
            while True:
                time.sleep(1)
                s = env.autopilot_scores()
                for sc in s[seen:]:
                    print(f"game over, score {sc} (restarting)")
                seen = len(s)
                if args.games and seen >= args.games and args.games > 1:
                    break
                live = env.get_state()
                print(f"\r  score {live['score']:6d}  speed {live['speed']:.2f}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
