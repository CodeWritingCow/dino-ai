// bridge.js - injected into chrome://dino by dinoai.browser.DinoBrowser.
//
// Exposes window.__dino with:
//   state()           -> plain-object snapshot of the game (dino, speed, obstacles, score)
//   apply(action)     -> 0 run / 1 jump / 2 duck|fast-drop, using the game's own Trex methods
//   reset()           -> start a fresh run under the virtual clock
//   step(action, n)   -> apply action, advance n frames of exactly 1000/60 ms, return state
//   autopilot(policy) -> run an MLP policy inside the page at the browser's own frame rate
//
// Lockstep mode replaces performance.now() and requestAnimationFrame() with a
// virtual clock, so the real game code (Runner.update, collisions, spawning)
// runs unmodified, one frame per step, with no timing jitter from Python.
(() => {
  if (window.__dino) return true;

  const getRunner = () => {
    if (typeof Runner === 'undefined') return null;
    if (typeof Runner.getInstance === 'function') return Runner.getInstance();
    return Runner.instance_ || null;           // older Chrome versions
  };

  const realNow = performance.now.bind(performance);
  const realRAF = window.requestAnimationFrame.bind(window);
  const realCAF = window.cancelAnimationFrame.bind(window);
  const VIRTUAL_ID_BASE = 1e9;

  const B = {
    virtual: false,
    t: 0,
    T0: 1000,          // virtual clock origin (must be non-zero: the game treats time 0 as "unset")
    dt: 1000 / 60,
    queue: new Map(),
    nextId: VIRTUAL_ID_BASE,
    autopilotOn: false,
  };

  performance.now = () => (B.virtual ? B.t : realNow());
  window.requestAnimationFrame = (cb) => {
    if (!B.virtual) return realRAF(cb);
    const id = B.nextId++;
    B.queue.set(id, cb);
    return id;
  };
  window.cancelAnimationFrame = (id) => {
    if (id >= VIRTUAL_ID_BASE) B.queue.delete(id);
    else realCAF(id);
  };

  B.runner = getRunner;

  B.ready = () => {
    const r = getRunner();
    return !!(r && r.tRex && r.horizon && r.distanceMeter);
  };

  B.started = () => {
    const r = getRunner();
    return !!(r && r.activated && !r.playingIntro);
  };

  B.info = () => {
    const r = getRunner();
    return {
      altGameMode: !!(r.isAltGameModeEnabled && r.isAltGameModeEnabled()),
      slowdown: !!r.hasSlowdown,
      audioCues: !!r.hasAudioCues,
      config: r.config,
      trexConfig: r.tRex.config,
    };
  };

  B.state = () => {
    const r = getRunner();
    const t = r.tRex;
    return {
      crashed: !!r.crashed,
      playing: !!r.playing,
      speed: r.currentSpeed,
      distance: r.distanceRan,
      runningTime: r.runningTime,
      time: r.time,
      width: r.dimensions.width,
      score: r.distanceMeter.getActualDistance(Math.ceil(r.distanceRan)),
      trex: {
        x: t.xPos, y: t.yPos, jumpVelocity: t.jumpVelocity,
        jumping: !!t.jumping, ducking: !!t.ducking, speedDrop: !!t.speedDrop,
        reachedMinHeight: !!t.reachedMinHeight,
      },
      obstacles: r.horizon.obstacles.map((o) => ({
        type: o.typeConfig.type, x: o.xPos, y: o.yPos, width: o.width,
        height: o.typeConfig.height, size: o.size, speedOffset: o.speedOffset || 0,
        gap: o.gap, following: !!o.followingObstacleCreated,
      })),
    };
  };

  // Same rules as apply_action() in dino_sim.c. Uses the game's own methods,
  // equivalent to what Runner.onKeyDown/onKeyUp do for Space/ArrowDown.
  B.apply = (a) => {
    const r = getRunner();
    const t = r.tRex;
    if (!r.playing || r.crashed) return;
    if (a !== 2 && (t.ducking || t.speedDrop)) {   // "release" the down key
      t.speedDrop = false;
      t.setDuck(false);
    }
    if (a === 1) {
      if (!t.jumping && !t.ducking) t.startJump(r.currentSpeed);
    } else if (a === 2) {
      if (t.jumping) { if (!t.speedDrop) t.setSpeedDrop(); }
      else if (!t.ducking) t.setDuck(true);
    }
  };

  // Single hook on the runner's update(): in lockstep mode only frames driven
  // by advance()/reset() may run (stray real-time callbacks are dropped), and
  // in autopilot mode the policy acts right before each real frame.
  B.driving = false;
  B.installHook = () => {
    const r = getRunner();
    if (r.__dinoHooked) return;
    const proto = Object.getPrototypeOf(r).update;
    r.update = function () {
      if (B.virtual) {                                  // exactly one update per virtual frame;
        if (!B.driving || B.frameDone) return;         // stray/duplicate callbacks die here
        B.frameDone = true;
      }
      if (B.autopilotOn && this.playing && !this.crashed) {
        B.apply(mlp(B._policy, featuresJS(B.state())));
      }
      const res = proto.call(this);
      if (B.autopilotOn && this.crashed && !B._restartPending) {
        B.autopilotScores.push(B.state().score);
        if (B._autoRestart) {
          B._restartPending = true;
          setTimeout(() => { B._restartPending = false; if (B.autopilotOn) { this.stop(); this.restart(); } }, 1500);
        }
      }
      return res;
    };
    r.__dinoHooked = true;
  };

  B.advance = () => {
    B.t += B.dt;
    const cbs = [...B.queue.values()];
    B.queue.clear();
    B.driving = true;
    B.frameDone = false;
    try { for (const cb of cbs) cb(B.t); } finally { B.driving = false; }
  };

  B.prepareRestart = (r) => {
    if (!r.crashed) {
      if (r.raqId) r.stop();
      if (!r.gameOverPanel) r.gameOver();         // restart() asserts the panel exists
    }
    r.stop();
    // The intro slides the dino from x=0 to startXPos; make sure it is done.
    r.tRex.xPos = r.tRex.xInitialPos = r.tRex.config.startXPos;
  };

  B.reset = () => {
    const r = getRunner();
    B.installHook();
    B.autopilotOn = false;
    B.virtual = true;
    B.queue.clear();
    B.driving = true;
    B.frameDone = false;
    try {
      B.prepareRestart(r);
      B.t = B.T0;                                 // same clock origin as the simulator
      r.restart();                                // calls update() once with deltaTime 0
    } finally { B.driving = false; }
    return B.state();
  };

  B.step = (a, n = 1) => {
    const r = getRunner();
    for (let i = 0; i < n; i++) {
      B.apply(a);
      B.advance();
      if (r.crashed) break;
    }
    return B.state();
  };

  // Grab the canvas as a JPEG data URL (for recording videos in lockstep mode).
  // The canvas is transparent and night mode is a CSS invert on the page, so
  // composite onto white and apply the inversion to match what a player sees.
  B.frame = (quality = 0.85) => {
    const c = document.querySelector('.runner-canvas');
    if (!c) return null;
    const out = B._frameCanvas || (B._frameCanvas = document.createElement('canvas'));
    out.width = c.width; out.height = c.height;
    const ctx = out.getContext('2d');
    ctx.filter = 'none';
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(c, 0, 0);
    const r = getRunner();
    if (r && r.inverted) {
      ctx.globalCompositeOperation = 'difference';
      ctx.fillRect(0, 0, out.width, out.height);
      ctx.globalCompositeOperation = 'source-over';
    }
    return out.toDataURL('image/jpeg', quality);
  };

  // ---- In-page autopilot: the same MLP and features, evaluated in JS -----
  const featuresJS = (s) => {
    const T_WIDTH = 44, GROUND = 93;
    const types = { cactusSmall: 0, cactusLarge: 1, pterodactyl: 2 };
    const tx = s.trex.x;
    const up = s.obstacles.filter((o) => o.type in types && o.x + o.width > tx).slice(0, 2);
    const f = [];
    for (let j = 0; j < 2; j++) {
      const o = up[j];
      if (!o) { f.push(1, 0, 0, 0, 0, 2); continue; }
      const sEff = Math.max(s.speed + o.speedOffset, 1);
      f.push((o.x - tx) / 600, o.y / 150, o.width / 75, o.height / 50,
        types[o.type] === 2 ? 1 : 0,
        Math.min(Math.max((o.x - (tx + T_WIDTH)) / sEff / 60, -1), 2));
    }
    const t = s.trex;
    f.push(s.speed / 13, (GROUND - t.y) / 100, t.jumpVelocity / 10,
      +t.jumping, +t.ducking, +t.speedDrop);
    return f;
  };
  const mlp = (P, x) => {
    let a = x;
    for (const L of P.layers) {
      a = L.W.map((row, i) => Math.tanh(row.reduce((acc, w, j) => acc + w * a[j], L.b[i])));
    }
    const out = P.Wo.map((row, i) => row.reduce((acc, w, j) => acc + w * a[j], P.bo[i]));
    let best = 0;
    for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
    return best;
  };

  // Real-time mode: hook Runner.update so the policy acts right before every
  // frame the browser renders. Restarts automatically after a crash if asked.
  B.autopilot = (policy, autoRestart = true) => {
    const r = getRunner();
    B.installHook();
    B.virtual = false;
    B.queue.clear();
    B._policy = policy;
    B._autoRestart = autoRestart;
    B.autopilotScores = [];
    B.prepareRestart(r);
    B.autopilotOn = true;
    r.restart();
    return true;
  };
  B.stopAutopilot = () => { B.autopilotOn = false; };
  B.features = featuresJS;

  window.__dino = B;
  return true;
})();
