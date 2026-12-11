/*
 * dino_sim.c - headless, frame-exact re-implementation of the Chrome Dino
 * game ("chrome://dino", Chromium components/neterror/resources/dino_game).
 *
 * Every constant and update rule below mirrors the shipped JavaScript
 * (verified against Chrome 158): Trex.updateJump, Obstacle.init/update/getGap,
 * Horizon.updateObstacles/addNewObstacle/duplicateObstacleCheck,
 * Runner.update and Runner.checkForCollision.  The simulation runs at a fixed
 * 60 FPS timestep, exactly like the Python browser wrapper drives the real game.
 *
 * It also contains a tiny MLP policy so whole populations of agents can be
 * evaluated in C during training (evaluate_population).
 *
 * Build:  cc -O3 -shared -fPIC -o libdinosim.so dino_sim.c -lm   (see sim.py)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- Runner config ---------------------------------------------------- */
#define FPS 60
#define CANVAS_W 600
#define CLEAR_TIME 3000.0
#define ACCELERATION 0.001
#define MAX_SPEED 13.0
#define START_SPEED 6.0
#define GAP_COEFFICIENT 0.6
#define MAX_GAP_COEFFICIENT 1.5
#define MAX_OBSTACLE_LENGTH 3
#define MAX_OBSTACLE_DUPLICATION 2
#define DISTANCE_COEFFICIENT 0.025

/* ---- Trex config ------------------------------------------------------ */
#define T_START_X 50.0
#define T_WIDTH 44.0
#define T_HEIGHT 47.0
#define T_GROUND_Y 93.0 /* 150 - 47 - bottomPad(10) */
#define T_GRAVITY 0.6
#define T_INITIAL_JUMP_VELOCITY -10.0
#define T_MAX_JUMP_HEIGHT 30.0
#define T_MIN_JUMP_HEIGHT 30.0
#define T_DROP_VELOCITY -5.0
#define T_SPEED_DROP_COEFF 3.0

#define MAX_OBS 8
#define N_FEATURES 18
#define N_ACTIONS 3 /* 0 = run, 1 = jump, 2 = duck / fast-drop */

typedef struct { double x, y, w, h; } Box;

typedef struct {
    double width, height;
    int ypos[3]; int n_ypos;
    double multiple_speed, min_gap, min_speed, speed_offset;
    Box boxes[5]; int n_boxes;
} ObstacleType;

static const ObstacleType OTYPES[3] = {
    /* cactusSmall */
    {17, 35, {105}, 1, 4, 120, 0, 0,
     {{0, 7, 5, 27}, {4, 0, 6, 34}, {10, 4, 7, 14}}, 3},
    /* cactusLarge */
    {25, 50, {90}, 1, 7, 120, 0, 0,
     {{0, 12, 7, 38}, {8, 0, 7, 49}, {13, 10, 10, 38}}, 3},
    /* pterodactyl */
    {46, 40, {100, 75, 50}, 3, 999, 150, 8.5, 0.8,
     {{15, 15, 16, 5}, {18, 21, 24, 6}, {2, 14, 4, 3}, {6, 10, 4, 7}, {10, 8, 6, 9}}, 5},
};

static const Box TREX_RUNNING[6] = {
    {22, 0, 17, 16}, {1, 18, 30, 9}, {10, 35, 14, 8},
    {1, 24, 29, 5}, {5, 30, 21, 4}, {9, 34, 15, 4}};
static const Box TREX_DUCKING[1] = {{1, 18, 55, 25}};

typedef struct {
    int type, size, following, remove;
    double x, y, width, gap, speed_offset;
    Box boxes[5]; int n_boxes;
} Obstacle;

typedef struct {
    uint64_t rng;
    double clock, time;          /* virtual clock, Runner.time */
    double width;                /* Runner.dimensions.width (600 on desktop) */
    double speed, distance, running_time;
    int crashed;
    long frames;
    /* trex */
    double tx, ty, jump_vel;
    int jumping, ducking, speed_drop, reached_min;
    /* horizon */
    Obstacle obs[MAX_OBS]; int n_obs;
    int history[MAX_OBSTACLE_DUPLICATION]; int n_hist;
} Game;

/* ---- helpers mirroring JS semantics ----------------------------------- */
static double js_round(double x) { return floor(x + 0.5); } /* Math.round */

static double rnd(Game *g) { /* splitmix64 -> [0,1) */
    uint64_t z = (g->rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return (z >> 11) * (1.0 / 9007199254740992.0);
}
static int rand_num(Game *g, int lo, int hi) { /* getRandomNum */
    return (int)floor(rnd(g) * (hi - lo + 1)) + lo;
}

static int box_compare(Box a, Box b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.h + a.y > b.y;
}

/* ---- obstacles ---------------------------------------------------------- */
static int duplicate_check(Game *g, int type) {
    int dup = 0;
    for (int i = 0; i < g->n_hist; i++) dup = (g->history[i] == type) ? dup + 1 : 0;
    return dup >= MAX_OBSTACLE_DUPLICATION;
}

static void add_new_obstacle(Game *g, double speed) {
    int idx;
    for (;;) { /* JS retries recursively until the type is allowed */
        idx = rand_num(g, 0, 2);
        if (duplicate_check(g, idx) || speed < OTYPES[idx].min_speed) continue;
        break;
    }
    if (g->n_obs >= MAX_OBS) return; /* never happens in practice */
    const ObstacleType *t = &OTYPES[idx];
    Obstacle *o = &g->obs[g->n_obs++];
    memset(o, 0, sizeof *o);
    o->type = idx;
    o->size = rand_num(g, 1, MAX_OBSTACLE_LENGTH);
    o->x = g->width + t->width; /* xOffset = obstacleType.width */
    /* init(speed) */
    o->n_boxes = t->n_boxes;
    memcpy(o->boxes, t->boxes, sizeof t->boxes);
    if (o->size > 1 && t->multiple_speed > speed) o->size = 1;
    o->width = t->width * o->size;
    o->y = t->n_ypos > 1 ? t->ypos[rand_num(g, 0, t->n_ypos - 1)] : t->ypos[0];
    if (o->size > 1) {
        o->boxes[1].w = o->width - o->boxes[0].w - o->boxes[2].w;
        o->boxes[2].x = o->width - o->boxes[2].w;
    }
    if (t->speed_offset != 0) o->speed_offset = rnd(g) > 0.5 ? t->speed_offset : -t->speed_offset;
    double min_gap = js_round(o->width * speed + t->min_gap * GAP_COEFFICIENT);
    double max_gap = js_round(min_gap * MAX_GAP_COEFFICIENT);
    o->gap = rand_num(g, (int)min_gap, (int)max_gap);
    /* obstacleHistory.unshift(type); splice(maxDuplication) */
    for (int i = MAX_OBSTACLE_DUPLICATION - 1; i > 0; i--) g->history[i] = g->history[i - 1];
    g->history[0] = idx;
    if (g->n_hist < MAX_OBSTACLE_DUPLICATION) g->n_hist++;
}

static void update_obstacles(Game *g, double dt, double speed) {
    int removed = 0;
    for (int i = 0; i < g->n_obs; i++) {
        Obstacle *o = &g->obs[i];
        if (!o->remove) {
            double s = speed + (o->type == 2 ? o->speed_offset : 0.0);
            o->x -= floor(s * FPS / 1e3 * dt);
            if (!(o->x + o->width > 0)) o->remove = 1;
        }
        if (o->remove) removed++;
    }
    if (removed) { /* updatedObstacles.shift() per removed obstacle */
        memmove(g->obs, g->obs + removed, (g->n_obs - removed) * sizeof(Obstacle));
        g->n_obs -= removed;
    }
    if (g->n_obs > 0) {
        Obstacle *last = &g->obs[g->n_obs - 1];
        if (!last->following && last->x + last->width > 0 &&
            last->x + last->width + last->gap < g->width) {
            add_new_obstacle(g, speed);
            g->obs[g->n_obs - 2].following = 1; /* `last` may have moved; it is n_obs-2 now */
        }
    } else {
        add_new_obstacle(g, speed);
    }
}

static int check_collision(const Game *g, const Obstacle *o) {
    const ObstacleType *t = &OTYPES[o->type];
    Box tb = {g->tx + 1, g->ty + 1, T_WIDTH - 2, T_HEIGHT - 2};
    Box ob = {o->x + 1, o->y + 1, t->width * o->size - 2, t->height - 2};
    if (!box_compare(tb, ob)) return 0;
    const Box *tboxes = g->ducking ? TREX_DUCKING : TREX_RUNNING;
    int nt = g->ducking ? 1 : 6;
    for (int i = 0; i < nt; i++)
        for (int j = 0; j < o->n_boxes; j++) {
            Box a = {tboxes[i].x + tb.x, tboxes[i].y + tb.y, tboxes[i].w, tboxes[i].h};
            Box b = {o->boxes[j].x + ob.x, o->boxes[j].y + ob.y, o->boxes[j].w, o->boxes[j].h};
            if (box_compare(a, b)) return 1;
        }
    return 0;
}

/* ---- trex --------------------------------------------------------------- */
static void trex_reset(Game *g) {
    g->ty = T_GROUND_Y; g->jump_vel = 0; g->jumping = 0; g->ducking = 0; g->speed_drop = 0;
}

static void update_jump(Game *g, double dt) {
    double fe = dt / (1000.0 / FPS);
    if (g->speed_drop) g->ty += js_round(g->jump_vel * T_SPEED_DROP_COEFF * fe);
    else g->ty += js_round(g->jump_vel * fe);
    g->jump_vel += T_GRAVITY * fe;
    if (g->ty < T_GROUND_Y - T_MIN_JUMP_HEIGHT || g->speed_drop) g->reached_min = 1;
    if (g->ty < T_MAX_JUMP_HEIGHT || g->speed_drop) { /* endJump */
        if (g->reached_min && g->jump_vel < T_DROP_VELOCITY) g->jump_vel = T_DROP_VELOCITY;
    }
    if (g->ty > T_GROUND_Y) {
        /* Trex.reset() calls Trex.update(0, RUNNING) while speedDrop is still
           set and yPos === groundYPos, which does setDuck(true): landing from a
           fast-drop leaves the dino ducking. */
        int was_dropping = g->speed_drop;
        trex_reset(g);
        if (was_dropping) g->ducking = 1;
    }
}

/* Same logic as DinoBridge.apply() in bridge.js */
static void apply_action(Game *g, int a) {
    if (a != 2 && (g->ducking || g->speed_drop)) { g->speed_drop = 0; g->ducking = 0; }
    if (a == 1) {
        if (!g->jumping && !g->ducking) {
            g->jump_vel = T_INITIAL_JUMP_VELOCITY - g->speed / 10;
            g->jumping = 1; g->reached_min = 0; g->speed_drop = 0;
        }
    } else if (a == 2) {
        if (g->jumping) { if (!g->speed_drop) { g->speed_drop = 1; g->jump_vel = 1; } }
        else if (!g->ducking) g->ducking = 1;
    }
}

/* ---- public API ---------------------------------------------------------- */
void game_reset(Game *g, uint64_t seed) {
    memset(g, 0, sizeof *g);
    g->rng = seed * 0x2545F4914F6CDD1DULL + 0x1234567ULL;
    /* Runner.restart() calls update() synchronously with deltaTime == 0,
       which already applies one ACCELERATION step. */
    g->speed = START_SPEED + ACCELERATION;
    g->tx = T_START_X;
    g->width = CANVAS_W;
    g->clock = g->time = 1000.0; /* same virtual clock origin as bridge.js (B.T0) */
    trex_reset(g);
}

Game *game_new(uint64_t seed) { Game *g = malloc(sizeof(Game)); game_reset(g, seed); return g; }
void game_free(Game *g) { free(g); }

/* One 60 FPS frame of Runner.update(). Returns 1 if crashed. */
int game_step(Game *g, int action) {
    if (g->crashed) return 1;
    apply_action(g, action);
    double now = g->clock + 1000.0 / FPS;
    double dt = now - g->time;
    g->clock = now; g->time = now; g->frames++;
    if (g->jumping) update_jump(g, dt);
    g->running_time += dt;
    int has_obs = g->running_time > CLEAR_TIME;
    if (has_obs) update_obstacles(g, dt, g->speed);
    int collision = has_obs && g->n_obs > 0 && check_collision(g, &g->obs[0]);
    if (!collision) {
        g->distance += g->speed * dt / (1000.0 / FPS);
        if (g->speed < MAX_SPEED) g->speed += ACCELERATION;
    } else {
        g->crashed = 1;
    }
    return g->crashed;
}

int game_score(const Game *g) { /* distanceMeter.getActualDistance(ceil(distanceRan)) */
    double d = ceil(g->distance);
    return d ? (int)js_round(d * DISTANCE_COEFFICIENT) : 0;
}

/* Raw state in the same layout dinoai.features.state_to_array() produces from
 * the browser: [tx, ty, jump_vel, jumping, ducking, speed_drop, speed,
 *               distance, running_time, crashed, n_obs,
 *               then per obstacle: type, x, y, width, height, speed_offset]   */
int game_state(const Game *g, double *out, int cap) {
    double base[11] = {g->tx, g->ty, g->jump_vel, g->jumping, g->ducking, g->speed_drop,
                       g->speed, g->distance, g->running_time, g->crashed, g->n_obs};
    int n = 0;
    for (int i = 0; i < 11 && n < cap; i++) out[n++] = base[i];
    for (int i = 0; i < g->n_obs; i++) {
        const Obstacle *o = &g->obs[i];
        double v[6] = {o->type, o->x, o->y, o->width, OTYPES[o->type].height, o->speed_offset};
        for (int k = 0; k < 6 && n < cap; k++) out[n++] = v[k];
    }
    return n;
}

/* Load a full game state captured from the real browser (testing aid).
 * Layout: [tx, ty, jump_vel, jumping, ducking, speed_drop, reached_min, speed,
 *          distance, running_time, time, width, n_obs,
 *          per obstacle: type, x, y, size, gap, following, speed_offset]   */
void game_load(Game *g, const double *v) {
    g->tx = v[0]; g->ty = v[1]; g->jump_vel = v[2]; g->jumping = (int)v[3];
    g->ducking = (int)v[4]; g->speed_drop = (int)v[5]; g->reached_min = (int)v[6];
    g->speed = v[7]; g->distance = v[8]; g->running_time = v[9];
    g->time = g->clock = v[10]; g->crashed = 0; g->frames = 1;
    g->width = v[11];
    g->n_obs = (int)v[12];
    for (int i = 0; i < g->n_obs && i < MAX_OBS; i++) {
        const double *o = v + 13 + 7 * i;
        Obstacle *ob = &g->obs[i];
        const ObstacleType *t = &OTYPES[(int)o[0]];
        memset(ob, 0, sizeof *ob);
        ob->type = (int)o[0]; ob->x = o[1]; ob->y = o[2]; ob->size = (int)o[3];
        ob->gap = o[4]; ob->following = (int)o[5]; ob->speed_offset = o[6];
        ob->width = t->width * ob->size;
        ob->n_boxes = t->n_boxes;
        memcpy(ob->boxes, t->boxes, sizeof t->boxes);
        if (ob->size > 1) {
            ob->boxes[1].w = ob->width - ob->boxes[0].w - ob->boxes[2].w;
            ob->boxes[2].x = ob->width - ob->boxes[2].w;
        }
    }
}

/* ---- observation features (mirrors dinoai/features.py exactly) ---------- */
static double clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

void features_from_raw(const double *s, double *f) {
    double tx = s[0], ty = s[1], jv = s[2], speed = s[6];
    int n_obs = (int)s[10];
    const double *up[2] = {0, 0};
    int k = 0;
    for (int i = 0; i < n_obs && k < 2; i++) {
        const double *o = s + 11 + 6 * i;
        if (o[1] + o[3] > tx) up[k++] = o; /* right edge still ahead of the dino's left edge */
    }
    for (int j = 0; j < 2; j++) {
        double *ff = f + 6 * j;
        const double *o = up[j];
        if (!o) { ff[0] = 1.0; ff[1] = 0; ff[2] = 0; ff[3] = 0; ff[4] = 0; ff[5] = 2.0; continue; }
        double s_eff = speed + o[5];
        if (s_eff < 1) s_eff = 1;
        ff[0] = (o[1] - tx) / 600.0;
        ff[1] = o[2] / 150.0;
        ff[2] = o[3] / 75.0;
        ff[3] = o[4] / 50.0;
        ff[4] = o[0] == 2 ? 1.0 : 0.0;
        ff[5] = clampd((o[1] - (tx + T_WIDTH)) / s_eff / 60.0, -1.0, 2.0); /* seconds to contact */
    }
    f[12] = speed / 13.0;
    f[13] = (T_GROUND_Y - ty) / 100.0;
    f[14] = jv / 10.0;
    f[15] = s[3];
    f[16] = s[4];
    f[17] = s[5];
}

void game_features(const Game *g, double *f) {
    double s[11 + 6 * MAX_OBS];
    game_state(g, s, 11 + 6 * MAX_OBS);
    features_from_raw(s, f);
}

/* ---- MLP policy: in -> H (tanh) -> H2 (tanh, optional) -> 3, argmax ------ */
int mlp_act(const double *w, int h1, int h2, const double *x) {
    double a1[256], a2[256], out[N_ACTIONS];
    const double *p = w;
    for (int i = 0; i < h1; i++) {
        double s = 0;
        for (int j = 0; j < N_FEATURES; j++) s += p[i * N_FEATURES + j] * x[j];
        a1[i] = tanh(s + p[h1 * N_FEATURES + i]);
    }
    p += h1 * N_FEATURES + h1;
    const double *last = a1; int nlast = h1;
    if (h2 > 0) {
        for (int i = 0; i < h2; i++) {
            double s = 0;
            for (int j = 0; j < h1; j++) s += p[i * h1 + j] * a1[j];
            a2[i] = tanh(s + p[h2 * h1 + i]);
        }
        p += h2 * h1 + h2;
        last = a2; nlast = h2;
    }
    int best = 0;
    for (int i = 0; i < N_ACTIONS; i++) {
        double s = 0;
        for (int j = 0; j < nlast; j++) s += p[i * nlast + j] * last[j];
        out[i] = s + p[N_ACTIONS * nlast + i];
        if (out[i] > out[best]) best = i;
    }
    return best;
}

int mlp_n_params(int h1, int h2) {
    int n = h1 * N_FEATURES + h1;
    if (h2 > 0) n += h2 * h1 + h2;
    int nl = h2 > 0 ? h2 : h1;
    return n + N_ACTIONS * nl + N_ACTIONS;
}

/* Play one full game with an MLP; returns score, writes frames survived. */
int play_mlp(const double *w, int h1, int h2, uint64_t seed, long max_frames, long *frames_out) {
    Game g; double f[N_FEATURES];
    game_reset(&g, seed);
    while (!g.crashed && g.frames < max_frames) {
        game_features(&g, f);
        game_step(&g, mlp_act(w, h1, h2, f));
    }
    if (frames_out) *frames_out = g.frames;
    return game_score(&g);
}

/* Evaluate P parameter vectors (row-major, P x n_params) on S seeds each. */
void evaluate_population(const double *params, int P, int h1, int h2,
                         const uint64_t *seeds, int S, long max_frames,
                         double *scores, double *frames) {
    int D = mlp_n_params(h1, h2);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) collapse(2)
#endif
    for (int p = 0; p < P; p++)
        for (int s = 0; s < S; s++) {
            long fr = 0;
            scores[p * S + s] = play_mlp(params + (long)p * D, h1, h2, seeds[s], max_frames, &fr);
            frames[p * S + s] = (double)fr;
        }
}
