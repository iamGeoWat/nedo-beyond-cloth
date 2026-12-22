#!/usr/bin/env python
"""Equal-cost, frame-level comparison on the disc pile (PREDICTIONS.md, addendum 3).

    python -I frame_bench.py

A frame is 1/60 s. Every method gets B passes over the contacts per frame. Reported per method and B: the deepest
hard-core overlap during the run, how squeezed the settled pile is, its height, and its jitter at rest.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import probe as P
from nedo_net import History, MeshGraph, load_official
from problems import G, pile

torch.set_num_threads(4)
RS, RC, MASS = 0.010, 0.009, 2e-3                 # the constants of problems.pile
COLUMNS = 12
HALF = COLUMNS * 2.3 * RS / 2
SUB = 1.0 / 300.0
STIFF = 25.0 * MASS / SUB ** 2                    # the "25" case: k dt^2 / m = 25 at dt = 1/300 s
FRAME = 1.0 / 60.0
FRAMES = 120                                      # 2 s
BUDGETS = (5, 10, 20, 40)


def outcomes(xs, vs):
    """xs, vs: per-frame positions and velocities (numpy, (frames, N, 3))."""
    deepest = math.inf
    for x in xs:
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        deepest = min(deepest, d.min() - 2 * RC, (x[:, 1] - RC).min(), (HALF - np.abs(x[:, 0]) - RC).min())
    last = xs[-1]
    d = np.linalg.norm(last[:, None, :] - last[None, :, :], axis=-1)
    iu = np.triu_indices(len(last), 1)
    pair_overlap = np.clip(2 * RS - d[iu], 0, None)
    floor_overlap = np.clip(RS - last[:, 1], 0, None)
    touching = np.concatenate((pair_overlap[pair_overlap > 0], floor_overlap[floor_overlap > 0]))
    speed = np.sqrt((np.array(vs[-30:]) ** 2).sum(-1).mean())
    return {"deepest_core_gap_mm": 1000 * float(deepest), "squeeze_mm": 1000 * float(touching.mean()) if len(touching) else 0.0,
            "height_cm": 100 * float(np.quantile(last[:, 1], 0.95)), "jitter_cm_s": 100 * float(speed),
            "finite": bool(np.isfinite(last).all() and np.abs(last).max() < 10)}


def pairs_within(x, cutoff):
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    i, j = np.triu_indices(len(x), 1)
    keep = d[i, j] < cutoff
    return i[keep], j[keep]


def xpbd_small_steps(n, mode):
    """XPBD with n substeps per frame and one pass per substep. Compliance 1 / STIFF, multipliers start at zero."""
    problem = pile(25.0)
    x, v = problem.x0.numpy().copy(), problem.v0.numpy().copy()
    h, w = FRAME / n, 1.0 / MASS
    alpha = 1.0 / (STIFF * h * h)
    xs, vs, count = [], [], len(x)
    for _ in range(FRAMES):
        for sub in range(n):
            if sub == 0 or (sub * 5) // n != ((sub - 1) * 5) // n:      # refresh the candidate list 5 times a frame
                pi, pj = pairs_within(x, 4 * RS)
            v[:, 1] -= h * G
            p = x + h * v
            if mode == "jacobi":
                d = p[pi] - p[pj]
                dist = np.linalg.norm(d, axis=1)
                c = dist - 2 * RS
                lam = np.where(c < 0, -c / (2 * w + alpha), 0.0)
                push = (lam * w / np.maximum(dist, 1e-12))[:, None] * d
                move, hits = np.zeros_like(p), np.zeros(count)
                np.add.at(move, pi, push)
                np.add.at(move, pj, -push)
                np.add.at(hits, pi, c < 0)
                np.add.at(hits, pj, c < 0)
                cf = p[:, 1] - RS
                move[:, 1] += np.where(cf < 0, -cf / (w + alpha) * w, 0.0)
                cw = HALF - np.abs(p[:, 0]) - RS
                move[:, 0] -= np.sign(p[:, 0]) * np.where(cw < 0, -cw / (w + alpha) * w, 0.0)
                hits += (cf < 0) + (cw < 0)
                p = p + move / np.maximum(hits, 1.0)[:, None]
            else:                                                       # Gauss-Seidel
                for a, b in zip(pi.tolist(), pj.tolist()):
                    d = p[a] - p[b]
                    dist = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                    c = dist - 2 * RS
                    if c < 0:
                        push = -c / (2 * w + alpha) * w / max(dist, 1e-12)
                        p[a] += push * d
                        p[b] -= push * d
                for a in range(count):
                    c = p[a, 1] - RS
                    if c < 0:
                        p[a, 1] += -c / (w + alpha) * w
                    c = HALF - abs(p[a, 0]) - RS
                    if c < 0:
                        p[a, 0] -= math.copysign(1.0, p[a, 0]) * (-c / (w + alpha) * w)
            v = (p - x) / h
            x = p
        xs.append(x.copy())
        vs.append(v.copy())
    return outcomes(xs, vs)


def implicit(method, updates, network=None):
    """Implicit Euler at 1/300 s, five substeps a frame, solved by `method` with `updates` passes per substep."""
    problem = pile(25.0)
    x, v, v_prev = problem.x0.clone(), problem.v0.clone(), None
    history = History.zeros(x[None], network.initial_scale) if network is not None else None
    xs, vs = [], []
    for _ in range(FRAMES):
        for _ in range(5):
            graph = MeshGraph(problem.edges_fn(x), len(x))
            step = P.Step(problem, x, v, v_prev)
            if method == "nedo":
                step.start = problem.truncate(x, step.start)
                _, history, new = P.nedo(network, step, graph, history, updates, truncate=problem.truncate)
            elif method == "lbfgs":
                new, _ = P.lbfgs(step, step.start, updates, history=5)
            else:
                new, _ = P.reference(step)
            if not torch.isfinite(new).all():
                return {"finite": False}
            v_prev, v = v, (new - x) / problem.dt
            x = new
        xs.append(x.numpy().copy())
        vs.append(v.numpy().copy())
    return outcomes(xs, vs)


def main():
    network = load_official(P.CHECKPOINT)
    out_path = os.path.join(HERE, "results", "frame_bench.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def record(name, fn):
        if name in results:
            return
        t0 = time.time()
        results[name] = fn()
        results[name]["seconds"] = round(time.time() - t0, 1)
        json.dump(results, open(out_path, "w"), indent=1)
        r = results[name]
        if not r.get("finite", True) or "squeeze_mm" not in r:
            print(f"{name:34s} blew up", flush=True)
            return
        print(f"{name:34s} deepest core gap {r['deepest_core_gap_mm']:+7.2f} mm   squeeze {r['squeeze_mm']:.3f} mm   "
              f"height {r['height_cm']:.1f} cm   jitter {r['jitter_cm_s']:.2f} cm/s   ({r['seconds']} s)", flush=True)

    record("reference: implicit, converged", lambda: implicit("exact", 0))
    for budget in BUDGETS:
        record(f"XPBD small steps, Jacobi, B={budget}", lambda: xpbd_small_steps(budget, "jacobi"))
        record(f"NeDO 5 x {budget // 5}, B={budget}", lambda: implicit("nedo", budget // 5, network))
        record(f"L-BFGS 5 x {budget // 5}, B={budget}", lambda: implicit("lbfgs", budget // 5))
        record(f"XPBD small steps, Gauss-Seidel, B={budget}", lambda: xpbd_small_steps(budget, "gs"))
    for budget in (80, 160, 320):                 # how many passes does the parallel form need to catch up?
        record(f"XPBD small steps, Jacobi, B={budget}", lambda: xpbd_small_steps(budget, "jacobi"))
    record("XPBD small steps, Gauss-Seidel, B=80", lambda: xpbd_small_steps(80, "gs"))


if __name__ == "__main__":
    main()
