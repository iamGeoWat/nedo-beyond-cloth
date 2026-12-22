#!/usr/bin/env python
"""Equal-cost, frame-level comparison for water as particles (PREDICTIONS.md, addendum 4).

    python -I frame_bench_water.py

A 2-D SPH column collapses in a box for 2 s; a frame is 1/60 s and every method gets B passes over the neighbours per
frame. Reported: mean and largest compression over the run, height of the settled water, jitter at rest, closest
approach of two particles.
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
from problems import G, sph_column

torch.set_num_threads(4)
COMPRESS = 0.003
FRAME = 1.0 / 60.0
FRAMES = 120
BUDGETS = (5, 10, 20, 40)


def make():
    return sph_column(COMPRESS, kernel="spiky")


def outcomes(problem, xs, vs):
    squeeze, closest = [], math.inf
    for x in xs:
        xt = torch.from_numpy(x)
        problem.edges_fn(xt)
        squeeze.append((problem.density(xt) / problem.constants["rho0"] - 1.0).clamp_min(0).numpy())
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        closest = min(closest, d.min())
    squeeze = np.array(squeeze)
    last = xs[-1]
    return {"mean_compression_pct": 100 * float(squeeze.mean()), "max_compression_pct": 100 * float(squeeze.max()),
            "settled_compression_pct": 100 * float(squeeze[-30:].mean()),
            "height_cm": 100 * float(np.quantile(last[:, 1], 0.95)),
            "jitter_cm_s": 100 * float(np.sqrt((np.array(vs[-30:]) ** 2).sum(-1).mean())),
            "closest_pair_in_spacings": float(closest / problem.constants["d"]),
            "finite": bool(np.isfinite(last).all() and np.abs(last).max() < 10)}


def pbf_small_steps(n):
    """Position-based fluids as XPBD (compliance 1 / stiffness), n substeps a frame, one Jacobi pass each."""
    problem = make()
    c = problem.constants
    x, v = problem.x0.numpy().copy(), problem.v0.numpy().copy()
    m, rho0, support, norm, reach, width = c["node_mass"], c["rho0"], c["support"], c["norm"], c["reach"], c["width"]
    h, w = FRAME / n, 1.0 / m
    alpha, alpha_wall = 1.0 / (c["stiffness"] * h * h), 1.0 / (c["k_wall"] * h * h)
    count, own = len(x), norm * support ** 3
    iu = np.triu_indices(count, 1)
    xs, vs = [], []
    for _ in range(FRAMES):
        for sub in range(n):
            if sub == 0 or (sub * 5) // n != ((sub - 1) * 5) // n:
                d0 = np.linalg.norm(x[iu[0]] - x[iu[1]], axis=1)
                keep = d0 < support + 1.5 * c["d"]
                pi, pj = iu[0][keep], iu[1][keep]
            v[:, 1] -= h * G
            p = x + h * v
            d = p[pi] - p[pj]
            r = np.sqrt((d * d).sum(1) + 1e-12)
            inside = np.clip(support - r, 0, None)
            rho = np.full(count, own)
            np.add.at(rho, pi, norm * inside ** 3)
            np.add.at(rho, pj, norm * inside ** 3)
            con = np.clip(m * rho / rho0 - 1.0, 0, None)
            grad = (-3.0 * norm * inside ** 2 / r)[:, None] * d * (m / rho0)      # gradient of C_i w.r.t. x_i from j
            own_grad = np.zeros_like(p)
            np.add.at(own_grad, pi, grad)
            np.add.at(own_grad, pj, -grad)
            other = np.zeros(count)
            np.add.at(other, pi, (grad * grad).sum(1))
            np.add.at(other, pj, (grad * grad).sum(1))
            lam = -con / (w * ((own_grad * own_grad).sum(1) + other) + alpha)
            move = np.zeros_like(p)
            pair_move = w * (lam[pi] + lam[pj])[:, None] * grad
            np.add.at(move, pi, pair_move)
            np.add.at(move, pj, -pair_move)
            cf = p[:, 1] - reach
            move[:, 1] += np.where(cf < 0, -cf / (w + alpha_wall) * w, 0.0)
            cl = p[:, 0] - reach
            move[:, 0] += np.where(cl < 0, -cl / (w + alpha_wall) * w, 0.0)
            cr = width - p[:, 0] - reach
            move[:, 0] -= np.where(cr < 0, -cr / (w + alpha_wall) * w, 0.0)
            p = p + move
            v = (p - x) / h
            x = p
            if not np.isfinite(x).all() or np.abs(x).max() > 10:
                return {"finite": False}
        xs.append(x.copy())
        vs.append(v.copy())
    return outcomes(problem, xs, vs)


def implicit(method, updates, network=None):
    problem = make()
    x, v, v_prev = problem.x0.clone(), problem.v0.clone(), None
    history = History.zeros(x[None], network.initial_scale) if network is not None else None
    xs, vs = [], []
    for _ in range(FRAMES):
        for _ in range(5):
            graph = MeshGraph(problem.edges_fn(x), len(x))
            step = P.Step(problem, x, v, v_prev)
            if method == "nedo":
                _, history, new = P.nedo(network, step, graph, history, updates)
            elif method == "lbfgs":
                new, _ = P.lbfgs(step, step.start, updates, history=5)
            else:
                new, _ = P.reference(step)
            if not torch.isfinite(new).all() or float(new.abs().max()) > 10:
                return {"finite": False}
            v_prev, v = v, (new - x) / problem.dt
            x = new
        xs.append(x.numpy().copy())
        vs.append(v.numpy().copy())
    return outcomes(problem, xs, vs)


def main():
    network = load_official(P.CHECKPOINT)
    out_path = os.path.join(HERE, "results", "frame_bench_water.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def record(name, fn):
        if name in results:
            return
        t0 = time.time()
        results[name] = fn()
        results[name]["seconds"] = round(time.time() - t0, 1)
        json.dump(results, open(out_path, "w"), indent=1)
        r = results[name]
        if not r.get("finite", True):
            print(f"{name:36s} blew up", flush=True)
            return
        print(f"{name:36s} compression mean {r['mean_compression_pct']:.3f}% max {r['max_compression_pct']:.2f}% settled "
              f"{r['settled_compression_pct']:.3f}%   height {r['height_cm']:.1f} cm   jitter {r['jitter_cm_s']:.2f} cm/s   "
              f"closest {r['closest_pair_in_spacings']:.2f}   ({r['seconds']} s)", flush=True)

    record("reference: implicit, converged", lambda: implicit("exact", 0))
    for budget in BUDGETS:
        record(f"position-based fluids, B={budget}", lambda: pbf_small_steps(budget))
        record(f"NeDO 5 x {budget // 5}, B={budget}", lambda: implicit("nedo", budget // 5, network))
        record(f"L-BFGS 5 x {budget // 5}, B={budget}", lambda: implicit("lbfgs", budget // 5))
    for budget in (80, 160):
        record(f"position-based fluids, B={budget}", lambda: pbf_small_steps(budget))


if __name__ == "__main__":
    main()
