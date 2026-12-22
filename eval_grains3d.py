#!/usr/bin/env python
"""The 3-D frictional gate (PREDICTIONS.md, addenda 6 and 6b): 300 spheres fall as a loose cloud and form a heap.

    python -I eval_grains3d.py reference [--seeds 0,1,2,3,4]   # converged implicit solution; seed 0 also without friction
    python -I eval_grains3d.py xpbd                            # XPBD small steps with friction, Jacobi and Gauss-Seidel
    python -I eval_grains3d.py network results/train/g3d_w16.pt
    python -I eval_grains3d.py lbfgs                           # L-BFGS given the network's number of gradients
    python -I eval_grains3d.py table [g3d_w16]                 # means over the seeds and the gate's verdict

Every run is 3 s at 60 frames a second, five implicit substeps a frame, and is stored once under its name in
results/grains3d/outcomes.json (the first, unsound version of the test is kept in results/grains3d/first_test/).
"""
import argparse
import fcntl
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import grains3d as G3
import probe as P
from nedo_net import History, MeshGraph, load_official

torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))   # keep the thread count low on a shared machine
OUT = os.path.join(HERE, "results", "grains3d")
FRAMES = 180
SEEDS = (0, 1, 2, 3, 4)
FRICTION = 0.5


def implicit(method, seed, updates=0, network=None, mu=FRICTION, truncate=True):
    """Implicit Euler at 1/300 s, five substeps a frame. method: "reference" (L-BFGS until the largest gradient
    component is below 1e-8 N, at most 400 evaluations), "nedo" (the network, `updates` per substep), "lbfgs"
    (`updates` evaluations per substep). Returns per-frame positions and velocities and the largest gradient
    component any substep was left with. The energy is summed over the listed pairs only (the same energy at a
    fraction of the work, see grains3d.potential_listed); the substeps that end with a touching pair the list
    missed are counted, and a run is exact only if that count is zero."""
    grains = G3.single(mu=mu, seed=seed)
    problem = G3.as_problem(grains, "heap", listed=True)
    x, v, v_prev = problem.x0.clone(), problem.v0.clone(), None
    history = History.zeros(x[None], network.initial_scale) if network is not None else None
    xs, vs, residual, started, evaluations, missed = [], [], 0.0, time.time(), 0, 0
    for frame in range(FRAMES):
        if method == "reference" and frame and frame % 30 == 0:       # the slow runs say where they are
            print(f"    seed {seed}, friction {mu:g}: {frame / 60:.1f} s simulated after {time.time() - started:.0f} s, RMS speed "
                  f"{100 * float(np.sqrt((vs[-1] ** 2).sum(-1).mean())):.3f} cm/s, residual {residual:.0e} N, "
                  f"{evaluations / (5 * frame):.0f} evaluations a substep", file=sys.stderr, flush=True)
        for _ in range(5):
            graph = MeshGraph(problem.edges_fn(x), len(x))
            step = P.Step(problem, x, v, v_prev)
            if method == "nedo":                 # truncate: True = every update (the gate), "end" = once, as in training
                each = truncate is True
                if each:
                    step.start = problem.truncate(x, step.start)
                _, history, new = P.nedo(network, step, graph, history, updates, truncate=problem.truncate if each else None)
                if truncate == "end":
                    new = problem.truncate(x, new)
            elif method == "lbfgs":
                new, _ = P.lbfgs(step, step.start, updates, history=5)
            else:
                trace = []
                new, _ = P.lbfgs(step, step.start, 400, history=20, tolerance=1e-8, record=trace)
                evaluations += len(trace) - 1
            if not torch.isfinite(new).all() or float(new.abs().max()) > 50:
                return None, None, {}
            missed += grains.unlisted_touch(new[None])
            residual = max(residual, float(step.value_grad(new)[1].abs().max()))
            v_prev, v = v, (new - x) / problem.dt
            x = new
        xs.append(x.numpy().copy())
        vs.append(v.numpy().copy())
    extra = {"residual_N": residual, "substeps_with_an_unlisted_contact": missed}
    if method == "reference":
        extra["evaluations_per_substep"] = round(evaluations / (5 * FRAMES), 1)
    return xs, vs, extra


def xpbd(mode, budget, seed):
    grains = G3.single(seed=seed)
    xs, vs = G3.xpbd(grains.x[0].numpy(), grains.v[0].numpy(), float(grains.k[0]), FRICTION, FRAMES, budget, mode)
    return xs, vs, {}


def load():
    path = os.path.join(OUT, "outcomes.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def record(name, runner):
    os.makedirs(OUT, exist_ok=True)
    if name in load():
        return
    t0 = time.time()
    xs, vs, extra = runner()
    row = G3.outcomes(xs, vs)
    row.update(extra)
    row["seconds"] = round(time.time() - t0, 1)
    if xs is not None:
        speed = [100 * float(np.sqrt((v ** 2).sum(-1).mean())) for v in vs]
        row["speed_cm_s"] = [round(float(np.mean(speed[k:k + 30])), 4) for k in range(0, len(speed), 30)]   # per half second
        np.save(os.path.join(OUT, name.replace(" ", "_").replace(",", "").replace("=", "") + "_final.npy"), xs[-1])
    with open(os.path.join(OUT, "outcomes.lock"), "w") as lock:      # another chain of runs may be storing its own
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = load()
        results[name] = row
        json.dump(results, open(os.path.join(OUT, "outcomes.json"), "w"), indent=1)
    show(name, row)


def show(name, r):
    if not r.get("finite", True):
        print(f"{name:40s} blew up", flush=True)
        return
    print(f"{name:40s} height {r['height_cm']:5.2f} cm   runout {r['runout_cm']:6.2f} cm   jitter {r['jitter_cm_s']:7.3f} cm/s   "
          f"deepest core gap {r['deepest_core_gap_mm']:+6.2f} mm   ({r.get('seconds', 0):.0f} s"
          + (f", residual {r['residual_N']:.0e} N" if "residual_N" in r else "")
          + (f", {r['substeps_with_an_unlisted_contact']} SUBSTEPS WITH AN UNLISTED CONTACT" if r.get("substeps_with_an_unlisted_contact") else "")
          + ")", flush=True)


# ---------------------------------------------------------------- the table and the verdict

def group(results, prefix):
    """The five seeds of one method, or None while some are missing."""
    rows = [results.get(f"{prefix}, seed {seed}") for seed in SEEDS]
    return rows if all(row is not None for row in rows) else None


def column(rows, key):
    return np.array([row[key] if row.get("finite", True) else np.nan for row in rows])


def summary(name, rows):
    if not all(row.get("finite", True) for row in rows):
        return f"{name:36s} blew up in {sum(not row.get('finite', True) for row in rows)} of {len(rows)} seeds"
    h, r, j = column(rows, "height_cm"), column(rows, "runout_cm"), column(rows, "jitter_cm_s")
    return (f"{name:36s} height {h.mean():5.2f} +- {h.std(ddof=1):4.2f} cm   runout {r.mean():5.2f} +- {r.std(ddof=1):4.2f} cm   "
            f"jitter {j.mean():6.3f} cm/s   worst core gap {column(rows, 'deepest_core_gap_mm').min():+5.2f} mm   "
            f"{np.mean([row['seconds'] for row in rows]):5.0f} s a run")


def better(ours, theirs):
    """A win has to show in the mean and in at least 4 of the 5 seeds (smaller is better)."""
    return bool(np.all(np.isfinite(ours)) and ours.mean() < theirs.mean() and (ours < theirs).sum() >= 4)


def shape_error(rows, target):
    height, runout = column(target, "height_cm").mean(), column(target, "runout_cm").mean()
    return np.abs(column(rows, "height_cm") - height) / height + np.abs(column(rows, "runout_cm") - runout) / runout


def table(tag):
    results = load()
    names = ["reference, friction 0.5"] + [f"XPBD jacobi, B={b}" for b in (20, 60, 100)] + [f"XPBD gs, B={b}" for b in (20, 60, 320)]
    names += [f"{tag}, 5 x {u}" for u in (2, 4, 8)] + [f"{tag}, 5 x 4, no truncation"]
    names += [f"{tag}, 5 x {u}, truncation at the end" for u in (4, 8)] + [f"L-BFGS, 5 x {u}" for u in (4, 8)]
    groups = {name: group(results, name) for name in names}
    for name, rows in groups.items():
        print(summary(name, rows) if rows else f"{name:36s} (not all seeds have run)")
    free = results.get("reference, no friction, seed 0")
    if free:
        show("reference, no friction, seed 0", free)
    reference, limit, ours = groups["reference, friction 0.5"], groups["XPBD gs, B=320"], groups[f"{tag}, 5 x 4"]
    print()
    if not (reference and free):
        return print("part A: the reference runs are not complete")
    height, runout, jitter = (column(reference, key).mean() for key in ("height_cm", "runout_cm", "jitter_cm_s"))
    a = bool(jitter < 1.0 and height >= 6.0 and free["height_cm"] < 4.0)
    print(f"part A (the test is sound): {'holds' if a else 'FAILS'}   reference jitter {jitter:.3f} cm/s (below 1), height "
          f"{height:.2f} cm (at least 6), without friction {free['height_cm']:.2f} cm (below 4)")
    if not ours:
        return print("part B: the network runs are not complete")
    whole = all(row.get("finite", True) for row in ours)
    if whole:
        h, r, j = (column(ours, key).mean() for key in ("height_cm", "runout_cm", "jitter_cm_s"))
        gap = column(ours, "deepest_core_gap_mm").min()
        b = bool(gap >= 0 and abs(h - height) <= 0.1 * height and abs(r - runout) <= 0.1 * runout and j < 2.0)
        print(f"part B (it works): {'holds' if b else 'FAILS'}   height {h:.2f} cm ({100 * (h / height - 1):+.1f}%, within 10), runout "
              f"{r:.2f} cm ({100 * (r / runout - 1):+.1f}%, within 10), jitter {j:.3f} cm/s (below 2), worst core gap {gap:+.2f} mm (no overlap)")
    else:
        b = False
        print("part B (it works): FAILS   the network blew up")
    c = whole and bool(limit)
    for budget in (60, 100):
        theirs = groups[f"XPBD jacobi, B={budget}"]
        if not (whole and limit and theirs):
            print(f"part C against XPBD Jacobi {budget}: cannot be judged (runs missing or blown up)")
            c = False
            continue
        shape = [better(shape_error(ours, target), shape_error(theirs, target)) for target in (reference, limit)]
        overlap = bool(column(ours, "deepest_core_gap_mm").min() >= 0 and column(theirs, "deepest_core_gap_mm").min() < 0)
        still = better(column(ours, "jitter_cm_s"), column(theirs, "jitter_cm_s"))
        wins = int(all(shape)) + int(overlap) + int(still)
        c = c and wins >= 2
        print(f"part C against XPBD Jacobi {budget}: {wins} of 3   shape error against the reference "
              f"{shape_error(ours, reference).mean():.3f} vs {shape_error(theirs, reference).mean():.3f} ({'win' if shape[0] else 'no win'}), "
              f"against XPBD's limit {shape_error(ours, limit).mean():.3f} vs {shape_error(theirs, limit).mean():.3f} "
              f"({'win' if shape[1] else 'no win'});  overlap: {'win' if overlap else 'tie or loss'};  jitter "
              f"{column(ours, 'jitter_cm_s').mean():.3f} vs {column(theirs, 'jitter_cm_s').mean():.3f} cm/s ({'win' if still else 'no win'})")
    print(f"part C (it pays): {'holds' if c else 'FAILS'}")
    print(f"THE GATE: {'PASSED' if a and b and c else 'NOT PASSED'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("reference", "xpbd", "network", "lbfgs", "table"))
    parser.add_argument("target", nargs="?", default="g3d_w16")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if args.task == "reference":
        for seed in seeds:
            record(f"reference, friction 0.5, seed {seed}", lambda: implicit("reference", seed))
            if seed == 0:
                record("reference, no friction, seed 0", lambda: implicit("reference", 0, mu=0.0))
    elif args.task == "xpbd":
        for mode, budget in (("jacobi", 60), ("jacobi", 100), ("gs", 320), ("jacobi", 20), ("gs", 20), ("gs", 60)):   # the gate's first
            for seed in seeds:
                record(f"XPBD {mode}, B={budget}, seed {seed}", lambda: xpbd(mode, budget, seed))
    elif args.task == "network":
        network = load_official(args.target)
        tag = os.path.splitext(os.path.basename(args.target))[0]
        for updates in (4, 2, 8):
            for seed in seeds:
                record(f"{tag}, 5 x {updates}, seed {seed}", lambda: implicit("nedo", seed, updates, network))
        for seed in seeds:
            record(f"{tag}, 5 x 4, no truncation, seed {seed}", lambda: implicit("nedo", seed, 4, network, truncate=False))
        for updates in (4, 8):
            for seed in seeds:
                record(f"{tag}, 5 x {updates}, truncation at the end, seed {seed}",
                       lambda: implicit("nedo", seed, updates, network, truncate="end"))
    elif args.task == "lbfgs":
        for updates in (4, 8):
            for seed in seeds:
                record(f"L-BFGS, 5 x {updates}, seed {seed}", lambda: implicit("lbfgs", seed, updates))
    else:
        table(args.target)


if __name__ == "__main__":
    main()
