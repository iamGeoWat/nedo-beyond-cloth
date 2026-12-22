#!/usr/bin/env python
"""Why is the frictional heap still moving at 2 s? RMS speed over time, for XPBD (true static friction) and for the
implicit model with two widths of friction smoothing.

Historical: this ran on 2026-12-11 against the first friction model (smoothed below a sliding speed, G3.SLIDE), which
grains3d.py no longer contains. Its output is results/g3d_rest_check.log; it is the reason the model was replaced."""
raise SystemExit("g3d_rest_check.py needs the first friction model, which was replaced on 2026-12-11; see its log")
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import grains3d as G3
import probe as P
torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))
FRAMES = 300                      # 5 s


def speeds(vs):
    rms = [100 * float(np.sqrt((v ** 2).sum(-1).mean())) for v in vs]
    return "  ".join(f"{np.mean(rms[k:k + 30]):5.2f}" for k in range(0, len(rms), 30))


grains = G3.single()
xs, vs = G3.xpbd(grains.x[0].numpy(), grains.v[0].numpy(), float(grains.k[0]), 0.5, FRAMES, 60, "gs")
print("RMS speed (cm/s) per half second, 0 .. 5 s")
print("XPBD Gauss-Seidel, 60 passes          ", speeds(vs), flush=True)
for slide_speed in (0.01, 0.001):
    G3.SLIDE = slide_speed * G3.DT
    grains = G3.single()
    problem = G3.as_problem(grains, "heap")
    x, v, v_prev, out = problem.x0.clone(), problem.v0.clone(), None, []
    for _ in range(FRAMES):
        for _ in range(5):
            problem.edges_fn(x)
            step = P.Step(problem, x, v, v_prev)
            new, _ = P.lbfgs(step, step.start, 40, history=10)
            v_prev, v = v, (new - x) / problem.dt
            x = new
        out.append(v.numpy().copy())
    print(f"implicit, friction smoothed below {100 * slide_speed:g} cm/s", speeds(out), flush=True)
