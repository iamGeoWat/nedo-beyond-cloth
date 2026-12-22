#!/usr/bin/env python
"""Zero-shot probe: the released NeDO network as the update rule on energies it was not trained on.

    python -I probe.py [substring of problem names ...]

For every problem it reports the relative energy gap r_k = (G_k - G*) / (G_0 - G*) after k updates, for NeDO and
for classical methods given the same number of gradient-sized evaluations. Predictions are in PREDICTIONS.md.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)            # -I drops the script directory; only my own code lives here

import torch

from nedo_net import History, MeshGraph, load_official
from problems import all_problems

torch.set_num_threads(4)
F64 = torch.float64
CHECKPOINT = os.path.join(HERE, "third_party", "nedo_official", "nedo_2026-12-05.pt")
BUDGETS = (5, 10, 20, 40)
STATIC_BUDGETS = (40, 100, 300)
ITERS_PER_STEP = 10                 # NeDO updates per time step while its history warms up
WARMUP_STEPS = 30
PROBE_STEPS = (30, 35, 40, 45, 50)


# ---------------------------------------------------------------- one minimisation problem

class Step:
    """G over the free vertices of one implicit step (or of a static problem)."""

    def __init__(self, problem, x_t, v_t, v_prev=None):
        self.p = problem
        self.pinned = problem.pinned
        self.free = (~problem.pinned).nonzero().flatten()
        self.base = x_t.clone()
        if problem.dt is None:
            self.y = None
            self.start = x_t.clone()
        else:
            self.y = x_t + problem.dt * v_t
            self.y[self.pinned] = x_t[self.pinned]
            self.start = self.y.clone()
            share = torch.ones(len(x_t), dtype=F64)
            if problem.adaptive_start and v_prev is not None:     # gravity only where the vertex was falling
                share = (-(v_t[:, 1] - v_prev[:, 1]) / problem.dt / problem.gravity).clamp(0, 1)
            self.start[self.free, 1] -= problem.dt ** 2 * problem.gravity * share[self.free]

    def G(self, x):
        total = self.p.potential(x)
        if self.y is not None:
            total = total + (self.p.mass[:, None] * (x - self.y) ** 2).sum() / (2 * self.p.dt ** 2)
        return total

    def value_grad(self, x):
        x = x.detach().requires_grad_(True)
        value = self.G(x)
        (grad,) = torch.autograd.grad(value, x)
        return float(value), grad.detach().masked_fill(self.pinned[:, None], 0)

    def full(self, z):
        return self.base.index_copy(0, self.free, z.reshape(-1, 3))

    def hessian(self, x):
        """Dense Hessian over the free coordinates."""
        z = x[self.free].reshape(-1).clone()
        fn = lambda q: self.G(self.full(q))
        try:
            return torch.func.hessian(fn)(z)
        except Exception:
            return torch.autograd.functional.hessian(fn, z)


def lbfgs(step, x_start, max_evals, history=10, record=None, tolerance=1e-13):
    """torch L-BFGS with a strong-Wolfe line search; every closure call counts as one evaluation. It stops early
    once the largest gradient component is below `tolerance`."""
    z = x_start[step.free].clone().requires_grad_(True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=max_evals, max_eval=max_evals, history_size=history,
                            tolerance_grad=tolerance, tolerance_change=1e-16, line_search_fn="strong_wolfe")
    best = [float(step.G(x_start))]

    def closure():
        opt.zero_grad()
        value = step.G(step.full(z))
        value.backward()
        v = float(value.detach())
        best.append(min(best[-1], v) if math.isfinite(v) else best[-1])
        return value

    try:
        opt.step(closure)
    except Exception:
        pass
    if record is not None:
        record.extend(best)
    return step.full(z.detach()), best[-1]


def reference(step, rounds=6):
    """Converged minimum of the step problem."""
    x, value = step.start.clone(), None
    for _ in range(rounds):
        x, new = lbfgs(step, x, 600, history=30)
        if value is not None and abs(value - new) <= 1e-14 * max(1.0, abs(new)):
            break
        value = new
    return x, float(step.G(x))


def nedo(network, step, graph, history, iterations, snapshot_at=None, truncate=None):
    """Run the learned optimizer. Returns the energies after every update, the history kept for the next time step,
    and the iterate at `snapshot_at`."""
    x = step.start.clone()
    values = [float(step.G(x))]
    kept, kept_x = None, None
    for k in range(iterations):
        _, grad = step.value_grad(x)
        if not torch.isfinite(grad).all():
            values += [math.inf] * (iterations - k)
            break
        natural = getattr(network, "natural", False)
        if natural:
            network.unit = (step.p.dt ** 2 / step.p.mass)[None, :, None]
        update, history = network(grad[None], history, step.pinned, graph)
        move = update[0] if step.p.update_mask is None else update[0] * step.p.update_mask
        new = x + move
        new[step.pinned] = x[step.pinned]
        if truncate is not None:
            new = truncate(x, new)
        history.last_update = ((new - x)[None] / network.last_factor.clamp_min(1e-300)) if natural else (new - x)[None]
        x = new
        values.append(float(step.G(x)))
        if snapshot_at is not None and k + 1 == snapshot_at:
            kept, kept_x = history.clone(), x.clone()
    return values, (kept if kept is not None else history), (kept_x if kept_x is not None else x)


# ---------------------------------------------------------------- classical baselines (convex step problems)

def spectral(step, x):
    h = step.hessian(x)
    h = 0.5 * (h + h.T)
    diag = h.diagonal().clamp_min(1e-12 * h.diagonal().abs().max())
    scaled = h / (diag.sqrt()[:, None] * diag.sqrt()[None, :])
    eig_h = torch.linalg.eigvalsh(h)
    eig_s = torch.linalg.eigvalsh(scaled)
    return h, diag, eig_h, eig_s


def run_first_order(step, x_start, iterations, direction):
    """x <- x + direction(k, x, grad, previous_step): methods that use one gradient per iteration."""
    x, values, previous = x_start.clone(), [float(step.G(x_start))], torch.zeros_like(x_start)
    for k in range(iterations):
        _, grad = step.value_grad(x)
        move = direction(grad, previous)
        x, previous = x + move, move
        v = float(step.G(x))
        values.append(v if math.isfinite(v) else math.inf)
        if not math.isfinite(v):
            values += [math.inf] * (iterations - k - 1)
            break
    return values


def newton_pcg(step, x_start, iterations, restart=10):
    """Inexact Newton: Jacobi-preconditioned CG on the linearised system, re-linearised every `restart` iterations.
    One CG iteration (one Hessian-vector product) counts as one evaluation."""
    x, values = x_start.clone(), [float(step.G(x_start))]
    while len(values) <= iterations:
        h = step.hessian(x)
        h = 0.5 * (h + h.T)
        diag = h.diagonal().clamp_min(1e-12 * h.diagonal().abs().max())
        _, grad = step.value_grad(x)
        b = -grad[step.free].reshape(-1)
        p, r = torch.zeros_like(b), b.clone()
        zvec = r / diag
        d, rz = zvec.clone(), (r * zvec).sum()
        for _ in range(restart):
            hd = h @ d
            curvature = (d * hd).sum()
            if curvature <= 0 or rz <= 0:
                break
            alpha = rz / curvature
            p, r = p + alpha * d, r - alpha * hd
            zvec = r / diag
            rz_new = (r * zvec).sum()
            d, rz = zvec + (rz_new / rz) * d, rz_new
            trial = x.index_add(0, step.free, p.reshape(-1, 3))
            values.append(float(step.G(trial)))
            if len(values) > iterations:
                break
        scale = 1.0
        trial = x.index_add(0, step.free, p.reshape(-1, 3))
        while float(step.G(trial)) > float(step.G(x)) and scale > 1e-6:   # safeguard for strongly nonlinear steps
            scale *= 0.5
            trial = x.index_add(0, step.free, scale * p.reshape(-1, 3))
        if torch.equal(trial, x):
            values += [values[-1]] * (iterations + 1 - len(values))
            break
        x = trial
    return values[: iterations + 1]


def classical(step, iterations):
    """Energies after every evaluation for gradient descent, Jacobi, Jacobi with optimal momentum, Newton-PCG, L-BFGS."""
    x0 = step.start
    h, diag, eig_h, eig_s = spectral(step, x0)
    out = {"info": {"condition_jacobi": float(eig_s[-1] / eig_s[0]) if eig_s[0] > 0 else math.inf,
                    "min_eig": float(eig_h[0])}}
    if step.y is not None:
        inertia = (step.p.mass[step.free] / step.p.dt ** 2).repeat_interleave(3)
        out["info"]["inertia_share"] = float(inertia.sum() / h.diagonal().sum())
    dinv = torch.zeros_like(x0)
    dinv[step.free] = (1.0 / diag).reshape(-1, 3)
    lmax = float(eig_h[-1])
    out["gd"] = run_first_order(step, x0, iterations, lambda g, prev: -g / lmax)
    smax, smin = float(eig_s[-1]), float(eig_s[0])
    out["jacobi"] = run_first_order(step, x0, iterations, lambda g, prev: -dinv * g / smax)
    if smin > 0:
        a = 4.0 / (math.sqrt(smax) + math.sqrt(smin)) ** 2
        b = ((math.sqrt(smax) - math.sqrt(smin)) / (math.sqrt(smax) + math.sqrt(smin))) ** 2
        out["jacobi_momentum"] = run_first_order(step, x0, iterations, lambda g, prev: -a * dinv * g + b * prev)
    out["newton_pcg"] = newton_pcg(step, x0, iterations)
    trace = []
    lbfgs(step, x0, iterations, history=5, record=trace)
    out["lbfgs"] = (trace + [trace[-1]] * (iterations + 1))[: iterations + 1]
    return out


# ---------------------------------------------------------------- experiments

def gaps(values, g_star, budgets):
    g0 = values[0]
    span = max(g0 - g_star, 1e-300)
    return {k: (max((values[min(k, len(values) - 1)] - g_star) / span, 1e-12)
                if math.isfinite(values[min(k, len(values) - 1)]) else math.inf) for k in budgets}


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def run_dynamic(network, problem):
    """Follow the converged trajectory; at the probe steps compare everything on the same step problem."""
    x_t, v_t = problem.x0.clone(), problem.v0.clone()
    history = History.zeros(x_t[None], network.initial_scale)
    graph = MeshGraph(problem.edges, len(x_t))
    per_method, infos, v_prev = {}, [], None
    for index in range(max(PROBE_STEPS) + 1):
        if problem.edges_fn is not None:
            graph = MeshGraph(problem.edges_fn(x_t), len(x_t))
        step = Step(problem, x_t, v_t, v_prev)
        x_star, g_star = reference(step)
        probe = index in PROBE_STEPS
        values, history, _ = nedo(network, step, graph, history, max(BUDGETS) if probe else ITERS_PER_STEP,
                                  snapshot_at=ITERS_PER_STEP)
        if probe:
            curves = classical(step, max(BUDGETS))
            infos.append(curves.pop("info"))
            infos[-1]["span_over_energy"] = (values[0] - g_star) / max(abs(g_star), 1e-300)
            curves["nedo"] = values
            if problem.xpbd is not None:
                for mode in ("gs", "jacobi"):
                    iterates = problem.xpbd(x_t, v_t, max(BUDGETS), mode)
                    curves["xpbd_" + mode] = [values[0]] + [float(step.G(x)) for x in iterates]
            if problem.active is not None:
                infos[-1]["active_contacts"] = problem.active(x_star)
            g_best = min([g_star] + [min(v) for v in curves.values()])
            for name, curve in curves.items():
                per_method.setdefault(name, []).append(gaps(curve, g_best, BUDGETS))
        v_prev, v_t = v_t, (x_star - x_t) / problem.dt
        x_t = x_star
    summary = {name: {k: median([g[k] for g in runs]) for k in BUDGETS} for name, runs in per_method.items()}
    info = {key: median([i[key] for i in infos]) for key in infos[0]}
    return summary, info


def run_closed_loop(network, problem, iterations, steps=60, truncate=False):
    """NeDO alone drives the simulation. Gap left at the end of each step, and whether it blows up."""
    x_t, v_t = problem.x0.clone(), problem.v0.clone()
    history = History.zeros(x_t[None], network.initial_scale)
    graph = MeshGraph(problem.edges, len(x_t))
    left, v_prev, smallest = [], None, math.inf
    for index in range(steps):
        if problem.edges_fn is not None:
            graph = MeshGraph(problem.edges_fn(x_t), len(x_t))
        step = Step(problem, x_t, v_t, v_prev)
        if truncate:
            step.start = problem.truncate(x_t, step.start)
        values, history, x_new = nedo(network, step, graph, history, iterations,
                                      truncate=problem.truncate if truncate else None)
        if problem.core_gap is not None:
            smallest = min(smallest, problem.core_gap(x_new))
        if not all(math.isfinite(v) for v in values) or float(x_new.abs().max()) > 10.0:
            return {"blew_up_at_step": index, "median_gap": math.inf, "worst_gap": math.inf,
                    "smallest_core_gap": smallest}
        if index >= 20 and index % 5 == 0:
            _, g_star = reference(step)
            left.append(gaps(values, min(g_star, min(values)), (iterations,))[iterations])
        v_prev, v_t = v_t, (x_new - x_t) / problem.dt
        x_t = x_new
    out = {"blew_up_at_step": None, "median_gap": median(left), "worst_gap": max(left)}
    if problem.core_gap is not None:
        out["smallest_core_gap"] = smallest
    return out


def run_static(network, problem):
    step = Step(problem, problem.x0, problem.v0)
    graph = MeshGraph(problem.edges, len(problem.x0))
    budget = max(STATIC_BUDGETS)
    values, _, _ = nedo(network, step, graph, History.zeros(problem.x0[None], network.initial_scale), budget)
    curves = classical(step, budget)
    info = curves.pop("info")
    curves["nedo"] = values
    _, g_long = lbfgs(step, step.start, 6000, history=30)
    g_best = min([g_long] + [min(v) for v in curves.values()])
    return {name: gaps(curve, g_best, STATIC_BUDGETS) for name, curve in curves.items()}, info


def main():
    wanted = sys.argv[1:]
    network = load_official(CHECKPOINT)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out_path = os.path.join(HERE, "results", os.environ.get("PROBE_OUT", "probe.json"))
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for problem in all_problems():
        if wanted and not any(w in problem.name for w in wanted):
            continue
        t0 = time.time()
        if problem.dt is None:
            summary, info = run_static(network, problem)
            entry = {"kind": "static", "gaps": summary, "info": info}
        else:
            summary, info = run_dynamic(network, problem)
            entry = {"kind": "dynamic", "gaps": summary, "info": info,
                     "closed_loop": {str(k): run_closed_loop(network, problem, k) for k in (5, 10)}}
            if problem.truncate is not None:
                entry["closed_loop_truncated"] = {str(k): run_closed_loop(network, problem, k, truncate=True)
                                                  for k in (5, 10)}
        entry["seconds"] = round(time.time() - t0, 1)
        results[problem.name] = entry
        json.dump(results, open(out_path, "w"), indent=1)
        print(f"\n== {problem.name}  ({entry['seconds']} s)  " + "  ".join(f"{k}={v:.3g}" for k, v in info.items()))
        for name, row in summary.items():
            print(f"   {name:16s} " + "  ".join(f"r_{k}={v:.2e}" for k, v in row.items()))
        for key in ("closed_loop", "closed_loop_truncated"):
            for k, c in entry.get(key, {}).items():
                print(f"   {key}, {k} updates per step: {c}")


if __name__ == "__main__":
    main()
