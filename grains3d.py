"""3-D frictional spheres without rotation, batched and dense: the physics shared by training and evaluation.

One time step is implicit Euler: minimise  inertia + contact penalty + friction potential + gravity.
Friction is the standard model of granular simulation (Cundall and Strack): every contact carries a tangential
spring that holds until its force reaches the Coulomb limit and slides beyond it. The spring's elongation is
remembered from step to step; the limit uses the normal force at the start of the step, so every step is still one
minimisation problem. (First version, 2026-12-11 morning: friction smoothed to zero below 1 cm/s, as in the released
NeDO cloth code. A heap then creeps at about that speed and never rests, so it was replaced.)
"""
import math

import numpy as np
import torch

from problems import Problem

F64 = torch.float64
RS, RC, MASS, DT, GRAVITY = 0.010, 0.009, 2e-3, 1.0 / 300.0, 9.81
TANGENT = 0.5              # stiffness of the tangential (friction) spring as a fraction of the contact stiffness


def capped_spring(z, stiffness, cap):
    """Energy of a spring stretched by the vector z (..., 3) whose force cannot exceed `cap`: quadratic while it
    holds, linear once it slides. Zero when cap is zero."""
    square = z.square().sum(-1)
    length = (square + 1e-30).sqrt()
    limit = cap / stiffness
    return torch.where(length <= limit, 0.5 * stiffness * square, cap * length - 0.5 * cap * limit)


def cloud(shape, generator, pitch=2.6, jitter=0.5, lift=2.0):
    """A loose cloud of spheres above the floor: an a x b base, h layers lattice with spacing `pitch` radii, every
    sphere displaced by up to `jitter` / 2 radii along each axis (so none overlap while pitch - jitter > 2), the
    lowest layer `lift` radii above the floor. A tidy lattice column is useless as a test: spheres that cannot
    rotate stand on each other like a pillar and never collapse."""
    a, b, h = shape
    ix, iy, iz = torch.meshgrid(torch.arange(a, dtype=F64), torch.arange(h, dtype=F64), torch.arange(b, dtype=F64),
                                indexing="ij")
    x = torch.stack(((ix - (a - 1) / 2) * pitch * RS, (lift + iy * pitch) * RS, (iz - (b - 1) / 2) * pitch * RS),
                    dim=-1).reshape(-1, 3)
    return x + jitter * RS * (torch.rand(len(x), 3, generator=generator, dtype=F64) - 0.5)


class Grains:
    """E independent piles of N spheres as dense tensors. `half` is the half-width of a square box (inf = open floor)."""
    REACH = 4.0        # pairs closer than this many radii at the start of a step are listed as candidates for contact

    def __init__(self, x, v, k, mu, half):
        self.x, self.v, self.v_prev = x.clone(), v.clone(), v.clone()
        self.k, self.mu, self.half = k.clone(), mu.clone(), half.clone()
        self.E, self.N = x.shape[:2]
        self.eye = torch.eye(self.N, dtype=x.dtype, device=x.device)[None]
        self.spring = torch.zeros(self.E, self.N, self.N, 3, dtype=x.dtype, device=x.device)     # friction springs, pairs
        self.spring_floor = torch.zeros(self.E, self.N, 3, dtype=x.dtype, device=x.device)       # ... and with the floor
        self.start = None
        self.begin_step()

    def separation(self, x):
        diff = x[:, :, None, :] - x[:, None, :, :]
        return diff, (diff.square().sum(-1) + self.eye).sqrt()          # the diagonal reads 1 m: never in contact

    def begin_step(self):
        """Take the step that just ended (from `start` to `x`) into the friction springs, then freeze what the coming
        step lags (start positions, contact normals, normal forces) and what the truncation needs (the candidate
        pairs and each sphere's travel budget). Calling it again without moving the spheres changes nothing."""
        if self.start is not None:                 # only contacts that carried friction during the step stretch
            pairs, floor = self.stretch(self.x)
            self.spring = torch.where((self.lam > 0)[..., None], pairs, self.spring)
            self.spring_floor = torch.where((self.lam_floor > 0)[..., None], floor, self.spring_floor)
        diff, d = self.separation(self.x)
        self.start = self.x.clone()
        self.normal = diff / d[..., None]
        self.lam = self.k[:, None, None] * (2 * RS - d).clamp_min(0)
        self.lam_floor = self.k[:, None] * (RS - self.x[..., 1]).clamp_min(0)
        tangential = self.spring - (self.spring * self.normal).sum(-1, keepdim=True) * self.normal
        self.spring = self.slip(tangential, self.mu[:, None, None] * self.lam)       # Coulomb limit at the new normal force
        self.spring_floor = self.slip(self.spring_floor, self.mu[:, None] * self.lam_floor)
        self.near = d < self.REACH * RS
        self.touching = d < 2.2 * RS
        self.listed = None
        self.budget = torch.full((self.E, self.N), (4 * RS - 2 * RC) / 2, dtype=self.x.dtype, device=self.x.device)

    def stretch(self, x):
        """Friction springs' elongation if the spheres are at x: what was remembered plus the tangential slip
        since the start of the step. Returns (pairs (E, N, N, 3), floor (E, N, 3))."""
        move = x - self.start
        relative = move[:, :, None, :] - move[:, None, :, :]
        tangential = relative - (relative * self.normal).sum(-1, keepdim=True) * self.normal
        horizontal = move * torch.tensor([1.0, 0.0, 1.0], dtype=x.dtype, device=x.device)
        return self.spring + tangential, self.spring_floor + horizontal

    def slip(self, z, cap):
        """A spring longer than the Coulomb limit has slid: shorten it to the limit. No contact, no spring."""
        stiffness = TANGENT * self.k.reshape(-1, *([1] * (z.dim() - 2)))
        length = z.norm(dim=-1)
        return z * (cap / (stiffness * length).clamp_min(1e-30)).clamp(max=1.0)[..., None]

    def potential(self, x):
        """Everything except inertia, per pile: contact, walls, friction, gravity. All N x N pairs are looked at."""
        k, mu = self.k, self.mu
        _, d = self.separation(x)
        energy = 0.25 * k * (2 * RS - d).clamp_min(0).square().sum(dim=(1, 2))
        pairs, _ = self.stretch(x)
        energy = energy + 0.5 * capped_spring(pairs, TANGENT * k[:, None, None], mu[:, None, None] * self.lam).sum(dim=(1, 2))
        return energy + self.own_terms(x)

    def own_terms(self, x):
        """The terms every sphere has by itself: floor, walls, friction with the floor, gravity."""
        k, mu = self.k, self.mu
        energy = 0.5 * k * (RS - x[..., 1]).clamp_min(0).square().sum(1)
        if torch.isfinite(self.half).any():
            for axis in (0, 2):
                wall = (RS - (self.half[:, None] - x[..., axis].abs())).clamp_min(0)
                energy = energy + 0.5 * k * torch.nan_to_num(wall, posinf=0.0).square().sum(1)
        floor = self.spring_floor + (x - self.start) * torch.tensor([1.0, 0.0, 1.0], dtype=x.dtype, device=x.device)
        energy = energy + capped_spring(floor, TANGENT * k[:, None], mu[:, None] * self.lam_floor).sum(1)
        return energy + GRAVITY * MASS * x[..., 1].sum(1)

    def potential_listed(self, x):
        """The same energy from the listed pairs only (closer than REACH radii at the start of the step): a tenth of
        the work for a heap of 300. It equals `potential` as long as no unlisted pair touches; see `unlisted_touch`."""
        if self.listed is None:
            e, i, j = torch.nonzero(torch.triu(self.near, diagonal=1), as_tuple=True)
            self.listed = (e, i, j, self.normal[e, i, j], self.spring[e, i, j], (self.mu[:, None, None] * self.lam)[e, i, j])
        e, i, j, normal, spring, cap = self.listed
        k = self.k[e]
        d = (x[e, i] - x[e, j]).square().sum(-1).sqrt()
        move = x - self.start
        slide = move[e, i] - move[e, j]
        slide = slide - (slide * normal).sum(-1, keepdim=True) * normal
        each = 0.5 * k * (2 * RS - d).clamp_min(0).square() + capped_spring(spring + slide, TANGENT * k, cap)
        return torch.zeros(self.E, dtype=x.dtype, device=x.device).index_add(0, e, each) + self.own_terms(x)

    def unlisted_touch(self, x):
        """True if two spheres that are not on this step's list touch at x (the listed energy would then be wrong)."""
        _, d = self.separation(x)
        return bool(((d < 2 * RS) & ~self.near).any())

    def objective(self, x, y, listed=False):
        potential = self.potential_listed if listed else self.potential
        return MASS * (x - y).square().sum(dim=(1, 2)) / (2 * DT ** 2) + potential(x)

    def predict(self):
        """(y, start): the inertial target, and the first guess with gravity only where the sphere was falling."""
        y = self.x + DT * self.v
        share = (-(self.v[..., 1] - self.v_prev[..., 1]) / DT / GRAVITY).clamp(0, 1)
        start = y.clone()
        start[..., 1] -= DT ** 2 * GRAVITY * share
        return y, start

    def adjacency(self):
        near = self.touching.to(torch.float32) + self.eye.to(torch.float32)
        return near / near.sum(-1, keepdim=True)

    def truncate(self, old, new):
        """Limit a move so that no hard cores can overlap: each sphere goes at most 0.45 of its smallest core gap, and
        at most its remaining travel budget for the step (which covers pairs that are not on the candidate list)."""
        _, d = self.separation(old)
        gap = torch.where(self.near, (d - 2 * RC).clamp_min(0) / 2, torch.full_like(d, math.inf))
        bound = gap.min(dim=-1).values
        bound = torch.minimum(bound, (old[..., 1] - RC).clamp_min(0))
        for axis in (0, 2):
            bound = torch.minimum(bound, (self.half[:, None] - old[..., axis].abs() - RC).clamp_min(0))
        bound = torch.minimum(bound, self.budget)
        move = new - old
        move = move * (0.9 * bound / move.norm(dim=-1).clamp_min(1e-30)).clamp(max=1.0)[..., None]
        self.budget = self.budget - move.norm(dim=-1)
        return old + move

    def advance(self, new):
        self.v_prev = self.v
        self.v = (new - self.x) / DT
        self.x = new
        self.begin_step()

    def core_gap(self, x):
        _, d = self.separation(x)
        gap = torch.minimum((d - 2 * RC).amin(dim=(1, 2)), (x[..., 1] - RC).amin(dim=1))
        for axis in (0, 2):
            gap = torch.minimum(gap, (self.half[:, None] - x[..., axis].abs() - RC).amin(dim=1))
        return gap


def single(shape=(5, 12, 5), stiffness_number=25.0, mu=0.5, seed=0, half=math.inf):
    """One test case: 300 spheres falling as a loose cloud (5 x 5 base, 12 layers) onto an open floor."""
    generator = torch.Generator().manual_seed(seed)
    a, h, b = shape
    x = cloud((a, b, h), generator)[None]
    v = torch.zeros_like(x)
    v[..., [0, 2]] = 0.02 * torch.randn(x.shape[1], 2, generator=generator, dtype=F64)
    one = torch.ones(1, dtype=F64)
    return Grains(x, v, stiffness_number * MASS / DT ** 2 * one, mu * one, half * one)


def as_problem(grains, name, listed=False):
    """Wrap a single pile as a problems.Problem so the existing solve loops (probe.Step, probe.nedo, ...) apply.
    The loops call edges_fn(x_t) at the start of every step; that is where the friction springs take in the step
    that ended at x_t and the lagged state is refreshed. listed=True uses the cheaper energy over listed pairs."""
    assert grains.E == 1
    potential = grains.potential_listed if listed else grains.potential

    def edges_fn(x_t):
        grains.x = x_t[None].clone()
        grains.begin_step()
        i, j = torch.nonzero(torch.triu(grains.touching[0], diagonal=1), as_tuple=True)
        return torch.stack((i, j), dim=1)

    problem = Problem(name, grains.x[0].clone(), grains.v[0].clone(), torch.full((grains.N,), MASS, dtype=F64),
                      torch.zeros(grains.N, dtype=torch.bool), edges_fn(grains.x[0]),
                      lambda x: potential(x[None])[0], DT, gravity=GRAVITY, edges_fn=edges_fn,
                      adaptive_start=True, truncate=lambda old, new: grains.truncate(old[None], new[None])[0],
                      core_gap=lambda x: float(grains.core_gap(x[None])[0]))
    return problem


# ---------------------------------------------------------------- the incumbent: XPBD small steps with friction

def xpbd(x, v, k, mu, frames, substeps, mode, frame=1.0 / 60.0):
    """XPBD (compliance 1 / k) with position-based Coulomb friction, `substeps` per frame, one pass each.
    mode "jacobi": all contacts from the same positions, corrections averaged per sphere. mode "gs": one at a time.
    Open floor. Returns per-frame positions and velocities."""
    x, v = x.copy(), v.copy()
    count = len(x)
    h, w = frame / substeps, 1.0 / MASS
    alpha = 1.0 / (k * h * h)
    iu = np.triu_indices(count, 1)
    xs, vs = [], []
    for _ in range(frames):
        for sub in range(substeps):
            keep = np.linalg.norm(x[iu[0]] - x[iu[1]], axis=1) < 2.6 * RS      # candidates, every substep: a pair
            pi, pj = iu[0][keep], iu[1][keep]                                   # outside it cannot touch within one
            v[:, 1] -= h * GRAVITY
            p = x + h * v
            if mode == "jacobi":
                d = p[pi] - p[pj]
                dist = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
                n = d / dist[:, None]
                depth = np.where(dist < 2 * RS, (2 * RS - dist) / (2 * w + alpha) * 2 * w, 0.0)   # relative normal correction
                rel = (p[pi] - x[pi]) - (p[pj] - x[pj])
                tang = rel - (rel * n).sum(1, keepdims=True) * n
                size = np.maximum(np.linalg.norm(tang, axis=1), 1e-30)
                friction = tang * np.minimum(mu * depth / size, 1.0)[:, None]
                push = 0.5 * depth[:, None] * n - 0.5 * friction
                move, hits = np.zeros_like(p), np.zeros(count)
                np.add.at(move, pi, push)
                np.add.at(move, pj, -push)
                np.add.at(hits, pi, depth > 0)
                np.add.at(hits, pj, depth > 0)
                floor = np.where(p[:, 1] < RS, (RS - p[:, 1]) / (w + alpha) * w, 0.0)
                slide = p - x
                slide[:, 1] = 0.0
                size = np.maximum(np.linalg.norm(slide, axis=1), 1e-30)
                move[:, 1] += floor
                move -= slide * np.minimum(mu * floor / size, 1.0)[:, None]
                hits += floor > 0
                p = p + move / np.maximum(hits, 1.0)[:, None]
            else:
                for a, b in zip(pi.tolist(), pj.tolist()):
                    d = p[a] - p[b]
                    dist = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                    if dist >= 2 * RS:
                        continue
                    n = d / max(dist, 1e-12)
                    depth = (2 * RS - dist) / (2 * w + alpha) * 2 * w
                    rel = (p[a] - x[a]) - (p[b] - x[b])
                    tang = rel - (rel @ n) * n
                    size = math.sqrt(tang @ tang)
                    friction = tang * min(mu * depth / max(size, 1e-30), 1.0)
                    p[a] += 0.5 * depth * n - 0.5 * friction
                    p[b] -= 0.5 * depth * n - 0.5 * friction
                for a in np.nonzero(p[:, 1] < RS)[0].tolist():
                    depth = (RS - p[a, 1]) / (w + alpha) * w
                    p[a, 1] += depth
                    sx, sz = p[a, 0] - x[a, 0], p[a, 2] - x[a, 2]
                    size = math.sqrt(sx * sx + sz * sz)
                    scale = min(mu * depth / max(size, 1e-30), 1.0)
                    p[a, 0] -= sx * scale
                    p[a, 2] -= sz * scale
            v = (p - x) / h
            x = p
            if not np.isfinite(x).all() or np.abs(x).max() > 50:
                return None, None
        xs.append(x.copy())
        vs.append(v.copy())
    return xs, vs


def outcomes(xs, vs):
    """Per-run outcomes from per-frame positions and velocities (numpy)."""
    if xs is None:
        return {"finite": False}
    deepest = math.inf
    for x in xs[::2]:
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        deepest = min(deepest, d.min() - 2 * RC, (x[:, 1] - RC).min())
    last = xs[-1]
    d = np.linalg.norm(last[:, None, :] - last[None, :, :], axis=-1)
    iu = np.triu_indices(len(last), 1)
    overlap = np.clip(2 * RS - d[iu], 0, None)
    floor = np.clip(RS - last[:, 1], 0, None)
    touching = np.concatenate((overlap[overlap > 0], floor[floor > 0]))
    axis = np.median(xs[0][:, [0, 2]], axis=0)
    radius = np.linalg.norm(last[:, [0, 2]] - axis, axis=1)
    return {"finite": True, "height_cm": 100 * float(np.quantile(last[:, 1], 0.98) + RS),
            "runout_cm": 100 * float(np.quantile(radius, 0.95)),
            "jitter_cm_s": 100 * float(np.sqrt((np.array(vs[-30:]) ** 2).sum(-1).mean())),
            "deepest_core_gap_mm": 1000 * float(deepest),
            "squeeze_mm": 1000 * float(touching.mean()) if len(touching) else 0.0}
