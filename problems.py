"""Test problems for the zero-shot probe. Every energy is my own PyTorch code (float64, autograd gradients).

A problem is an implicit-Euler step: minimise  G(x) = sum_i m_i |x_i - y_i|^2 / (2 dt^2) + potential(x),
with y the inertial prediction, or the bare potential when dt is None (statics). y is up, as in the NeDO scenes.
"""
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch

F64 = torch.float64


@dataclass
class Problem:
    name: str
    x0: torch.Tensor                 # (V, 3) start positions
    v0: torch.Tensor                 # (V, 3) start velocities
    mass: torch.Tensor               # (V,)
    pinned: torch.Tensor             # (V,) bool
    edges: torch.Tensor              # (E, 2) graph given to the network
    potential: Callable              # x -> scalar, everything except inertia
    dt: Optional[float]              # None = statics
    gravity: float = 0.0             # only used for the initial guess; the force itself lives in `potential`
    edges_fn: Optional[Callable] = None   # x -> (E, 2), for graphs that change (particles)
    note: str = ""
    adaptive_start: bool = False     # start each step with gravity only where the vertex was falling (as VBD/NeDO do)
    xpbd: Optional[Callable] = None  # (x_t, v_t, iterations, mode) -> list of iterates, for an XPBD baseline
    truncate: Optional[Callable] = None   # (x, proposed) -> proposed, limited so hard cores cannot overlap
    core_gap: Optional[Callable] = None   # x -> smallest hard-core gap (negative = overlap)
    active: Optional[Callable] = None     # x -> number of contacts carrying force
    update_mask: Optional[torch.Tensor] = None   # (3,) zeros the out-of-plane part of an update in planar problems


# ---------------------------------------------------------------- meshes

def grid_mesh(n, spacing):
    """n x n vertices in the x-z plane, triangles with alternating diagonals."""
    rest = torch.tensor([[j * spacing, 0.0, i * spacing] for i in range(n) for j in range(n)], dtype=F64)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            faces += [(a, b, d), (a, d, c)] if (i + j) % 2 == 0 else [(a, b, c), (b, d, c)]
    return rest, torch.tensor(faces, dtype=torch.long)


def icosphere(subdivisions, radius):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [tuple(c / math.sqrt(1 + t * t) for c in v) for v in verts]
    for _ in range(subdivisions):
        cache, new_faces = {}, []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = [(verts[a][k] + verts[b][k]) / 2 for k in range(3)]
                norm = math.sqrt(sum(c * c for c in m))
                verts.append(tuple(c / norm for c in m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return torch.tensor(verts, dtype=F64) * radius, torch.tensor(faces, dtype=torch.long)


def topology(faces):
    """Unique edges and hinges (opposite0, opposite1, shared0, shared1) of a triangle mesh."""
    owners = {}
    for f, (a, b, c) in enumerate(faces.tolist()):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            owners.setdefault((min(u, v), max(u, v)), []).append((u, v, w))
    edges = torch.tensor(sorted(owners), dtype=torch.long)
    hinges = []
    for (u, v), sides in owners.items():
        if len(sides) == 2:
            (a0, b0, w0), (_, _, w1) = sides
            hinges.append((w0, w1, a0, b0))     # shared edge oriented as in the first triangle
    return edges, torch.tensor(hinges, dtype=torch.long).reshape(-1, 4)


# ---------------------------------------------------------------- energies

def membrane(rest, faces, density, mu, lam, bend_ke):
    """Triangle stable Neo-Hookean (no log term) plus hinge-angle bending. Returns (energy function, vertex mass)."""
    tri = rest[faces]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = torch.cross(e1, e2, dim=-1)
    area = 0.5 * normal.norm(dim=-1)
    b0 = e1 / e1.norm(dim=-1, keepdim=True)
    b1 = torch.cross(normal / normal.norm(dim=-1, keepdim=True), b0, dim=-1)
    dm = torch.stack((torch.stack(((e1 * b0).sum(-1), (e2 * b0).sum(-1)), -1),
                      torch.stack(((e1 * b1).sum(-1), (e2 * b1).sum(-1)), -1)), -2)
    dm_inv = torch.linalg.inv(dm)
    mass = torch.zeros(len(rest), dtype=F64)
    for corner in range(3):
        mass.index_add_(0, faces[:, corner], density * area / 3)
    edges, hinges = topology(faces)
    alpha = 1.0 + mu / lam

    def angle(x):
        x0, x1, x2, x3 = (x[hinges[:, k]] for k in range(4))
        n1 = torch.cross(x2 - x0, x3 - x0, dim=-1)
        n2 = torch.cross(x3 - x1, x2 - x1, dim=-1)
        e = x3 - x2
        sin = (torch.cross(n1, n2, dim=-1) * e).sum(-1) / e.norm(dim=-1)
        return torch.atan2(sin, (n1 * n2).sum(-1))

    rest_angle = angle(rest) if len(hinges) else None
    hinge_weight = bend_ke * (rest[hinges[:, 3]] - rest[hinges[:, 2]]).norm(dim=-1) if len(hinges) else None

    def energy(x):
        t = x[faces]
        ds = torch.stack((t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=-1)
        f = ds @ dm_inv
        ic = f.square().sum(dim=(1, 2))
        j = torch.cross(f[:, :, 0], f[:, :, 1], dim=-1).norm(dim=-1)
        total = (area * (0.5 * mu * (ic - 2.0) + 0.5 * lam * (j - alpha) ** 2)).sum()
        if rest_angle is not None:
            total = total + (0.5 * hinge_weight * (angle(x) - rest_angle) ** 2).sum()
        return total

    return energy, mass, edges


def enclosed_volume(x, faces):
    t = x[faces]
    return (t[:, 0] * torch.cross(t[:, 1], t[:, 2], dim=-1)).sum() / 6.0


# ---------------------------------------------------------------- problems

CLOTH = dict(density=0.2, mu=10.0, lam=20.0, bend_ke=0.001)     # the official default material
G = 9.81


def cloth(dt=1 / 300, n=20, spacing=0.015, pin_fraction=0.0, seed=0, name=None):
    rest, faces = grid_mesh(n, spacing)
    elastic, mass, edges = membrane(rest, faces, **CLOTH)
    pinned = torch.zeros(len(rest), dtype=torch.bool)
    pinned[[0, n - 1]] = True                                   # two corners of one edge
    gen = torch.Generator().manual_seed(seed)
    if pin_fraction > 0:
        pinned[torch.randperm(len(rest), generator=gen)[: int(pin_fraction * len(rest))]] = True
    x0 = rest.clone()
    x0[:, 1] += 1e-4 * torch.randn(len(rest), generator=gen, dtype=F64)   # break the flat symmetry
    return Problem(name or f"cloth dt=1/{round(1 / dt)}" if dt else "cloth static", x0, torch.zeros_like(x0), mass,
                   pinned, edges, lambda x: elastic(x) + G * (mass * x[:, 1]).sum(), dt, gravity=G)


def rope(stiffness_scale=1.0, n=100, spacing=0.02, node_mass=1e-3, dt=1 / 300, name=None):
    ks = 2.5 * node_mass / dt ** 2 * stiffness_scale            # k dt^2 / m = 2.5 at scale 1, like the cloth
    kb = 1e-4
    x0 = torch.zeros(n, 3, dtype=F64)
    x0[:, 0] = spacing * torch.arange(n, dtype=F64)             # horizontal, pinned at node 0: swings down
    mass = torch.full((n,), node_mass, dtype=F64)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    edges = torch.stack((torch.arange(n - 1), torch.arange(1, n)), dim=1)

    def potential(x):
        d = x[1:] - x[:-1]
        length = d.norm(dim=-1)
        stretch = 0.5 * ks * ((length - spacing) ** 2).sum()
        cos = (d[1:] * d[:-1]).sum(-1) / (length[1:] * length[:-1])
        return stretch + kb * (1.0 - cos).sum() + G * (mass * x[:, 1]).sum()

    return Problem(name or f"rope stiffness x{stiffness_scale:g}", x0, torch.zeros_like(x0), mass, pinned, edges,
                   potential, dt, gravity=G)


def balloon(ideal_gas=False, radius=0.06, pressure=200.0, dt=1 / 300, seed=0):
    """Pressurised closed membrane hanging from its top vertex and thrown sideways, so it keeps moving."""
    rest, faces = icosphere(2, radius)
    if enclosed_volume(rest, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    elastic, mass, edges = membrane(rest, faces, **CLOTH)
    v_rest = enclosed_volume(rest, faces)
    pinned = torch.zeros(len(rest), dtype=torch.bool)
    pinned[rest[:, 1].argmax()] = True

    def potential(x):
        volume = enclosed_volume(x, faces)
        gas = -pressure * v_rest * torch.log(volume / v_rest) if ideal_gas else -pressure * volume
        return elastic(x) + gas + G * (mass * x[:, 1]).sum()

    gen = torch.Generator().manual_seed(seed)
    v0 = 0.05 * torch.randn(len(rest), 3, generator=gen, dtype=F64)
    v0[:, 0] += 1.0
    v0[pinned] = 0
    return Problem("P4 balloon, ideal gas" if ideal_gas else "P4 balloon, constant pressure", rest.clone(), v0, mass,
                   pinned, edges, potential, dt, gravity=G)


def particles(with_edges=True, n_side=18, radius=0.01, dt=1 / 300, seed=0):
    """Soft discs in the x-z plane pulled towards the origin: a contact network without hard constraints."""
    gen = torch.Generator().manual_seed(seed)
    node_mass = 2e-3
    k_pair = 2.5 * node_mass / dt ** 2
    k_goal = 0.05
    grid = torch.arange(n_side, dtype=F64) - (n_side - 1) / 2
    x0 = torch.zeros(n_side * n_side, 3, dtype=F64)
    x0[:, 0] = grid.repeat(n_side) * 2.05 * radius
    x0[:, 2] = grid.repeat_interleave(n_side) * 2.05 * radius
    x0[:, [0, 2]] += 0.15 * radius * torch.randn(len(x0), 2, generator=gen, dtype=F64)
    mass = torch.full((len(x0),), node_mass, dtype=F64)

    def pairs_within(x, cutoff):
        d = torch.cdist(x, x)
        i, j = torch.triu_indices(len(x), len(x), offset=1)
        keep = d[i, j] < cutoff
        return torch.stack((i[keep], j[keep]), dim=1)

    state = {"pairs": pairs_within(x0, 4 * radius)}

    def potential(x):
        i, j = state["pairs"][:, 0], state["pairs"][:, 1]
        overlap = (2 * radius - (x[i] - x[j]).norm(dim=-1)).clamp_min(0)
        return 0.5 * k_pair * overlap.square().sum() + 0.5 * k_goal * x.square().sum()

    def edges_fn(x):
        state["pairs"] = pairs_within(x, 4 * radius)             # candidate contacts for this step
        return pairs_within(x, 2.5 * radius) if with_edges else torch.empty(0, 2, dtype=torch.long)

    return Problem("P6 particles, neighbour graph" if with_edges else "P6 particles, no edges", x0, torch.zeros_like(x0),
                   mass, torch.zeros(len(x0), dtype=torch.bool), edges_fn(x0), potential, dt, edges_fn=edges_fn,
                   update_mask=torch.tensor([1.0, 0.0, 1.0], dtype=F64))


def graph_layout(n=12, length=0.02, seed=0):
    """Lay out an n x n grid graph from random positions: edge springs plus all-pairs repulsion, no inertia."""
    gen = torch.Generator().manual_seed(seed)
    index = torch.arange(n * n).reshape(n, n)
    edges = torch.cat((torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), 1),
                       torch.stack((index[:-1].flatten(), index[1:].flatten()), 1)))
    x0 = torch.zeros(n * n, 3, dtype=F64)
    x0[:, [0, 2]] = (torch.rand(n * n, 2, generator=gen, dtype=F64) - 0.5) * n * length
    i, j = torch.triu_indices(n * n, n * n, offset=1)

    def potential(x):
        spring = 0.5 * 10.0 * (((x[edges[:, 0]] - x[edges[:, 1]]).norm(dim=-1) - length) ** 2).sum()
        repulsion = (8e-6 / ((x[i] - x[j]).norm(dim=-1) + 1e-3)).sum()
        return spring + repulsion

    return Problem("P8 graph layout (static)", x0, torch.zeros_like(x0), torch.ones(n * n, dtype=F64),
                   torch.zeros(n * n, dtype=torch.bool), edges, potential, None)


def poisson(n=20, fields=1):
    """Discrete Poisson equation on an n x n grid, zero boundary. The unknown lives in the x coordinate
    (fields=1) or three independent unknowns live in x, y and z (fields=3)."""
    index = torch.arange(n * n).reshape(n, n)
    edges = torch.cat((torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), 1),
                       torch.stack((index[:-1].flatten(), index[1:].flatten()), 1)))
    pinned = torch.ones(n, n, dtype=torch.bool)
    pinned[1:-1, 1:-1] = False
    ii, jj = torch.meshgrid(torch.arange(n, dtype=F64), torch.arange(n, dtype=F64), indexing="ij")
    source = torch.zeros(n * n, 3, dtype=F64)
    for axis in range(fields):
        source[:, axis] = 0.1 * (torch.sin((2 + axis) * math.pi * ii / n) * torch.sin((3 - axis) * math.pi * jj / n)
                                 + 0.5 * torch.cos((5 + axis) * math.pi * ii / n)).flatten()

    def potential(x):
        return 0.5 * 10.0 * ((x[edges[:, 0]] - x[edges[:, 1]]) ** 2).sum() - (source * x).sum()

    x0 = torch.zeros(n * n, 3, dtype=F64)
    label = "scalar in x" if fields == 1 else "three fields"
    return Problem(f"P9 Poisson (static, {label})", x0, torch.zeros_like(x0), torch.ones(n * n, dtype=F64),
                   pinned.flatten(), edges, potential, None)


def pile(stiffness_number=2.5, columns=12, rows=25, dt=1 / 300, seed=0):
    """Discs falling into a narrow box under gravity (x-y plane) and settling into a pile.
    A penalty contact acts on a soft shell of radius rs; rc is the hard core a truncation must keep apart."""
    import numpy as np
    gen = torch.Generator().manual_seed(seed)
    rs, rc, node_mass = 0.010, 0.009, 2e-3
    k = stiffness_number * node_mass / dt ** 2
    pitch = 2.3 * rs
    half_width = columns * pitch / 2
    count = columns * rows
    x0 = torch.zeros(count, 3, dtype=F64)
    x0[:, 0] = ((torch.arange(columns, dtype=F64) + 0.5) * pitch - half_width).repeat(rows)
    x0[:, 1] = (1.5 * rs + torch.arange(rows, dtype=F64) * pitch).repeat_interleave(columns)
    x0[:, :2] += 0.2 * rs * (torch.rand(count, 2, generator=gen, dtype=F64) - 0.5)   # bounded jitter: no core starts inside a wall
    v0 = torch.zeros_like(x0)
    v0[:, 0] = 0.2 * torch.randn(count, generator=gen, dtype=F64)
    mass = torch.full((count,), node_mass, dtype=F64)
    iu, ju = torch.triu_indices(count, count, offset=1)
    state = {}

    def pairs_within(x, cutoff):
        keep = torch.cdist(x, x)[iu, ju] < cutoff
        return torch.stack((iu[keep], ju[keep]), dim=1)

    def refresh(x):
        state["pairs"] = pairs_within(x, 4.0 * rs)          # candidate contacts for this step
        # a pair that is not listed starts at least 4 rs apart: each disc may travel half of the spare distance
        state["budget"] = torch.full((count,), (4.0 * rs - 2 * rc) / 2, dtype=F64)
        return pairs_within(x, 2.2 * rs)                    # edges shown to the network

    def overlaps(x):
        i, j = state["pairs"][:, 0], state["pairs"][:, 1]
        return ((2 * rs - (x[i] - x[j]).norm(dim=-1)).clamp_min(0), (rs - x[:, 1]).clamp_min(0),
                (rs - (half_width - x[:, 0].abs())).clamp_min(0))

    def potential(x):
        pair, floor, wall = overlaps(x)
        return (0.5 * k * (pair.square().sum() + floor.square().sum() + wall.square().sum())
                + G * (mass * x[:, 1]).sum())

    def active(x):
        return int(sum((o > 0).sum() for o in overlaps(x)))

    def core_gap(x):
        d = torch.cdist(x, x)[iu, ju].min() - 2 * rc
        return float(min(d, (x[:, 1] - rc).min(), (half_width - x[:, 0].abs() - rc).min()))

    def truncate(x, proposed):
        i, j = state["pairs"][:, 0], state["pairs"][:, 1]
        gap = ((x[i] - x[j]).norm(dim=-1) - 2 * rc).clamp_min(0) / 2
        bound = torch.full((count,), float("inf"), dtype=F64)
        bound = bound.scatter_reduce(0, i, gap, reduce="amin").scatter_reduce(0, j, gap, reduce="amin")
        bound = torch.minimum(bound, (x[:, 1] - rc).clamp_min(0))
        bound = torch.minimum(bound, (half_width - x[:, 0].abs() - rc).clamp_min(0))
        bound = torch.minimum(bound, state["budget"])
        move = proposed - x
        scale = (0.9 * bound / move.norm(dim=-1).clamp_min(1e-30)).clamp(max=1.0)
        move = move * scale[:, None]
        state["budget"] = state["budget"] - move.norm(dim=-1)
        return x + move

    def xpbd(x_t, v_t, iterations, mode):
        """XPBD with compliance 1/k from the usual predicted position; returns the iterate after every iteration."""
        x = (x_t + dt * v_t).numpy().copy()
        x[:, 1] -= dt ** 2 * G
        pairs = state["pairs"].numpy()
        w, alpha = 1.0 / node_mass, 1.0 / (k * dt ** 2)
        lam_pair, lam_floor, lam_wall = np.zeros(len(pairs)), np.zeros(count), np.zeros(count)
        out = []
        for _ in range(iterations):
            if mode == "gs":
                for c, (a, b) in enumerate(pairs):
                    d = x[a] - x[b]
                    dist = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                    new = max(lam_pair[c] + (-(dist - 2 * rs) - alpha * lam_pair[c]) / (2 * w + alpha), 0.0)
                    if new != lam_pair[c]:
                        push = (new - lam_pair[c]) * w / max(dist, 1e-12)
                        x[a] += push * d
                        x[b] -= push * d
                        lam_pair[c] = new
                for a in range(count):
                    new = max(lam_floor[a] + (-(x[a, 1] - rs) - alpha * lam_floor[a]) / (w + alpha), 0.0)
                    x[a, 1] += (new - lam_floor[a]) * w
                    lam_floor[a] = new
                    side = 1.0 if x[a, 0] >= 0 else -1.0
                    new = max(lam_wall[a] + (-(half_width - abs(x[a, 0]) - rs) - alpha * lam_wall[a]) / (w + alpha), 0.0)
                    x[a, 0] -= side * (new - lam_wall[a]) * w
                    lam_wall[a] = new
            else:                                             # Jacobi with averaging over the constraints that act
                d = x[pairs[:, 0]] - x[pairs[:, 1]]
                dist = np.linalg.norm(d, axis=1)
                new_pair = np.maximum(lam_pair + (-(dist - 2 * rs) - alpha * lam_pair) / (2 * w + alpha), 0.0)
                new_floor = np.maximum(lam_floor + (-(x[:, 1] - rs) - alpha * lam_floor) / (w + alpha), 0.0)
                new_wall = np.maximum(lam_wall + (-(half_width - np.abs(x[:, 0]) - rs) - alpha * lam_wall) / (w + alpha), 0.0)
                dp, df, dw = new_pair - lam_pair, new_floor - lam_floor, new_wall - lam_wall
                move, hits = np.zeros_like(x), np.zeros(count)
                push = (dp * w / np.maximum(dist, 1e-12))[:, None] * d
                np.add.at(move, pairs[:, 0], push)
                np.add.at(move, pairs[:, 1], -push)
                np.add.at(hits, pairs[:, 0], dp != 0)
                np.add.at(hits, pairs[:, 1], dp != 0)
                move[:, 1] += df * w
                move[:, 0] -= np.sign(x[:, 0]) * dw * w
                hits += (df != 0) + (dw != 0)
                # averaging changes the step actually taken, so the multipliers are scaled the same way
                share = 1.0 / np.maximum(hits, 1.0)
                x += move * share[:, None]
                lam_pair += dp * np.minimum(share[pairs[:, 0]], share[pairs[:, 1]])
                lam_floor += df * share
                lam_wall += dw * share
            out.append(torch.from_numpy(x.copy()))
        return out

    problem = Problem(f"P10 pile, k dt^2/m = {stiffness_number:g}", x0, v0, mass, torch.zeros(count, dtype=torch.bool),
                      refresh(x0), potential, dt, gravity=G, edges_fn=refresh, adaptive_start=True, xpbd=xpbd,
                      truncate=truncate, core_gap=core_gap, active=active,
                      update_mask=torch.tensor([1.0, 1.0, 0.0], dtype=F64))
    return problem


def water_surface(cfl2=2.5, n=20, dx=0.015, dt=1 / 300):
    """Water surface as a height field: each node moves only vertically and is coupled to its four neighbours like a
    membrane, i.e. the linear wave equation with (c dt / dx)^2 = cfl2. A zero-mean pressure patch circles the basin."""
    node_mass = 4.5e-5
    kappa = cfl2 * node_mass / dt ** 2
    index = torch.arange(n * n).reshape(n, n)
    edges = torch.cat((torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), 1),
                       torch.stack((index[:-1].flatten(), index[1:].flatten()), 1)))
    ii, jj = torch.meshgrid(torch.arange(n, dtype=F64), torch.arange(n, dtype=F64), indexing="ij")
    x0 = torch.zeros(n * n, 3, dtype=F64)
    x0[:, 0], x0[:, 2] = (jj * dx).flatten(), (ii * dx).flatten()
    state = {"step": 0, "force": torch.zeros(n * n, dtype=F64)}

    def advance(x):
        state["step"] += 1
        angle = 2 * math.pi * state["step"] / 40
        ci, cj = (n - 1) / 2 + n / 4 * math.cos(angle), (n - 1) / 2 + n / 4 * math.sin(angle)
        patch = torch.exp(-((ii - ci) ** 2 + (jj - cj) ** 2) / (2 * 1.5 ** 2)).flatten()
        state["force"] = kappa * 0.005 * (patch - patch.mean())
        return edges

    def potential(x):
        h = x[:, 1]
        return 0.5 * kappa * ((h[edges[:, 0]] - h[edges[:, 1]]) ** 2).sum() + (state["force"] * h).sum()

    return Problem(f"P11 water surface (height field), (c dt/dx)^2 = {cfl2:g}", x0, torch.zeros_like(x0),
                   torch.full((n * n,), node_mass, dtype=F64), torch.zeros(n * n, dtype=torch.bool), advance(x0),
                   potential, dt, edges_fn=advance, update_mask=torch.tensor([0.0, 1.0, 0.0], dtype=F64))


def sph_column(compress=0.03, columns=15, rows=20, d=0.02, dt=1 / 300, seed=0, kernel="poly6"):
    """Water as particles: a block of 2-D SPH particles collapsing in a box. One-sided penalty on compression;
    the stiffness lets the bottom of the column be compressed by roughly `compress`."""
    gen = torch.Generator().manual_seed(seed)
    node_mass, support = 2e-3, 2.2 * d
    count = columns * rows
    width = 2 * columns * d
    x0 = torch.zeros(count, 3, dtype=F64)
    x0[:, 0] = ((torch.arange(columns, dtype=F64) + 0.5) * d).repeat(rows)
    x0[:, 1] = ((torch.arange(rows, dtype=F64) + 0.5) * d).repeat_interleave(columns)
    x0[:, :2] += 0.1 * d * (torch.rand(count, 2, generator=gen, dtype=F64) - 0.5)
    mass = torch.full((count,), node_mass, dtype=F64)
    iu, ju = torch.triu_indices(count, count, offset=1)
    norm = 4.0 / (math.pi * support ** 8) if kernel == "poly6" else 10.0 / (math.pi * support ** 5)
    state = {}

    def pairs_within(x, cutoff):
        keep = torch.cdist(x, x)[iu, ju] < cutoff
        return torch.stack((iu[keep], ju[keep]), dim=1)

    def density(x):
        i, j = state["pairs"][:, 0], state["pairs"][:, 1]
        if kernel == "poly6":
            w = norm * (support ** 2 - (x[i] - x[j]).square().sum(-1)).clamp_min(0) ** 3
            own = norm * support ** 6
        else:                                   # spiky: its gradient does not vanish at short range, so no clumping
            w = norm * (support - ((x[i] - x[j]).square().sum(-1) + 1e-12).sqrt()).clamp_min(0) ** 3
            own = norm * support ** 3
        rho = torch.full((count,), own, dtype=F64)
        return node_mass * rho.index_add(0, i, w).index_add(0, j, w)

    def refresh(x):
        state["pairs"] = pairs_within(x, support + 1.5 * d)
        return pairs_within(x, 1.5 * d)

    refresh(x0)
    rho0 = float(density(x0).quantile(0.9))                      # interior density of the starting block
    stiffness = node_mass * G * rows * d / compress
    k_wall, reach = 25.0 * node_mass / dt ** 2, d / 2

    def potential(x):
        squeeze = (density(x) / rho0 - 1.0).clamp_min(0)
        walls = ((reach - x[:, 1]).clamp_min(0).square().sum() + (reach - x[:, 0]).clamp_min(0).square().sum()
                 + (reach - (width - x[:, 0])).clamp_min(0).square().sum())
        return 0.5 * stiffness * squeeze.square().sum() + 0.5 * k_wall * walls + G * (mass * x[:, 1]).sum()

    problem = Problem(f"P12 water as particles (SPH column), compression about {compress * 100:g}%", x0,
                      torch.zeros_like(x0), mass, torch.zeros(count, dtype=torch.bool), refresh(x0), potential, dt,
                      gravity=G, edges_fn=refresh, adaptive_start=True,
                      update_mask=torch.tensor([1.0, 1.0, 0.0], dtype=F64))
    problem.constants = dict(rho0=rho0, stiffness=stiffness, k_wall=k_wall, reach=reach, width=width, support=support,
                             norm=norm, node_mass=node_mass, d=d, kernel=kernel)
    problem.density = density
    return problem


def static_cloth():
    p = cloth(dt=None)
    p.name = "P7 cloth (static)"
    return p


def all_problems():
    return [
        cloth(1 / 300, name="P0 cloth dt=1/300"),
        cloth(1 / 120, name="P1 cloth dt=1/120"),
        cloth(1 / 60, name="P1 cloth dt=1/60"),
        cloth(1 / 30, name="P1 cloth dt=1/30"),
        cloth(1 / 300, pin_fraction=0.4, name="P2 cloth, 40% pinned"),
        rope(1.0, name="P3 rope"),
        rope(100.0, name="P3 rope, 100x stiffer"),
        balloon(False),
        balloon(True),
        particles(True),
        particles(False),
        static_cloth(),
        graph_layout(),
        poisson(fields=1),
        poisson(fields=3),
        pile(2.5),
        pile(25.0),
        pile(250.0),
        water_surface(2.5),
        water_surface(25.0),
        water_surface(250.0),
        sph_column(0.03),
        sph_column(0.003),
    ]
