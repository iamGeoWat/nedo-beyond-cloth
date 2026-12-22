"""Checks of the friction model in grains3d.py (tangential springs capped at the Coulomb limit, with memory).

    PROBE_THREADS=2 python -I -m pytest test_grains3d.py -q

The scenes are small enough to reason about by hand: a sphere sliding to a stop, a pyramid of three spheres that only
friction can hold, a small heap that has to come to rest. The pyramid also runs with the friction memory switched off;
it then creeps, which is the behaviour the first version of the model had and the reason it was replaced.
"""
import math
import os

import torch

import grains3d as G3

torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))
F64 = torch.float64
K = 25.0 * G3.MASS / G3.DT ** 2          # contact stiffness of the gate's test, N/m
WEIGHT = G3.MASS * G3.GRAVITY


def pile(x, v, mu):
    one = torch.ones(1, dtype=F64)
    return G3.Grains(x[None], v[None], K * one, mu * one, math.inf * one)


def advance(grains, steps, memory=True, evals=400):
    """`steps` converged implicit steps. memory=False forgets the friction springs after every step."""
    for _ in range(steps):
        y, start = grains.predict()
        x = start.clone().requires_grad_(True)
        solver = torch.optim.LBFGS([x], max_iter=evals, max_eval=evals, history_size=20, tolerance_grad=1e-11,
                                   tolerance_change=0.0, line_search_fn="strong_wolfe")

        def closure():
            solver.zero_grad()
            value = grains.objective(x, y).sum()
            value.backward()
            return value

        solver.step(closure)
        grains.advance(x.detach())
        if not memory:
            grains.spring.zero_()
            grains.spring_floor.zero_()


def pyramid(mu):
    """Two spheres side by side on the floor and a third in the groove between them. Its weight pushes the lower two
    apart with 0.29 of a sphere's weight each; the floor can hold up to mu x 1.5 weights."""
    r = G3.RS
    x = torch.tensor([[-r, r, 0.0], [r, r, 0.0], [0.0, r + math.sqrt(3.0) * r, 0.0]], dtype=F64)
    return pile(x, torch.zeros_like(x), mu)


def test_capped_spring_is_continuous_and_its_force_stops_at_the_cap():
    stiffness, cap = torch.tensor(100.0, dtype=F64), torch.tensor(2.0, dtype=F64)      # the spring slides at 2 cm
    below = G3.capped_spring(torch.tensor([0.02 - 1e-9, 0.0, 0.0], dtype=F64), stiffness, cap)
    above = G3.capped_spring(torch.tensor([0.02 + 1e-9, 0.0, 0.0], dtype=F64), stiffness, cap)
    assert abs(float(above - below)) < 1e-8
    for stretch, force in ((0.01, 1.0), (0.5, 2.0)):
        z = torch.tensor([stretch, 0.0, 0.0], dtype=F64, requires_grad=True)
        (gradient,) = torch.autograd.grad(G3.capped_spring(z, stiffness, cap), z)
        assert abs(float(gradient.norm()) - force) < 1e-9
    assert float(G3.capped_spring(torch.tensor([0.3, 0.0, 0.0], dtype=F64), stiffness, torch.tensor(0.0, dtype=F64))) == 0.0


def test_a_sliding_sphere_stops_after_the_coulomb_distance_and_then_stays():
    mu, speed = 0.5, 0.5
    x = torch.tensor([[0.0, G3.RS - WEIGHT / K, 0.0]], dtype=F64)             # resting on the floor
    grains = pile(x, torch.tensor([[speed, 0.0, 0.0]], dtype=F64), mu)
    advance(grains, 150)                                                       # 0.5 s; it should stop after 0.1 s
    expected = speed ** 2 / (2 * mu * G3.GRAVITY)                              # 2.55 cm
    travelled = float(grains.x[0, 0, 0])
    assert abs(travelled - expected) < 0.05 * expected, (travelled, expected)
    assert float(grains.v.norm()) < 1e-7


def test_friction_holds_a_pyramid_of_three_spheres_at_rest():
    grains = pyramid(mu=0.5)
    top = float(grains.x[0, 2, 1])
    advance(grains, 600)                                                       # 2 s
    assert float(grains.x[0, 2, 1]) > top - 1e-4, "the top sphere sank by more than 0.1 mm"
    assert float(grains.v.norm(dim=-1).max()) < 1e-6, "not at rest"


def test_without_friction_the_pyramid_collapses():
    grains = pyramid(mu=0.0)
    top = float(grains.x[0, 2, 1])
    advance(grains, 150)
    assert float(grains.x[0, 2, 1]) < top - 5e-3


def test_without_memory_the_pyramid_creeps():
    """The control for the test above: a friction force that only knows the current step has to slide a little every
    step to exist at all, so the pyramid never rests (expected creep about 0.08 cm/s)."""
    grains = pyramid(mu=0.5)
    advance(grains, 600, memory=False)
    assert float(grains.v.norm(dim=-1).max()) > 1e-4


def test_refreshing_the_step_state_twice_changes_nothing():
    grains = G3.single(shape=(3, 4, 3), seed=1)                                # 36 spheres
    advance(grains, 60, evals=60)                                              # 0.2 s: they have landed and touch
    spring, floor, lam = grains.spring.clone(), grains.spring_floor.clone(), grains.lam.clone()
    assert float(spring.abs().max()) > 0 and float(floor.abs().max()) > 0, "no friction spring is loaded: vacuous"
    grains.begin_step()
    rounding = 1e-12 * float(spring.abs().max())                               # the projection is exact to rounding only
    assert float((grains.spring - spring).abs().max()) < rounding
    assert torch.equal(grains.spring_floor, floor) and torch.equal(grains.lam, lam)
    assert float((spring + spring.transpose(1, 2)).abs().max()) < 1e-15, "a pair's two springs are not opposite"
    assert float((spring * grains.normal).sum(-1).abs().max()) < 1e-15, "a spring has a normal component"
    force = G3.TANGENT * grains.k[:, None, None] * spring.norm(dim=-1)
    assert bool((force <= grains.mu[:, None, None] * lam * (1 + 1e-9) + 1e-18).all()), "a spring exceeds the Coulomb limit"


def test_a_small_heap_comes_to_rest():
    grains = G3.single(shape=(3, 6, 3), seed=0)                                # 54 spheres fall as a loose cloud
    advance(grains, 450, evals=200)                                            # 1.5 s
    speed = float(grains.v.square().sum(-1).mean().sqrt())
    assert speed < 1e-4, f"RMS speed {100 * speed:.4f} cm/s after 1.5 s"
    assert float(grains.x[0, :, 1].max()) > 2.5 * G3.RS, "no sphere rests on another: not a heap"


def test_the_energy_over_listed_pairs_equals_the_energy_over_all_pairs():
    grains = G3.single(shape=(3, 6, 3), seed=2)                                # 54 spheres
    advance(grains, 90, evals=60)                                              # 0.3 s: a heap in the making
    assert int((grains.spring.norm(dim=-1) > 0).sum()) > 20, "hardly any friction spring is loaded: vacuous"
    assert int((~grains.near).sum()) > 1000, "every pair is listed: vacuous"
    generator = torch.Generator().manual_seed(0)
    for size in (1e-6, 1e-4, 2e-3):                                            # from a nudge to a fifth of a radius
        x = (grains.x + size * torch.randn(grains.x.shape, generator=generator, dtype=F64)).requires_grad_(True)
        assert not grains.unlisted_touch(x)
        every, some = grains.potential(x), grains.potential_listed(x)
        (g_every,) = torch.autograd.grad(every.sum(), x)
        (g_some,) = torch.autograd.grad(some.sum(), x)
        assert abs(float((every - some).detach())) < 1e-12 * abs(float(every.detach()))
        assert float((g_every - g_some).abs().max()) < 1e-11 * float(g_every.abs().max())


def test_a_touching_pair_that_is_not_listed_is_noticed():
    r = G3.RS
    x = torch.tensor([[0.0, r, 0.0], [5.0 * r, r, 0.0]], dtype=F64)            # 5 radii apart: not listed
    grains = pile(x, torch.zeros_like(x), mu=0.5)
    assert not grains.unlisted_touch(grains.x)
    moved = grains.x.clone()
    moved[0, 1, 0] = 1.9 * r                                                   # now overlapping
    assert grains.unlisted_touch(moved)
    assert float(grains.potential(moved)) > float(grains.potential_listed(moved))


def test_the_two_energies_agree_on_a_batch_of_training_piles():
    import train_grains3d as T
    grains = T.Batch(3, seed=0).grains                                         # random shapes, stiffness, friction, boxes
    advance(grains, 70, evals=25)                                              # they have landed
    assert int((grains.spring.norm(dim=-1) > 0).sum()) > 20, "hardly any friction spring is loaded: vacuous"
    x = (grains.x + 1e-4 * torch.randn(grains.x.shape, generator=torch.Generator().manual_seed(0), dtype=F64)).requires_grad_(True)
    assert not grains.unlisted_touch(x)
    y = grains.predict()[0]
    every, some = grains.objective(x, y), grains.objective(x, y, listed=True)
    (g_every,) = torch.autograd.grad(every.sum(), x)
    (g_some,) = torch.autograd.grad(some.sum(), x)
    assert bool(((every - some).abs() < 1e-12 * every.abs()).all())
    assert float((g_every - g_some).abs().max()) < 1e-11 * float(g_every.abs().max())
