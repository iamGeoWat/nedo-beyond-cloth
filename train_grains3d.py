#!/usr/bin/env python
"""Train a narrow update rule on 3-D frictional spheres, from scratch and without labels (PREDICTIONS.md, addendum 6).

    python -I train_grains3d.py --width 16 --name g3d_w16 --minutes 170

Same recipe as train_particles.py (addendum 5): the dimensionless-step variant of the released architecture, a warm-up
that imitates steepest descent with a line search on the true energy, a gradual hand-over to the unsupervised loss
(the incremental potential of the unrolled iterates), soft bounds on the step scale. The piles are batches of small
loose clouds with random shape, contact stiffness, friction and (for half of them) a box around them.

The energy is summed over the listed pairs (closer than 4 radii at the start of the step), which is the same energy at
a fraction of the work as long as no unlisted pair touches; the log counts the iterations in which one did.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch
from torch import nn

import grains3d as G3
from nedo_net import NaturalOptimizer, soft_clip

F64 = torch.float64
N = 180
SHAPES = ((5, 6, 6), (6, 6, 5), (4, 5, 9), (3, 6, 10), (3, 4, 15), (6, 10, 3), (5, 4, 9), (6, 5, 6))   # base a x b, layers


def new_pile(gen):
    """One random training pile: positions, velocities, contact stiffness, friction, box half-width."""
    rand = lambda: float(torch.rand(1, generator=gen))
    a, b, h = SHAPES[int(torch.randint(len(SHAPES), (1,), generator=gen))]
    pitch = 2.2 + 0.6 * rand()
    x = G3.cloud((a, b, h), gen, pitch=pitch, jitter=min(0.5, pitch - 2.1), lift=1.5 + 4.5 * rand())
    v = torch.zeros_like(x)
    v[:, [0, 2]] = 0.3 * rand() * torch.randn(len(x), 2, generator=gen, dtype=F64)
    v[:, 1] = -rand()
    stiffness_number = math.exp(math.log(2.0) + rand() * (math.log(300.0) - math.log(2.0)))
    mu = 0.0 if rand() < 0.15 else 0.1 + 0.7 * rand()
    half = math.inf if rand() < 0.5 else max(a, b) * pitch * G3.RS / 2 + (1.0 + 3.0 * rand()) * G3.RS
    return x, v, stiffness_number * G3.MASS / G3.DT ** 2, mu, half


class Batch:
    """E training piles plus the optimiser state the network carries from step to step."""

    def __init__(self, envs, seed, device="cpu"):
        self.gen = torch.Generator().manual_seed(seed)
        self.real = torch.float32 if device == "mps" else F64        # the GPU here has no 64-bit floats
        self.device = torch.device(device)
        piles = [new_pile(self.gen) for _ in range(envs)]
        to = lambda t: t.to(self.device, self.real)
        self.grains = G3.Grains(to(torch.stack([p[0] for p in piles])), to(torch.stack([p[1] for p in piles])),
                                to(torch.tensor([p[2] for p in piles])), to(torch.tensor([p[3] for p in piles])),
                                to(torch.tensor([p[4] for p in piles])))
        self.age = torch.zeros(envs, dtype=torch.long)
        self.life = torch.tensor([self.new_life() for _ in range(envs)])
        self.last_g = torch.zeros_like(self.grains.x)
        self.last_update = torch.zeros_like(self.grains.x)
        self.log_scale = torch.zeros(envs, 1, 3, dtype=self.real, device=self.device)

    def new_life(self):
        return int(120 + 280 * float(torch.rand(1, generator=self.gen)))

    def advance(self, new):
        """Move every pile (with the non-overlap truncation), then restart the ones that ended or broke."""
        g = self.grains
        g.advance(g.truncate(g.x, new))
        self.age += 1
        broken = (~torch.isfinite(g.x).all(dim=(1, 2)) | (g.v.norm(dim=-1).max(dim=1).values > 20.0)).cpu()
        restart = broken | (self.age >= self.life)
        for e in restart.nonzero().flatten().tolist():
            x, v, k, mu, half = new_pile(self.gen)
            g.x[e], g.v[e], g.k[e], g.mu[e], g.half[e] = x.to(self.device, self.real), v.to(self.device, self.real), k, mu, half
            g.v_prev[e] = g.v[e]
            g.start[e] = g.x[e]                       # a fresh pile has no friction springs and no step behind it
            g.spring[e], g.spring_floor[e] = 0, 0
            self.age[e], self.life[e] = 0, self.new_life()
            self.last_g[e], self.last_update[e], self.log_scale[e] = 0, 0, 0
        if restart.any():
            g.begin_step()
        return int(broken.sum())


def propose(net, g, last_g, last_update, log_scale, adjacency):
    """One update of the learned rule on a batch; mirrors nedo_net.NaturalOptimizer.forward."""
    rms = g.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    features = torch.cat((soft_clip(g / rms), soft_clip(last_g / rms), soft_clip(last_update)), dim=-1).float()
    hidden = net.input_encoder(features)
    block = net.blocks[0]
    hidden = hidden + block.projection(adjacency @ block.norm1(hidden))
    hidden = hidden + block.mlp(block.norm2(hidden))
    hidden = net.output_norm(hidden)
    direction = torch.tanh(net.direction_head(hidden))
    raw_control = net.scale_head(hidden.mean(dim=1, keepdim=True))
    controller = net.CONTROL * torch.tanh(raw_control / net.CONTROL)
    log_scale = log_scale + controller.to(log_scale.dtype)
    update = log_scale.exp() * rms * (G3.DT ** 2 / G3.MASS) * direction.to(log_scale.dtype)
    return update, log_scale, direction, controller, raw_control


def teacher_step(net, grains, x, y, g, log_scale, listed):
    """Steepest descent on the normalised gradient with a safeguarded secant line search on the true energy."""
    rms = g.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    direction = torch.tanh(-(g / rms))
    line = rms * (G3.DT ** 2 / G3.MASS) * direction

    def slope(t):
        point = (x + t[:, None, None] * line).detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(grains.objective(point, y, listed).sum(), point)
        return (grad * line).sum(dim=(1, 2))

    low, high = math.exp(net.LOG_MIN), math.exp(net.LOG_MAX)
    t_prev, d_prev = torch.zeros(grains.E, dtype=g.dtype, device=g.device), (g * line).sum(dim=(1, 2))
    t = log_scale[:, 0, :].mean(dim=1).exp().clamp(low, high)
    for _ in range(4):
        d = slope(t)
        secant = t - d * (t - t_prev) / (d - d_prev)
        usable = torch.isfinite(secant) & (secant > 0) & ((d - d_prev).abs() > 1e-30)
        fallback = torch.where(d < 0, 2.0 * t, 0.5 * t)
        t_prev, d_prev = t, d
        t = torch.where(usable, secant, fallback).clamp(low, high)
    return direction, t.log(), t[:, None, None] * line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=40000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="g3d_w16")
    parser.add_argument("--minutes", type=float, default=170.0)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--blend", type=int, default=1500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dense", action="store_true", help="sum the energy over all pairs instead of the listed ones")
    parser.add_argument("--reach", type=float, default=4.0, help="pairs closer than this many radii are listed")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    G3.Grains.REACH = args.reach          # a longer reach changes the energy's pair list only; the truncation's bound
                                          # for unlisted pairs (the travel budget) assumes 4 radii and stays as it is
    torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "2")))   # keep the thread count low on a shared machine
    net = NaturalOptimizer(width=args.width).to(args.device)
    for head in (net.direction_head, net.scale_head):
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.iterations)
    batch = Batch(args.envs, args.seed, args.device)
    grains = batch.grains
    out_dir = os.path.join(HERE, "results", "train")
    os.makedirs(out_dir, exist_ok=True)
    log, gains, started, broken_total, missed = [], [], time.time(), 0, 0
    listed = not args.dense
    pick = torch.Generator().manual_seed(100 + args.seed)

    def save():
        torch.save({"network": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "config": {"network": {"width": args.width, "depth": 1, "initial_scale": 1.0, "natural": True}}},
                   os.path.join(out_dir, f"{args.name}.pt"))

    for iteration in range(1, args.iterations + 1):
        updates = int(torch.randint(2, 9, (1,), generator=pick))
        warming = iteration <= args.warmup
        imitate = 1.0 if warming else max(0.0, 1.0 - (iteration - args.warmup) / max(args.blend, 1))
        y, x = grains.predict()
        adjacency = grains.adjacency()
        x = x.requires_grad_(True)
        value = grains.objective(x, y, listed)
        (g,) = torch.autograd.grad(value.sum(), x)
        first = value.detach()
        scale = (G3.DT ** 2 * g.square().sum(dim=(1, 2)) / G3.MASS).clamp_min(1e-5)
        last_g, last_update, log_scale = batch.last_g, batch.last_update, batch.log_scale
        loss = 0.0
        for _ in range(updates):
            update, new_scale, direction, controller, raw_control = propose(net, g.detach(), last_g, last_update, log_scale, adjacency)
            if imitate > 0:
                target_direction, target_scale, move = teacher_step(net, grains, x.detach(), y, g.detach(), log_scale.detach(), listed)
                target_control = (target_scale[:, None, None] - log_scale.detach()).clamp(-net.CONTROL, net.CONTROL).float()
                term = (direction - target_direction.float()).square().mean(dim=(1, 2)) + (controller - target_control).square().mean(dim=(1, 2))
                loss = loss + imitate * torch.nan_to_num(term, nan=0.0, posinf=0.0, neginf=0.0).mean() / updates
            if warming:
                log_scale = target_scale[:, None, None].expand(-1, 1, 3).clone()
                direction = target_direction.float()
                x = x.detach() + move
            else:
                log_scale = new_scale
                x = x + update.clamp(-G3.RS, G3.RS)
                loss = loss + (0.05 * ((net.LOG_MIN + 2.0 - log_scale).clamp_min(0).square().mean()
                                       + (log_scale - (net.LOG_MAX - 0.5)).clamp_min(0).square().mean())
                               + 1e-2 * (raw_control.abs() - 3.0).clamp_min(0).square().mean()) / updates
            x = x if x.requires_grad else x.requires_grad_(True)
            value = grains.objective(x, y, listed)
            (g,) = torch.autograd.grad(value.sum(), x, retain_graph=not warming)
            last_g, last_update = g.detach(), direction.detach().to(g.dtype)
            if not warming:
                loss = loss + torch.nan_to_num(torch.asinh((value - first) / scale), nan=0.0, posinf=0.0, neginf=0.0).mean() / updates
        gains.append(float(torch.nan_to_num(((value - first) / scale).detach(), nan=10.0).clamp(-10, 10).mean()))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
            optimizer.step()
        schedule.step()
        missed += int(listed and grains.unlisted_touch(torch.nan_to_num(x.detach())))
        batch.last_g = torch.nan_to_num(last_g)
        batch.last_update, batch.log_scale = last_update, log_scale.detach().clamp(net.LOG_MIN, net.LOG_MAX)
        broken_total += batch.advance(x.detach())
        log.append(float(loss.detach()))
        if iteration % 250 == 0:
            phase = "imitation" if warming else ("blend" if imitate > 0 else "energy")
            print(f"{args.name} {iteration} {phase} loss {sum(log[-250:]) / 250:+.4f}   energy change at the last update "
                  f"{sum(gains[-250:]) / 250:+.3f}   broken piles {broken_total}   iterations with an unlisted contact {missed}   "
                  f"mean log step scale {float(batch.log_scale.mean()):+.2f}   {time.time() - started:.0f} s", flush=True)
        if iteration % 2000 == 0:
            save()
        if time.time() - started > args.minutes * 60:
            print("time budget reached at iteration", iteration, flush=True)
            break
    save()
    json.dump({"config": vars(args), "loss": log, "gain": gains, "seconds": round(time.time() - started),
               "cpu_seconds": round(time.process_time()), "broken": broken_total,
               "iterations_with_an_unlisted_contact": missed},
              open(os.path.join(out_dir, f"{args.name}.json"), "w"))
    print("saved", os.path.join(out_dir, f"{args.name}.pt"), flush=True)


if __name__ == "__main__":
    main()
