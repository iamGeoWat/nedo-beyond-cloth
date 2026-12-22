#!/usr/bin/env python
"""Train a narrow update rule for particles from scratch, without labels (PREDICTIONS.md, addendum 5).

    python -I train_particles.py --width 16 --iterations 20000 --name w16

The architecture is the released one (nedo_net.LearnedOptimizer) at a smaller width. The training loop is mine. (When I wrote
it I believed the official training code was not public; it had been released on 2026-12-08. The two were never compared.) Each iteration unrolls a few updates on the current implicit step of a batch of
2-D disc piles; the loss is the incremental potential of the iterates, normalised per pile; the piles then advance
with the network's own result, so the network is trained on the states it produces.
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

from nedo_net import NaturalOptimizer, soft_clip

F64 = torch.float64
RS, RC, MASS, DT, GRAVITY = 0.010, 0.009, 2e-3, 1.0 / 300.0, 9.81
COLUMN_CHOICES = (8, 10, 12, 15, 16, 20)
PLANE = torch.tensor([1.0, 1.0, 0.0])          # the discs live in the x-y plane


class Piles:
    """A batch of E piles of N discs in the x-y plane, as dense tensors."""

    def __init__(self, envs, discs=240, seed=0):
        self.E, self.N = envs, discs
        self.gen = torch.Generator().manual_seed(seed)
        self.x = torch.zeros(envs, discs, 3, dtype=F64)
        self.v = torch.zeros_like(self.x)
        self.v_prev = torch.zeros_like(self.x)
        self.half = torch.zeros(envs, dtype=F64)
        self.k = torch.zeros(envs, dtype=F64)
        self.age = torch.zeros(envs, dtype=torch.long)
        self.life = torch.zeros(envs, dtype=torch.long)
        self.last_g = torch.zeros_like(self.x)
        self.last_update = torch.zeros_like(self.x)
        self.log_scale = torch.zeros(envs, 1, 3, dtype=F64)
        self.eye = torch.eye(discs, dtype=F64)[None]
        self.reset(torch.ones(envs, dtype=torch.bool))

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, dtype=F64)

    def reset(self, which):
        for e in which.nonzero().flatten().tolist():
            columns = COLUMN_CHOICES[int(torch.randint(len(COLUMN_CHOICES), (1,), generator=self.gen))]
            rows = self.N // columns
            pitch = 2.3 * RS
            self.half[e] = columns * pitch / 2
            x = torch.zeros(self.N, 3, dtype=F64)
            x[:, 0] = ((torch.arange(columns, dtype=F64) + 0.5) * pitch - self.half[e]).repeat(rows)
            x[:, 1] = (1.5 * RS + torch.arange(rows, dtype=F64) * pitch).repeat_interleave(columns)
            x[:, :2] += 0.2 * RS * (self.rand(self.N, 2) - 0.5)
            self.x[e] = x
            self.v[e] = 0
            self.v[e, :, 0] = 0.4 * float(self.rand(1)) * torch.randn(self.N, generator=self.gen, dtype=F64)
            self.v_prev[e] = self.v[e]
            stiffness_number = math.exp(math.log(2.0) + float(self.rand(1)) * (math.log(300.0) - math.log(2.0)))
            self.k[e] = stiffness_number * MASS / DT ** 2
            self.age[e] = 0
            self.life[e] = int(100 + 250 * float(self.rand(1)))
            self.last_g[e] = 0
            self.last_update[e] = 0
            self.log_scale[e] = 0.0                    # dimensionless: 1 = the inertia-only step

    def distances(self, x):
        diff = x[:, :, None, :] - x[:, None, :, :]
        return (diff.square().sum(-1) + self.eye).sqrt()            # the diagonal reads 1 m: never in contact

    def objective(self, x, y):
        """Incremental potential of every pile: inertia + contacts + walls + gravity. Shape (E,)."""
        k = self.k
        overlap = (2 * RS - self.distances(x)).clamp_min(0)
        floor = (RS - x[..., 1]).clamp_min(0)
        wall = (RS - (self.half[:, None] - x[..., 0].abs())).clamp_min(0)
        contact = 0.25 * k * overlap.square().sum(dim=(1, 2)) + 0.5 * k * (floor.square().sum(1) + wall.square().sum(1))
        inertia = MASS * (x - y).square().sum(dim=(1, 2)) / (2 * DT ** 2)
        return inertia + contact + GRAVITY * MASS * x[..., 1].sum(1)

    def predict(self):
        """(y, start): the inertial target, and the first guess with gravity only where the disc was falling."""
        y = self.x + DT * self.v
        share = (-(self.v[..., 1] - self.v_prev[..., 1]) / DT / GRAVITY).clamp(0, 1)
        start = y.clone()
        start[..., 1] -= DT ** 2 * GRAVITY * share
        return y, start

    def adjacency(self):
        near = (self.distances(self.x) < 2.2 * RS).to(torch.float32) + self.eye.to(torch.float32)
        return near / near.sum(-1, keepdim=True)

    def advance(self, new):
        """Step every pile to `new`, limited so that no hard cores can overlap; restart piles that ended or broke."""
        d = self.distances(self.x)
        bound = ((d - 2 * RC).clamp_min(0) / 2).min(dim=-1).values
        bound = torch.minimum(bound, (self.x[..., 1] - RC).clamp_min(0))
        bound = torch.minimum(bound, (self.half[:, None] - self.x[..., 0].abs() - RC).clamp_min(0))
        move = new - self.x
        move = move * (0.9 * bound / move.norm(dim=-1).clamp_min(1e-30)).clamp(max=1.0)[..., None]
        self.v_prev = self.v
        self.v = move / DT
        self.x = self.x + move
        self.age += 1
        broken = ~torch.isfinite(self.x).all(dim=(1, 2)) | (self.v.norm(dim=-1).max(dim=1).values > 20.0)
        self.reset(broken | (self.age >= self.life))
        return int(broken.sum())


def propose(net, g, last_g, last_update, log_scale, adjacency):
    """One update of the learned rule on a batch. g: (E, N, 3). Mirrors nedo_net.NaturalOptimizer.forward:
    the step is exp(log_scale) * RMS(g) * dt^2 / mass * direction, and `last_update` is the previous direction."""
    rms = g.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    features = torch.cat((soft_clip(g / rms), soft_clip(last_g / rms), soft_clip(last_update)), dim=-1).float()
    hidden = net.input_encoder(features)
    block = net.blocks[0]
    hidden = hidden + block.projection(adjacency @ block.norm1(hidden))
    hidden = hidden + block.mlp(block.norm2(hidden))
    hidden = net.output_norm(hidden)
    direction = torch.tanh(net.direction_head(hidden)) * PLANE
    raw_control = net.scale_head(hidden.mean(dim=1, keepdim=True))
    controller = net.CONTROL * torch.tanh(raw_control / net.CONTROL)
    log_scale = log_scale + controller.to(log_scale.dtype)      # bounded softly by a penalty in the loss, see main()
    update = log_scale.exp() * rms * (DT ** 2 / MASS) * direction.to(log_scale.dtype)
    return update, log_scale, direction, controller, raw_control


def teacher_step(net, piles, x, y, g, log_scale):
    """The warm-up's teacher: steepest descent on the normalised gradient, step length found by a safeguarded secant
    search on the true energy. Returns the direction, the log step scale (in the network's units) and the move."""
    rms = g.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    direction = torch.tanh(-(g / rms)) * PLANE.to(F64)
    line = rms * (DT ** 2 / MASS) * direction                           # the move for a scale of 1

    def slope(t):
        point = (x + t[:, None, None] * line).detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(piles.objective(point, y).sum(), point)
        return (grad * line).sum(dim=(1, 2))

    low, high = math.exp(net.LOG_MIN), math.exp(net.LOG_MAX)
    t_prev, d_prev = torch.zeros(piles.E, dtype=F64), (g * line).sum(dim=(1, 2))
    t = log_scale[:, 0, :2].mean(dim=1).exp().clamp(low, high)
    for _ in range(4):
        d = slope(t)
        secant = t - d * (t - t_prev) / (d - d_prev)
        usable = torch.isfinite(secant) & (secant > 0) & ((d - d_prev).abs() > 1e-300)
        fallback = torch.where(d < 0, 2.0 * t, 0.5 * t)                  # still going down: longer; overshot: shorter
        t_prev, d_prev = t, d
        t = torch.where(usable, secant, fallback).clamp(low, high)
    return direction, t.log(), t[:, None, None] * line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="w16")
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--blend", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    net = NaturalOptimizer(width=args.width)
    for head in (net.direction_head, net.scale_head):
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.iterations)
    piles = Piles(args.envs, seed=args.seed)
    out_dir = os.path.join(HERE, "results", "train")
    os.makedirs(out_dir, exist_ok=True)
    log, gains, started, broken_total = [], [], time.time(), 0
    pick = torch.Generator().manual_seed(100 + args.seed)

    def save():
        torch.save({"network": net.state_dict(),
                    "config": {"network": {"width": args.width, "depth": 1, "initial_scale": 1.0, "natural": True}}},
                   os.path.join(out_dir, f"{args.name}.pt"))

    for iteration in range(1, args.iterations + 1):
        updates = int(torch.randint(2, 9, (1,), generator=pick))
        warming = iteration <= args.warmup
        y, x = piles.predict()
        adjacency = piles.adjacency()
        x = x.requires_grad_(True)
        value = piles.objective(x, y)
        (g,) = torch.autograd.grad(value.sum(), x)
        first = value.detach()
        # Energy a diagonal step could remove, floored: a pile in free fall starts at its minimum.
        scale = (DT ** 2 * g.square().sum(dim=(1, 2)) / MASS).clamp_min(1e-5)
        last_g, last_update, log_scale = piles.last_g, piles.last_update, piles.log_scale
        loss = 0.0
        for _ in range(updates):
            update, new_scale, direction, controller, raw_control = propose(net, g.detach(), last_g, last_update, log_scale, adjacency)
            imitate = 1.0 if warming else max(0.0, 1.0 - (iteration - args.warmup) / max(args.blend, 1))
            if imitate > 0:
                target_direction, target_scale, move = teacher_step(net, piles, x.detach(), y, g.detach(), log_scale.detach())
                target_control = ((target_scale[:, None, None] - log_scale.detach()).clamp(-net.CONTROL, net.CONTROL) * PLANE.to(F64)).float()
                term = (direction - target_direction.float()).square().mean(dim=(1, 2)) + (controller - target_control).square().mean(dim=(1, 2))
                loss = loss + imitate * torch.nan_to_num(term, nan=0.0, posinf=0.0, neginf=0.0).mean() / updates
            if warming:
                # Follow the teacher's trajectory, so the piles stay healthy while the network is still wrong
                # (letting the untrained network drive them produced garbage states).
                log_scale = target_scale[:, None, None].expand(-1, 1, 3).clone()
                direction = target_direction.float()
                x = x.detach() + move
            else:
                log_scale = new_scale
                # no disc moves more than a radius per update, so a diverging pile cannot overflow and poison the batch
                x = x + update.clamp(-RS, RS)
                # Soft bounds instead of a clamp: a clamped scale passes no gradient back, and the controller then
                # stays at the floor for good (fourth smoke run). Also keep the controller out of saturation.
                loss = loss + (0.05 * ((net.LOG_MIN + 2.0 - log_scale[..., :2]).clamp_min(0).square().mean()
                                       + (log_scale[..., :2] - (net.LOG_MAX - 0.5)).clamp_min(0).square().mean())
                               + 1e-2 * (raw_control.abs() - 3.0).clamp_min(0).square().mean()) / updates
            x = x if x.requires_grad else x.requires_grad_(True)
            value = piles.objective(x, y)
            (g,) = torch.autograd.grad(value.sum(), x, retain_graph=not warming)
            last_g, last_update = g.detach(), direction.detach().to(F64)
            if not warming:
                loss = loss + torch.nan_to_num(torch.asinh((value - first) / scale), nan=0.0, posinf=0.0, neginf=0.0).mean() / updates
        gains.append(float(torch.nan_to_num(((value - first) / scale).detach(), nan=10.0).clamp(-10, 10).mean()))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
            optimizer.step()
        schedule.step()
        piles.last_g = torch.nan_to_num(last_g)
        piles.last_update, piles.log_scale = last_update, log_scale.detach().clamp(net.LOG_MIN, net.LOG_MAX)
        broken_total += piles.advance(x.detach())
        log.append(float(loss.detach()))
        if iteration % 250 == 0:
            print(f"{args.name} {iteration} {'imitation' if warming else ('blend' if iteration <= args.warmup + args.blend else 'energy')} loss {sum(log[-250:]) / 250:+.4f}   "
                  f"energy change at the last update {sum(gains[-250:]) / 250:+.3f}   broken piles {broken_total}   "
                  f"mean log step scale {float(piles.log_scale[..., :2].mean()):+.2f}   {time.time() - started:.0f} s", flush=True)
        if iteration % 2000 == 0:
            save()
        if time.time() - started > args.minutes * 60:
            print("time budget reached at iteration", iteration, flush=True)
            break
    save()
    json.dump({"config": vars(args), "loss": log, "gain": gains, "seconds": round(time.time() - started), "broken": broken_total},
              open(os.path.join(out_dir, f"{args.name}.json"), "w"))
    print("saved", os.path.join(out_dir, f"{args.name}.pt"), flush=True)


if __name__ == "__main__":
    main()
