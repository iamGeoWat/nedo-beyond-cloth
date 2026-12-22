#!/usr/bin/env python
"""How expensive is one network update compared with one pass over the contacts? (timing on this machine)

    python -I cost_ratio.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch

from nedo_net import History, LearnedOptimizer, MeshGraph

N = 50_000


def timed(fn, sync, repeats=20):
    for _ in range(3):
        fn()
    sync()
    t0 = time.time()
    for _ in range(repeats):
        fn()
    sync()
    return (time.time() - t0) / repeats


def main():
    for device in ("cpu", "mps"):
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        dev = torch.device(device)
        sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
        torch.manual_seed(0)
        x = torch.rand(N, 3, device=dev)
        pinned = torch.zeros(N, dtype=torch.bool, device=dev)
        row = [device]
        for neighbours, label in ((3, "granular, ~6 contacts per particle"), (25, "SPH, ~50 neighbours per particle")):
            i = torch.arange(N, device=dev).repeat_interleave(neighbours)
            j = torch.randint(0, N, (N * neighbours,), device=dev)

            def gradient_pass():
                d = x[i] - x[j]
                dist = d.norm(dim=-1)
                force = ((0.05 - dist).clamp_min(0) / dist.clamp_min(1e-9))[:, None] * d
                out = torch.zeros_like(x)
                out.index_add_(0, i, force)
                out.index_add_(0, j, -force)
                return out

            t_grad = timed(gradient_pass, sync)
            row.append((label, t_grad))
        edges = torch.stack((torch.arange(N - 1), torch.arange(1, N)), dim=1)
        for width in (96, 16):
            net = LearnedOptimizer(width=width).to(dev).eval()
            graph = MeshGraph(edges, N)
            graph.sources, graph.destinations, graph.degree = graph.sources.to(dev), graph.destinations.to(dev), graph.degree.to(dev)
            history = History.zeros(x[None].float(), 1e-4)
            g = torch.randn(1, N, 3, device=dev)
            t_net = timed(lambda: net(g, history, pinned, graph), sync)
            params = sum(p.numel() for p in net.parameters())
            for label, t_grad in row[1:]:
                print(f"{device}: network width {width} ({params} parameters): {1e9 * t_net / N:7.1f} ns per particle-update; "
                      f"one pass ({label}): {1e9 * t_grad / N:6.1f} ns per particle; network / pass = {t_net / t_grad:5.1f}")


if __name__ == "__main__":
    main()
