#!/usr/bin/env python
"""Evaluate a network trained by train_particles.py on the unchanged pile tests (PREDICTIONS.md, addendum 5).

    python -I eval_trained.py results/train/w16.pt

Prints, next to the released network's numbers: the energy gap after k updates on the pile at three contact
stiffnesses, the closed loop with and without the truncation, and the frame-level outcomes at 10, 20, 40 passes.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch

import frame_bench
import probe as P
from nedo_net import load_official
from problems import pile

torch.set_num_threads(4)


def main():
    path = sys.argv[1]
    network = load_official(path)
    parameters = sum(p.numel() for p in network.parameters())
    print(f"{path}: {parameters} parameters, dimensionless step: {getattr(network, 'natural', False)}")
    out = {"path": path, "parameters": parameters}
    for stiffness in (2.5, 25.0, 250.0):
        problem = pile(stiffness)
        summary, info = P.run_dynamic(network, problem)
        row = summary["nedo"]
        loops = {str(k): P.run_closed_loop(network, problem, k, truncate=True) for k in (5, 10)}
        out[f"pile {stiffness:g}"] = {"gaps": summary, "closed_loop_truncated": loops}
        print(f"pile, k dt^2/m = {stiffness:g}:  this network " + "  ".join(f"r_{k}={v:.2e}" for k, v in row.items())
              + "   L-BFGS " + "  ".join(f"r_{k}={v:.2e}" for k, v in summary["lbfgs"].items())
              + "   XPBD GS r_10=%.2e" % summary["xpbd_gs"][10], flush=True)
        for k, c in loops.items():
            print(f"    closed loop with truncation, {k} updates per step: blew up at {c['blew_up_at_step']}, "
                  f"left {c['median_gap']:.2e}, smallest core gap {1000 * c['smallest_core_gap']:+.2f} mm", flush=True)
    for budget in (10, 20, 40):
        r = frame_bench.implicit("nedo", budget // 5, network)
        out[f"frame {budget}"] = r
        if not r.get("finite", True) or "squeeze_mm" not in r:
            print(f"frame level, {budget} passes: blew up", flush=True)
        else:
            print(f"frame level, {budget} passes (5 x {budget // 5}): deepest core gap {r['deepest_core_gap_mm']:+.2f} mm   "
                  f"squeeze {r['squeeze_mm']:.3f} mm   height {r['height_cm']:.1f} cm   jitter {r['jitter_cm_s']:.2f} cm/s", flush=True)
    json.dump(out, open(os.path.splitext(path)[0] + "_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
