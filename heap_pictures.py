#!/usr/bin/env python
"""Side views of the heaps at the end of the gate's runs, one row per initial cloud, one column per method.

    python -I heap_pictures.py [g3d_w16]          # writes results/grains3d/heaps_g3d_w16.png

Every sphere is drawn at its true size, far ones first and darker, so the picture is what a camera level with the
floor would see. All panels share one scale. Under each panel: height, runout, and how fast the heap still moves.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "grains3d")
RS_CM = 1.0
SEEDS = (0, 1, 2, 3, 4)
INK, MUTED, FLOOR = "#1f2328", "#59636e", "#8c959f"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "g3d_w16"
    results = json.load(open(os.path.join(OUT, "outcomes.json")))
    columns = [("reference, friction 0.5", "converged reference"), (f"{tag}, 5 x 4", "small network, 20 gradients a frame"),
               ("XPBD jacobi, B=60", "XPBD Jacobi, 60 passes"), ("XPBD jacobi, B=100", "XPBD Jacobi, 100 passes"),
               ("XPBD gs, B=320", "XPBD Gauss-Seidel, 320 passes")]
    columns = [(key, title) for key, title in columns if any(f"{key}, seed {s}" in results for s in SEEDS)]
    figure, axes = plt.subplots(len(SEEDS), len(columns), figsize=(4.2 * len(columns), 2.5 * len(SEEDS)), squeeze=False)
    for row, seed in enumerate(SEEDS):
        for col, (key, title) in enumerate(columns):
            ax = axes[row, col]
            name = f"{key}, seed {seed}"
            path = os.path.join(OUT, name.replace(" ", "_").replace(",", "").replace("=", "") + "_final.npy")
            ax.set_xlim(-26, 26)
            ax.set_ylim(-0.4, 24.8)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.plot([-26, 26], [0, 0], color=FLOOR, linewidth=1)
            if row == 0:
                ax.set_title(title, fontsize=10, color=INK, pad=6)
            if col == 0:
                ax.text(-26, 23.8, f"cloud {seed + 1}", fontsize=8, color=MUTED, va="top")
            r = results.get(name)
            if r is None or not r.get("finite", True) or not os.path.exists(path):
                ax.text(0, 8, "blew up" if r is not None else "not run", ha="center", fontsize=9, color=MUTED)
                continue
            x = 100 * np.load(path)
            x[:, [0, 2]] -= np.median(x[:, [0, 2]], axis=0)
            order = np.argsort(x[:, 2])                                   # far to near
            depth = (x[order, 2] - x[:, 2].min()) / max(np.ptp(x[:, 2]), 1e-9)
            shade = plt.cm.Blues(0.75 - 0.5 * depth)                      # one hue; the near spheres are lighter
            ax.add_collection(EllipseCollection(np.full(len(x), 2 * RS_CM), np.full(len(x), 2 * RS_CM), np.zeros(len(x)),
                                                units="xy", offsets=x[order][:, :2], transOffset=ax.transData,
                                                facecolors=shade, edgecolors="white", linewidths=0.3))
            ax.text(0, -1.6, f"height {r['height_cm']:.1f} cm · runout {r['runout_cm']:.1f} cm · still moving at {r['jitter_cm_s']:.2f} cm/s",
                    ha="center", va="top", fontsize=7.5, color=MUTED)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.04, wspace=0.03, hspace=0.32)
    target = os.path.join(OUT, f"heaps_{tag}.png")
    figure.savefig(target, dpi=170, facecolor="white")
    print(target)


if __name__ == "__main__":
    main()
