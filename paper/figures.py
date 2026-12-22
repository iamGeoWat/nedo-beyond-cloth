#!/usr/bin/env python
"""Figures of the write-up, drawn from the stored results only (nothing is recomputed).

    python -I paper/figures.py        # writes paper/figures/*.pdf and *.png

One colour per method in every figure. Text is never drawn in a series colour.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"nedo": "#257de0", "newton": "#f47230", "lbfgs": "#00b894", "xpbd_jacobi": "#f2a600", "xpbd_gs": "#ee7fac",
         "narrow": "#008a17"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.linewidth": 0.8, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def load(*names):
    merged = {}
    for name in names:
        merged.update(json.load(open(os.path.join(RES, name))))
    return merged


def save(figure, name):
    figure.savefig(os.path.join(OUT, name + ".pdf"), facecolor="white")
    figure.savefig(os.path.join(OUT, name + ".png"), dpi=200, facecolor="white")
    plt.close(figure)
    print(name)


def quiet(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def zero_shot():
    data = load("probe.json", "probe_b.json", "probe_c.json", "probe_particles2.json", "probe_water_sph.json")
    rows = [("P6 particles, no edges", "soft particles, no edges given"),
            ("P6 particles, neighbour graph", "soft particles, neighbour graph"),
            ("P12 water as particles (SPH column), compression about 3%", "SPH water column"),
            ("P3 rope", "rope"), ("P2 cloth, 40% pinned", "cloth, 40% of vertices pinned"),
            ("P4 balloon, ideal gas", "membrane, ideal-gas pressure"),
            ("P4 balloon, constant pressure", "membrane, constant pressure"),
            ("P0 cloth dt=1/300", "cloth, step 1/300 s (training setting)"),
            ("P1 cloth dt=1/120", "cloth, step 1/120 s"), ("P1 cloth dt=1/60", "cloth, step 1/60 s"),
            ("P3 rope, 100x stiffer", "rope, 100x stiffer"), ("P1 cloth dt=1/30", "cloth, step 1/30 s")]
    rows.sort(key=lambda r: data[r[0]]["info"]["condition_jacobi"])
    figure, ax = plt.subplots(figsize=(6.5, 3.5))
    methods = [("nedo", "NeDO, released network"), ("newton", "Newton-PCG"), ("lbfgs", "L-BFGS")]
    for y, (key, label) in enumerate(rows):
        gaps = data[key]["gaps"]
        values = {"nedo": gaps["nedo"]["10"], "newton": gaps["newton_pcg"]["10"], "lbfgs": gaps["lbfgs"]["10"]}
        ax.plot([min(values.values()), max(values.values())], [y, y], color=GRID, linewidth=1.5, zorder=1)
        for name, _ in methods:
            ax.scatter(values[name], y, s=46, color=COLOR[name], edgecolor="white", linewidth=1.2, zorder=3)
    labels = []
    for key, label in rows:
        kappa = data[key]["info"]["condition_jacobi"]
        labels.append(f"{label}   [{'indefinite' if not math.isfinite(kappa) else f'{kappa:.0f}'}]")
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(8e-6, 1.5)
    ax.set_xlabel("energy gap left after 10 updates, relative to the start of the step")
    quiet(ax)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, color=COLOR[name], label=label)
               for name, label in methods]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, labelcolor=INK,
              handletextpad=0.2, columnspacing=1.6)
    ax.text(-0.01, 1.045, "problem   [condition number]", transform=ax.transAxes, ha="right", va="bottom", color=MUTED)
    figure.subplots_adjust(left=0.40, right=0.985, top=0.90, bottom=0.13)
    save(figure, "zero_shot")


def pile_frames():
    bench = json.load(open(os.path.join(RES, "frame_bench.json")))
    narrow = json.load(open(os.path.join(RES, "train", "w16_eval.json")))
    reference = bench["reference: implicit, converged"]
    series = {"xpbd_jacobi": ("XPBD, Jacobi", "XPBD small steps, Jacobi, B={b}"),
              "xpbd_gs": ("XPBD, Gauss-Seidel", "XPBD small steps, Gauss-Seidel, B={b}"),
              "lbfgs": ("L-BFGS", "L-BFGS 5 x {k}, B={b}"), "nedo": ("NeDO, released (96 wide)", "NeDO 5 x {k}, B={b}")}
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    panels = (("squeeze_mm", reference["squeeze_mm"], "squeeze of the pile, relative to the converged solution"),
              ("jitter_cm_s", None, "speed left in the settled pile (cm/s)"))
    for ax, (field, scale, title) in zip(axes, panels):
        ends = []
        for name, (label, pattern) in series.items():
            xs, ys = [], []
            for b in (10, 20, 40, 80, 160, 320):
                run = bench.get(pattern.format(b=b, k=b // 5))
                if run is not None and run["finite"]:
                    xs.append(b)
                    ys.append(run[field] / (scale or 1.0))
            ax.plot(xs, ys, color=COLOR[name], linewidth=2, marker="o", markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.9, solid_capstyle="round")
            ends.append((xs[-1], ys[-1], label))
        xs = [10, 20, 40]
        ys = [narrow[f"frame {b}"][field] / (scale or 1.0) for b in xs]
        ax.plot(xs, ys, color=COLOR["narrow"], linewidth=2, marker="o", markersize=4.5, markeredgecolor="white",
                markeredgewidth=0.9)
        ends.append((xs[-1], ys[-1], "narrow network (16 wide)"))
        if field == "squeeze_mm":
            ax.axhline(1.0, color=INK, linewidth=0.8)
            ax.text(380, 1.0, "converged", color=MUTED, va="bottom", ha="right", fontsize=7)
        else:
            ax.axhline(reference[field], color=INK, linewidth=0.8)
            ax.text(380, reference[field], "converged", color=MUTED, va="bottom", ha="right", fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([10, 20, 40, 80, 160, 320], ["10", "20", "40", "80", "160", "320"])
        ax.minorticks_off()
        ax.set_xlim(8.5, 400)
        ax.set_xlabel("passes over the contacts per 1/60 s frame")
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=6)
        quiet(ax, "y")
        ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=COLOR[n], linewidth=2, marker="o", markersize=4.5, label=l) for n, l in
               (("xpbd_jacobi", "XPBD, Jacobi"), ("xpbd_gs", "XPBD, Gauss-Seidel"), ("lbfgs", "L-BFGS"),
                ("nedo", "NeDO, released (96 wide)"), ("narrow", "our narrow network (16 wide)"))]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, labelcolor=INK, handletextpad=0.4,
                  columnspacing=1.6, fontsize=7.5)
    figure.subplots_adjust(left=0.07, right=0.985, top=0.76, bottom=0.15, wspace=0.22)
    save(figure, "pile_frames")


def heap_name(key, seed):
    return f"{key}, seed {seed}".replace(" ", "_").replace(",", "").replace("=", "") + "_final.npy"


def heaps():
    results = json.load(open(os.path.join(RES, "grains3d", "outcomes.json")))
    columns = [("reference, friction 0.5", "converged solution"), ("g3d_w16, 5 x 4", "narrow network"),
               ("XPBD jacobi, B=100", "XPBD Jacobi, 100"), ("XPBD gs, B=320", "XPBD Gauss-Seidel, 320")]
    seeds = (0, 2)
    figure, axes = plt.subplots(len(seeds), len(columns), figsize=(6.5, 3.1))
    for row, seed in enumerate(seeds):
        for col, (key, title) in enumerate(columns):
            ax = axes[row, col]
            x = 100 * np.load(os.path.join(RES, "grains3d", heap_name(key, seed)))
            x[:, [0, 2]] -= np.median(x[:, [0, 2]], axis=0)
            order = np.argsort(x[:, 2])
            depth = (x[order, 2] - x[:, 2].min()) / max(np.ptp(x[:, 2]), 1e-9)
            ax.add_collection(EllipseCollection(np.full(len(x), 2.0), np.full(len(x), 2.0), np.zeros(len(x)), units="xy",
                                                offsets=x[order][:, :2], transOffset=ax.transData,
                                                facecolors=plt.cm.Blues(0.75 - 0.5 * depth), edgecolors="white",
                                                linewidths=0.25))
            ax.plot([-19, 19], [0, 0], color="#8c959f", linewidth=0.8)
            ax.set_xlim(-19, 19)
            ax.set_ylim(-4.0, 18.5)
            ax.set_aspect("equal")
            ax.axis("off")
            if row == 0:
                ax.set_title(title, fontsize=7.5, color=INK, pad=3)
            r = results[f"{key}, seed {seed}"]
            ax.text(0, -1.0, f"{r['height_cm']:.1f} cm high, {r['jitter_cm_s']:.2f} cm/s", ha="center", va="top",
                    fontsize=7, color=MUTED)
    figure.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.01, wspace=0.02, hspace=0.02)
    save(figure, "heaps")


def heap_heights():
    results = json.load(open(os.path.join(RES, "grains3d", "outcomes.json")))
    rows = [("reference, friction 0.5", "converged solution", INK),
            ("g3d_w16, 5 x 4", "narrow network, 16 wide (the registered test)", COLOR["narrow"]),
            ("g3d_w32, 5 x 4", "narrow network, 32 wide", COLOR["narrow"]),
            ("g3d_w16_reach6, 5 x 4", "16 wide, retrained with a longer pair list", COLOR["narrow"]),
            ("XPBD jacobi, B=20", "XPBD Jacobi, 20 passes", COLOR["xpbd_jacobi"]),
            ("XPBD jacobi, B=60", "XPBD Jacobi, 60 passes", COLOR["xpbd_jacobi"]),
            ("XPBD jacobi, B=100", "XPBD Jacobi, 100 passes", COLOR["xpbd_jacobi"]),
            ("XPBD gs, B=20", "XPBD Gauss-Seidel, 20 passes", COLOR["xpbd_gs"]),
            ("XPBD gs, B=60", "XPBD Gauss-Seidel, 60 passes", COLOR["xpbd_gs"]),
            ("XPBD gs, B=320", "XPBD Gauss-Seidel, 320 passes", COLOR["xpbd_gs"]),
            ("L-BFGS, 5 x 8", "L-BFGS, 40 gradients", COLOR["lbfgs"])]
    figure, ax = plt.subplots(figsize=(6.5, 3.0))
    target = np.mean([results[f"reference, friction 0.5, seed {s}"]["height_cm"] for s in range(5)])
    ax.axvspan(0.9 * target, 1.1 * target, color="#f0f0f0", zorder=0)
    ax.axvline(target, color=INK, linewidth=0.8, zorder=1)
    ax.text(target, -0.72, "within 10% of the converged mean", ha="center", va="bottom", color=MUTED, fontsize=7)
    for y, (key, label, color) in enumerate(rows):
        heights = [results[f"{key}, seed {s}"]["height_cm"] for s in range(5)]
        ax.plot([min(heights), max(heights)], [y, y], color=GRID, linewidth=1.5, zorder=1)
        ax.scatter(heights, [y] * 5, s=13, color=color, alpha=0.45, linewidth=0, zorder=2)
        ax.scatter(np.mean(heights), y, s=50, color=color, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(rows)), [label for _, label, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -1.5)
    ax.set_xlim(0, 18.5)
    ax.set_xlabel("height of the heap after 3 s (cm)")
    quiet(ax)
    figure.subplots_adjust(left=0.40, right=0.985, top=0.99, bottom=0.14)
    save(figure, "heap_heights")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    zero_shot()
    pile_frames()
    heaps()
    heap_heights()
