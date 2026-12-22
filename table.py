"""Markdown tables of the probe results (merged from results/probe*.json)."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
merged = {}
for name in ("probe.json", "probe_b.json", "probe_c.json", "probe_particles2.json", "probe_pile_soft.json", "probe_pile_hard.json"):
    path = os.path.join(HERE, "results", name)
    if os.path.exists(path):
        merged.update(json.load(open(path)))
ORDER = ["P0 cloth dt=1/300", "P2 cloth, 40% pinned", "P3 rope", "P4 balloon, constant pressure", "P4 balloon, ideal gas",
         "P6 particles, neighbour graph", "P6 particles, no edges", "P1 cloth dt=1/120", "P1 cloth dt=1/60",
         "P1 cloth dt=1/30", "P3 rope, 100x stiffer"]
STATIC = ["P7 cloth (static)", "P8 graph layout (static)", "P9 Poisson (static, three fields)", "P9 Poisson (static, scalar in x)"]


def fmt(v):
    if not math.isfinite(v):
        return "diverged"
    if v >= 1.0:
        return f"{v:.1e} (worse than start)"
    return f"{v:.1e}"


print("| problem | condition number | NeDO, 10 updates | Newton-PCG, 10 | L-BFGS, 10 | gradient descent, 10 | NeDO, 40 | closed loop, 10 updates per step |")
print("|---|---|---|---|---|---|---|---|")
for name in ORDER:
    if name not in merged:
        continue
    e = merged[name]; g = e["gaps"]; c = e["closed_loop"]["10"]
    loop = "blew up" if c["blew_up_at_step"] is not None else f"{c['median_gap']:.1e}"
    print(f"| {name} | {e['info']['condition_jacobi']:.0f} | {fmt(g['nedo']['10'])} | {fmt(g['newton_pcg']['10'])} | "
          f"{fmt(g['lbfgs']['10'])} | {fmt(g['gd']['10'])} | {fmt(g['nedo']['40'])} | {loop} |")
print()
print("| static problem | NeDO, 40 | NeDO, 300 | L-BFGS, 40 | L-BFGS, 300 | Newton-PCG, 300 |")
print("|---|---|---|---|---|---|")
for name in STATIC:
    if name not in merged:
        continue
    g = merged[name]["gaps"]
    print(f"| {name} | {fmt(g['nedo']['40'])} | {fmt(g['nedo']['300'])} | {fmt(g['lbfgs']['40'])} | {fmt(g['lbfgs']['300'])} | {fmt(g['newton_pcg']['300'])} |")

print()
print("| pile | NeDO, 10 | L-BFGS, 10 | XPBD Gauss-Seidel, 10 | XPBD Jacobi, 10 | closed loop 10/step: left, smallest core gap | same with truncation |")
print("|---|---|---|---|---|---|---|")
for name in sorted(n for n in merged if n.startswith("P10")):
    e = merged[name]; g = e["gaps"]

    def loop(c):
        if c["blew_up_at_step"] is not None:
            return f"blew up at step {c['blew_up_at_step']}"
        return f"{c['median_gap']:.1e}, {c['smallest_core_gap'] * 1000:+.2f} mm"

    print(f"| {name} | {fmt(g['nedo']['10'])} | {fmt(g['lbfgs']['10'])} | {fmt(g['xpbd_gs']['10'])} | {fmt(g['xpbd_jacobi']['10'])} | "
          f"{loop(e['closed_loop']['10'])} | {loop(e['closed_loop_truncated']['10'])} |")
