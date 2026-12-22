"""Print the saved probe results as a table."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
merged = {}
for name in ("probe.json", "probe_b.json", "probe_c.json"):
    path = os.path.join(HERE, "results", name)
    if os.path.exists(path):
        merged.update(json.load(open(path)))
for name, e in merged.items():
    print(f"\n== {name}  ({e['seconds']} s)  " + "  ".join(f"{k}={v:.3g}" for k, v in e["info"].items()))
    for m, row in e["gaps"].items():
        print(f"   {m:16s} " + "  ".join(f"r_{k}={v:.2e}" for k, v in row.items()))
    for k, c in e.get("closed_loop", {}).items():
        print(f"   closed loop, {k} updates/step: blew_up_at={c['blew_up_at_step']} median_gap={c['median_gap']:.2e} worst={c['worst_gap']:.2e}")
