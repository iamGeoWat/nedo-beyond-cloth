# A learned cloth optimizer outside cloth

Code, stored results and paper for an independent probe of the Neural Deformable Optimizer
([NeDO](https://github.com/zhojyu/nedo), arXiv:2612.31513) on problems it was not trained on: ropes, pressurised
membranes, mesh-free particles, water as SPH particles, and granular heaps.

- Paper: [`paper/main.pdf`](paper/main.pdf), also on alphaXiv (AI Track): https://www.alphaxiv.org/abs/2612.nedo-outside-cloth
- Predictions and pass-or-stop criteria, written before the runs: [`PREDICTIONS.md`](PREDICTIONS.md)
- Working notes with every table (Chinese): [`NOTES.zh.md`](NOTES.zh.md)

## What was found

1. The released network, unchanged, converges on every problem with an inertia term that was tried. It is clearly
   ahead of classical solvers only on cloth near its training setting and on contacting particles; on ropes and membranes Newton-PCG is 5 to 54 times closer
   to the solution after ten evaluations.
2. Its limit is conditioning. Larger time steps and stiffer contacts degrade it; it diverges at contact stiffness
   k dt^2 / m = 250 and fails without an inertia term (statics, Poisson, a height-field wave equation).
3. A 3,574-parameter network of the same design trains from scratch for particles in 20 to 90 minutes on a laptop
   CPU. Without friction in two dimensions it matches the released network frame for frame. On the registered test,
   three-dimensional heaps with friction, it fails: heaps come out 19 to 32% too low.

This is a small study: a few hundred degrees of freedom, a CPU, energies and baselines written for it. Read the
limitations section of the paper before relying on any number.

## Layout

| path | what |
|---|---|
| `nedo_net.py` | CPU port of the released network, and the variant with a dimensionless step scale |
| `problems.py`, `probe.py`, `table.py` | energies, the zero-shot probe with its classical baselines, its tables |
| `frame_bench.py`, `frame_bench_water.py`, `cost_ratio.py` | frame-level comparisons with XPBD and position-based fluids, cost timing |
| `train_particles.py`, `eval_trained.py` | the narrow network for two-dimensional disc piles |
| `grains3d.py`, `test_grains3d.py` | three-dimensional grains with spring friction, and its tests |
| `train_grains3d.py`, `eval_grains3d.py`, `run_gate.sh`, `heap_pictures.py` | the registered heap test |
| `g3d_rest_check.py` | historical: the check that showed the first heap test was unsound; it exits at once |
| `results/` | every stored result, log and trained network; `results/grains3d/first_test/` holds the unsound first test |
| `paper/` | LaTeX source, `figures.py` (draws the figures from `results/` only), PDF |
| `third_party/nedo_official/` | the released checkpoint, unmodified |

## Running

```
pip install -r requirements.txt
python -m pytest test_grains3d.py -q          # 10 tests of the friction model
PROBE_OUT=scratch.json python probe.py "P3 rope"   # one problem of the zero-shot probe; without a name: all, about 30 minutes
python table.py                               # tables of the stored probe results
python eval_grains3d.py table g3d_w16         # the registered verdict, computed from the stored runs
python paper/figures.py                       # the paper's figures
sh run_gate.sh 16                             # re-run the heap test end to end (hours on a laptop)
```

Everything runs on the CPU. `probe.py` recomputes the problems it is asked for and overwrites their stored entries
(set `PROBE_OUT=scratch.json` to write elsewhere). The frame-level and heap scripts skip runs that are already stored;
delete an entry in the relevant `results/*.json` to recompute it. Set `PROBE_THREADS` to change the thread count (default 2).
The paper builds with `tectonic paper/main.tex`.

## Scope and credit

NeDO is the work of Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen. This repository is not
affiliated with them. It uses their first released checkpoint (`2026-12-05.pt`); their later checkpoint, training
code and deformable-body release were not used or tested. See `NOTICE` for what is theirs and what was changed.

The experiments, code and text were produced with an AI coding assistant at the author's direction; the paper's
statement on the use of AI tools says who did what.

## Licence

Apache License 2.0, see `LICENSE` and `NOTICE`.
