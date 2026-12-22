# Zero-shot probe of the released NeDO network outside cloth — predictions

> Published copy of the record kept during the work. Two kinds of wording were changed for publication and nothing else:
> the person directing the work is called "the author", and mentions of unrelated work sharing the machine were generalised.
> "I" in this file is the AI assistant that carried out the work (see the statement on the use of AI tools in the paper).

Written 2026-12-07 15:10, before any run of `probe.py`.

## What is tested

The official checkpoint (`checkpoints/2026-12-05.pt`, 113,574 parameters, Apache-2.0, zhojyu/nedo) is used
unchanged as the update rule of an implicit-Euler step. Only the energy changes. There is **no contact and no
truncation (DAT)** in any test, so this probes the optimizer's convergence, not NeDO's penetration-free guarantee.

Measure: relative energy gap `r_k = (G(x_k) - G*) / (G(x_0) - G*)` after `k` updates, where `G` is the incremental
potential of one time step (or the static energy), `x_0` the inertial prediction and `G*` the converged minimum.
One update costs one gradient evaluation. Classical methods get the same number of gradient-sized evaluations.

## Predictions

| # | Problem | Prediction |
|---|---|---|
| P0 | Cloth near the training setting (dt = 1/300, garment-like resolution) | `r_10 <= 1e-2`; within 3x of Jacobi-PCG's `r_10` (either way); plain gradient descent `r_10 >= 0.3`. Energy removed per update between 0.2 and 0.5 (the paper reports 0.34). |
| P1 | Same cloth, larger time steps | dt = 1/120: `r_10 <= 0.1`. dt = 1/60: `r_10 >= 0.1` (clearly worse). dt = 1/30: `r_10 >= 0.5` or the closed-loop rollout blows up. |
| P2 | Cloth with 40% of the vertices pinned | `r_10 <= 0.05`, closed loop stable. (Porters report erratic behaviour; the official code leaves pinned vertices out of the normalisation, so I expect it to be fine.) Confidence low. |
| P3 | Rope (chain), cloth-like stiffness | `r_10 <= 0.05`. Rope 100x stiffer: `r_10 >= 0.3`. |
| P4 | Closed membrane under internal pressure | constant pressure: `r_10 <= 0.05`; ideal-gas pressure (global coupling through the volume): `r_10 <= 0.1`. |
| P6 | 2-D soft particles (crowd / granular without hard contact) | neighbour graph: `r_10 <= 0.05`; no edges at all: within 2x of that. |
| P7 | Statics: the same cloth with no inertia term | `r_40 >= 0.1`; Jacobi-PCG at least 10x lower gap at k = 40. |
| P8 | Graph layout (spring + repulsion energy, no inertia) | `r_40 >= 0.3` or divergence. |
| P9 | Poisson equation on a grid (scalar unknown, no inertia) | `r_40 >= 0.3`; PCG far lower. |

## Reading

- P0 is the sanity check of my port. If it fails, nothing else is interpretable.
- P1–P6 are the "use it directly beyond cloth" question. P7–P9 are the "no inertia" boundary I expect it not to cross.

## Addendum, written 2026-12-08 before running the pile test

Question: does the lead NeDO showed on soft particles survive in a real granular setting, i.e. discs falling into a
narrow box under gravity and settling into a pile 25 layers deep, with stiffer contacts?

Setup: 300 discs in the x-y plane, penalty contact on a soft shell (radius 1.0 cm) around a hard core (0.9 cm), floor
and walls, dt = 1/300 s, the start of each step chosen the way the official code does it (gravity added only where the
particle was accelerating downwards in the previous step). Contact stiffness is set by k dt^2 / m = 2.5 (as soft as the
earlier particle test), 25 (the bottom of the pile is squeezed by about 1% of a radius) and 250.
Extra baseline: XPBD with the matching compliance, Gauss-Seidel and Jacobi with averaging, the solvers games use for
particles. Extra check: NeDO in closed loop with a truncation that lets each disc move at most 0.45 of its smallest
core gap per update, and the smallest core gap seen over the run.

| # | Prediction |
|---|---|
| Q1 | k dt^2/m = 2.5: NeDO `r_10 <= 1e-3`, at least 2x lower than L-BFGS. |
| Q2 | k dt^2/m = 25: NeDO `r_10 <= 0.05`; within 3x of L-BFGS either way. |
| Q3 | k dt^2/m = 250: NeDO `r_10 >= 0.2`; within 3x of the best classical method (no lead left). |
| Q4 | XPBD Gauss-Seidel after 10 iterations is at least 3x worse than NeDO at 2.5 and at 25; XPBD Jacobi is worse than Gauss-Seidel. |
| Q5 | With the truncation, the smallest core gap never goes below zero in any of the three runs, and the run does not blow up. At 2.5 the energy left per step rises (truncation blocks part of the update); at 25 it stays within 3x of the run without truncation. |

If Q2 and Q3 hold as written, the particle direction is "works, but on par with classical once contacts are hard", and
its value would have to come from the guarantee and from retraining, not from the released network.

## Addendum 2, written 2026-12-09 before running the water tests

Question from the author: can the particle direction extend to bodies of water and water surfaces?

- P11, water surface as a height field: a 20 x 20 grid whose nodes move only vertically and are coupled to their
  neighbours like a membrane (the linear wave equation, implicit Euler). Stiffness is (c dt / dx)^2 = 2.5, 25, 250.
  A zero-mean pressure patch circles the basin so the waves stay alive. Only the vertical part of the update is kept.
- P12, water as particles: a 15 x 20 block of SPH particles (2-D) collapsing in a box, with a one-sided penalty on
  compression (poly6 kernel, support 2.2 spacings). The penalty is set so the bottom of the column is compressed by
  about 3% or about 0.3%. No position-based-fluids baseline is run.

| # | Prediction |
|---|---|
| W1 | Height field at 2.5 and 25: NeDO `r_10 <= 0.05` and within 3x of L-BFGS either way; Newton-PCG at least 10x lower (the problem is linear). At 250: `r_10 >= 0.2` or divergence. Confidence 70%. |
| W2 | SPH column at 3%: NeDO `r_10 <= 0.05`, within 3x of L-BFGS, closed loop with 10 updates per step does not blow up. At 0.3%: `r_10 >= 0.2` or the closed loop blows up. Confidence 55%. |

## Addendum 3, written 2026-12-11 before running the frame-level, equal-cost comparison

Why: every comparison so far gave each method the same number of iterations inside one implicit step. That is not what
a game pays for. Two things were missing: (1) the incumbent used the way its authors recommend, XPBD with small steps
(many substeps, one iteration each); (2) cost. One NeDO update is a gradient pass plus the network; the paper's own
profile on an RTX 4090 puts the network at about twice the gradient for cloth, and a particle gradient is cheaper than
a cloth gradient. The paper's ablation also shows a network of width 16 (about 30x cheaper) converging almost as well,
but no such weights are released.

Setup: the disc pile again (300 frictionless discs, 2-D), contact stiffness as in the "25" case, simulated for 2 s
with a frame of 1/60 s. Each method gets B passes over the contacts per frame, B = 5, 10, 20, 40.
- XPBD small steps: B substeps, one pass each; Jacobi with averaging (the parallel form) and Gauss-Seidel.
- NeDO (released network, with the non-overlap truncation): 5 substeps of 1/300 s, B/5 updates each. Its passes are
  counted as gradient passes only, i.e. the network is treated as free. That is the most favourable accounting.
- L-BFGS (memory 5, line search, evaluations counted): 5 substeps, B/5 evaluations each.
- Reference: implicit Euler at 1/300 s solved to convergence.
Outcomes: deepest hard-core overlap during the run, mean soft-shell overlap at the end (how squeezed the pile is),
height of the pile, and jitter (RMS speed over the last 0.5 s, which should go to zero).

| # | Prediction |
|---|---|
| F1 | At B = 10, XPBD small steps (Jacobi) is at least as good as NeDO on jitter and on squeeze (within 1.5x of the reference squeeze), while NeDO with 2 updates per substep is visibly under-converged (squeeze more than 1.5x the reference). |
| F2 | At B = 20 and 40 both reach the reference squeeze within 20% and jitter below 1 cm/s; neither is clearly ahead. |
| F3 | NeDO never lets hard cores overlap (truncation); XPBD has no such guarantee and shows some overlap at B = 5. |
| F4 | Overall: with the network counted as free, NeDO needs at least as many passes as XPBD small steps for the same quality. Probability 0.75. If so, the released network has no practical case for granular piles, and a narrower retrained one would have to win on convergence it has not shown. |

## Addendum 4, written 2026-12-11 before the frame-level comparison for water

Result of addendum 3 first, since it changes what is worth testing: with the network counted as free, NeDO beat XPBD
small steps in its parallel (Jacobi) form by a wide margin on squeeze and overlap and matched it on jitter; my
prediction F4 was wrong. At true cost the released network (15-18 contact passes per update on this machine) has no
case for granular piles. For SPH the network costs only 2-5 neighbour passes, so water is where the released network
could win at true cost.

Setup: the 2-D SPH column (300 particles, 20 layers) collapsing in a box for 2 s, frame 1/60 s, stiffness set for about
0.3% compression at the bottom. The density kernel is changed from poly6 to the spiky kernel for every method, because
poly6 has no short-range repulsion and lets particles clump. Each method gets B passes over the neighbours per frame.
- Position-based fluids with XPBD compliance matched to the same stiffness, small steps: B substeps, one Jacobi pass each.
- NeDO (released network, no truncation: a fluid has no hard cores): 5 substeps of 1/300 s, B/5 updates each.
- L-BFGS (memory 5): 5 substeps, B/5 evaluations each.
- Reference: implicit Euler at 1/300 s solved to convergence.
Outcomes: mean and largest compression (density above rest density) over the run, height of the settled water, jitter
at rest, closest approach of two particles (clumping), blow-ups.

| # | Prediction |
|---|---|
| G1 | With the network free, NeDO reaches a given mean compression with at most half the passes that position-based fluids need (it did better than that on the pile). Probability 0.6. |
| G2 | Counting the released network at 3 passes per update, NeDO at B = 10 gradient passes (40 pass-equivalents) is no better than position-based fluids at B = 40. Probability 0.6. So at true cost: roughly a tie, no clear win. |
| G3 | NeDO does not blow up at B >= 10; at B = 5 it may. |

## Addendum 5, written 2026-12-11 before training any network of my own

The case for particles now rests on one untested premise: that a narrow network, cheap enough to pay for itself,
keeps the convergence the released 96-wide network shows on particles. No narrow weights are released and neither is
the training code, so I train one from scratch.

Setup: the released architecture at width 16 (3,574 parameters), trained without any labels on batches of 2-D disc
piles (240 discs, random box widths, contact stiffness k dt^2 / m drawn log-uniformly from 2 to 300, dt = 1/300 s).
Each training iteration unrolls 2-8 updates on the current implicit step of every pile, with the loss equal to the
incremental potential of the iterates (normalised per pile); the piles then advance with the network's own result.
Gradients fed to the network are detached, as in the released code. Training time budget: 2 hours on this machine.
Evaluation is the unchanged pile test of 2026-12-08 and the frame-level benchmark of addendum 3.

| # | Prediction |
|---|---|
| T1 | On the pile at k dt^2/m = 25 the narrow network reaches `r_10 <= 1.4e-2`, i.e. within 2x of the released network (7.0e-3). Probability 0.45. |
| T2 | At 250, where the released network diverges, the narrow one (trained on that range) does not: `r_10 < 1`, and the closed loop with truncation runs without blowing up. Probability 0.6. |
| T3 | Frame level, 20 passes per frame (5 x 4): squeeze within 1.5x of the reference and no hard-core overlap. Probability 0.4. |
| T4 | If T1 fails by a wide margin (r_10 above 5e-2, no better than XPBD Gauss-Seidel), I stop this direction. |

## Addendum 6, written 2026-12-11 before building the 3-D frictional test. This is the gate for the particle direction.

Agreed with the author on 2026-12-11: two days, criteria fixed first, stop if the gate is not passed.

Why this gate: everything so far is 2-D and frictionless. Grains without friction do not pile, they spread like a
liquid. A sand solver that cannot do 3-D with friction has nothing to stand on. (Water is not part of the gate: a
separate small network for water would be acceptable.)

Setup:
- Spheres in 3-D without rotation, penalty contact on a soft shell (1.0 cm) around a hard core (0.9 cm), Coulomb
  friction between spheres and with the floor through a lagged, smoothed friction potential (normal forces and contact
  normals taken at the start of the time step), implicit Euler at 1/300 s.
- Test: a column of about 500 spheres (6 x 6 base, 14 layers), friction 0.5, contact stiffness k dt^2/m = 25, released
  on an open floor and followed for 2 s. A frictionless run is the sanity check that friction is what holds the pile.
- Outcomes: final height, runout (how far the pile spreads), jitter at rest, deepest hard-core overlap.
- Network: the dimensionless-step variant at width 16, trained from scratch without labels on batches of small 3-D
  frictional piles (random shapes, stiffness, friction), same recipe as addendum 5, at most 3 hours. If width 16 fails
  the same recipe is tried once at width 32.
- Incumbents: XPBD small steps with position-based friction, in Jacobi (parallel) and Gauss-Seidel (sequential) form.
- Cost accounting: one network update counts as 2 passes over the contacts (what an optimised kernel might reach) and,
  separately, as 4 (what I measured in PyTorch).

The gate:

| part | condition |
|---|---|
| A, the test is sound | The converged reference with friction 0.5 comes to rest (jitter below 1 cm/s) as a pile at least 3 sphere diameters high; without friction it ends lower than 2 diameters. |
| B, it works | The trained network with the non-overlap truncation, 20 gradient passes per frame (5 substeps x 4 updates): no blow-up, no hard-core overlap, final height and runout within 10% of the reference, jitter below 2 cm/s. |
| C, it pays | At equal cost (20 gradient passes + 20 updates = 60 or 100 pass-equivalents) it beats XPBD Jacobi small steps with 60 and with 100 passes on at least two of: shape error (height and runout against the reference), hard-core overlap, jitter. Because XPBD's friction model differs from the reference's, shape error is also measured against XPBD's own limit (Gauss-Seidel, 320 passes); the network must win under both readings. |

Gauss-Seidel is reported but is not part of the gate. Pass = A and B and C. Otherwise I stop this direction.

Predictions: A holds 0.85; B holds 0.5; C holds, given B, 0.5; the gate is passed 0.25.

## Addendum 6b, written 2026-12-11 after part A of the gate failed, before any result of the repaired test

**What happened.** Two changes to the test were made before any outcome existed: the spheres start as a loose falling
cloud instead of a tidy column (spheres that cannot rotate stand on each other like a pillar and never collapse), and
there are 300 of them instead of about 500 (a converged reference for 504 took 10.75 s per time step). With that test
the converged reference gave: friction 0.5: height 8.8 cm, runout 12.9 cm, jitter 2.18 cm/s; no friction: height
2.0 cm. Part A's two height clauses hold, its rest clause (jitter below 1 cm/s) does not. **The gate as registered
fails at part A: my test was not sound.**

**Why.** `results/g3d_rest_check.log` follows the heap's RMS speed for 5 s. With the registered friction (smoothed to
zero below 1 cm/s of sliding, as in the released NeDO cloth code) the heap still moves at about 1 cm/s after 5 s; with
the smoothing narrowed to 0.1 cm/s it is at rest within 1 s. A friction force that vanishes at zero sliding speed
cannot hold a slope, so the heap creeps at the smoothing speed. That is a defect of my model, not a property of heaps.
Second finding: single runs are too noisy for the shape criteria. XPBD Gauss-Seidel at five budgets gave heights
between 7.1 and 8.5 cm with no trend: run-to-run chaos of about 9%, the size of part B's 10% tolerance.

**One repair.** It is made before any network has been evaluated on this test (the only thing I have seen of a
network is the training-loss log of one trained on the old friction; that network is discarded).

1. Friction: every contact carries a tangential spring (stiffness 0.5 x the contact stiffness) whose force is capped
   at friction x normal force (normal force taken at the start of the step) and whose elongation is remembered from
   step to step. This is the standard model of granular simulation (Cundall and Strack). Each step is still one
   minimisation. Checked in `test_grains3d.py`: a sliding sphere stops after v^2 / (2 mu g); three spheres stacked as
   a pyramid stay at rest, collapse without friction, and creep when the memory is switched off; a heap of 54 spheres
   is at rest (below 0.01 cm/s) after 1.5 s.
2. The run lasts 3 s instead of 2 s. Jitter is the RMS speed over the last 0.5 s.
3. Five initial clouds (seeds 0-4) for every method. Height, runout and jitter are means over the five.
4. Reference solver: L-BFGS until the largest gradient component is below 1e-8 N (a sphere weighs 2e-2 N), at most
   400 evaluations per step; the largest residual left in each run is recorded.

Network: same recipe as registered (width 16, at most 3 hours, once more at width 32 if width 16 fails part B),
trained from scratch on the new friction. Incumbents and cost accounting: unchanged.

**The gate, same structure and thresholds:**

| part | condition |
|---|---|
| A, the test is sound | Reference with friction 0.5: mean jitter below 1 cm/s and mean height at least 6 cm (3 diameters). Without friction (seed 0): height below 4 cm. |
| B, it works | Trained network with the truncation, 5 substeps x 4 updates: no blow-up and no hard-core overlap in any seed; mean height and mean runout within 10% of the reference means; mean jitter below 2 cm/s. |
| C, it pays | Against XPBD Jacobi with 60 passes and with 100 passes, the network wins at least two of the three comparisons below, against each. A win has to show in the mean and in at least 4 of the 5 seeds. |

The three comparisons of part C:
- shape error of a run = |height - H| / H + |runout - R| / R, with H, R the reference means. Read twice: against the
  converged reference, and against XPBD's own limit (Gauss-Seidel, 320 passes). The network has to win under both.
- hard-core overlap: a win only if XPBD Jacobi overlaps in at least one seed and the network in none; otherwise a tie.
- jitter.

Pass = A and B and C. There is no second repair: if A fails again, the gate has failed and I stop this direction.

Predictions: A holds 0.9. B holds 0.4; if it fails, the likeliest way is a heap that is too flat (friction not
converged in 4 updates lets it creep). C holds, given B, 0.3: the network is trained on the reference's friction and
XPBD has its own, so the "against XPBD's own limit" reading favours XPBD unless the two limits agree; and XPBD Jacobi
had no core overlap on seed 0, so that comparison is probably a tie. The gate is passed: about 0.1.

Notes added on 2026-12-11 while the runs of 6b were under way (no criterion changed):
- First result of the repaired test, seed 0: the reference heap is at rest after 1.5 s (0.000 cm/s), 11.2 cm high.
- The implicit runs and the training now sum the energy over the pairs closer than 4 radii at the start of the step
  instead of over all pairs. It is the same energy as long as no other pair touches (`test_grains3d.py` checks the
  two agree to rounding; every run counts the substeps where the list missed a contact). Reason: the machine is
  shared and under heavy load; this made the same runs about 6 times cheaper.
- XPBD's candidate list is rebuilt every substep. Before, it was rebuilt 5 times a frame with a margin of 0.6 radii,
  which a fast first impact could outrun; a core overlap caused by that would have been my bug, not XPBD's, and
  overlap is one of part C's comparisons. One XPBD result had been seen before this change (Jacobi, 60 passes,
  seed 0: height 6.5 cm, runout 14.3 cm, jitter 0.47 cm/s, no overlap); it is recomputed.
- Training: 20,000 iterations as planned. The 3-hour limit was meant for an idle machine; under the load of other work on the machine the
  clock limit is raised to 8 hours and the CPU time is recorded.

Outcome of 6b (2026-12-11, all numbers in README.md, addendum 6): A holds. B fails at width 16 (heap 32% lower than
the reference) and at width 32 (19% lower, and jitter 2.55 cm/s). C fails at both. A control that retrains width 16
with a longer pair list (to rule out my cheaper energy as the cause) fails B as well (25% lower). **The gate is not
passed; the particle direction is stopped, as agreed.** One configuration found after the fact (the control network,
8 updates a substep, truncation once per substep) meets B's numbers at twice the registered cost; it is 1 of 18
configurations looked at and does not count.
