| problem | condition number | NeDO, 10 updates | Newton-PCG, 10 | L-BFGS, 10 | gradient descent, 10 | NeDO, 40 | closed loop, 10 updates per step |
|---|---|---|---|---|---|---|---|
| P0 cloth dt=1/300 | 69 | 1.5e-03 | 1.4e-02 | 1.8e-02 | 5.9e-01 | 8.6e-10 | 1.5e-03 |
| P2 cloth, 40% pinned | 19 | 1.4e-04 | 1.3e-04 | 3.2e-02 | 5.0e-01 | 3.4e-10 | 6.7e-04 |
| P3 rope | 17 | 9.7e-04 | 1.8e-05 | 3.1e-05 | 1.3e-01 | 1.8e-07 | 2.9e-03 |
| P4 balloon, constant pressure | 38 | 2.7e-03 | 2.9e-04 | 4.3e-03 | 5.3e-01 | 7.6e-11 | 6.0e-03 |
| P4 balloon, ideal gas | 38 | 4.0e-03 | 7.6e-04 | 8.4e-03 | 4.5e-01 | 8.6e-11 | 8.7e-03 |
| P6 particles, neighbour graph | 17 | 1.4e-04 | 9.6e-02 | 8.2e-04 | 2.0e-02 | 5.7e-10 | 1.7e-04 |
| P6 particles, no edges | 17 | 1.1e-03 | 9.6e-02 | 8.2e-04 | 2.0e-02 | 1.2e-06 | 1.8e-03 |
| P1 cloth dt=1/120 | 466 | 8.7e-02 | 1.5e-01 | 3.5e-01 | 6.2e-01 | 1.9e-04 | 1.3e-01 |
| P1 cloth dt=1/60 | 1652 | 2.7e-01 | 4.4e-01 | 6.6e-01 | 7.7e-01 | 4.0e-02 | 4.5e-01 |
| P1 cloth dt=1/30 | inf | 4.3e-01 | 5.5e-01 | 5.9e-01 | 6.6e-01 | 2.0e-01 | 7.2e-01 |
| P3 rope, 100x stiffer | 1840 | 1.4e-01 | 1.7e-01 | 4.9e-01 | 5.9e-01 | 6.6e-02 | 5.5e-01 |

| static problem | NeDO, 40 | NeDO, 300 | L-BFGS, 40 | L-BFGS, 300 | Newton-PCG, 300 |
|---|---|---|---|---|---|
| P7 cloth (static) | 7.2e-01 | 4.4e-01 | 7.8e-01 | 3.6e-02 | 5.3e-01 |
| P8 graph layout (static) | 2.7e+00 (worse than start) | 1.9e+09 (worse than start) | 3.3e-02 | 1.0e-12 | 1.0e+00 (worse than start) |
| P9 Poisson (static, three fields) | 1.3e-01 | 2.0e+01 (worse than start) | 4.9e-07 | 1.0e-12 | 1.0e-12 |
| P9 Poisson (static, scalar in x) | 1.6e+01 (worse than start) | 6.6e+23 (worse than start) | 6.1e-08 | 1.0e-12 | 1.0e-12 |

| pile | NeDO, 10 | L-BFGS, 10 | XPBD Gauss-Seidel, 10 | XPBD Jacobi, 10 | closed loop 10/step: left, smallest core gap | same with truncation |
|---|---|---|---|---|---|---|
| P10 pile, k dt^2/m = 2.5 | 2.9e-04 | 9.1e-04 | 1.4e-03 | 6.8e-02 | 2.3e-04, -2.27 mm | 1.1e-02, -0.00 mm |
| P10 pile, k dt^2/m = 25 | 7.0e-03 | 1.8e-02 | 2.9e-02 | 8.1e-02 | 4.3e-03, -36.70 mm | 1.2e-02, +0.20 mm |
| P10 pile, k dt^2/m = 250 | 6.2e+02 (worse than start) | 2.0e-02 | 1.7e-02 | 5.8e-02 | blew up at step 19 | 3.1e-02, +0.74 mm |
