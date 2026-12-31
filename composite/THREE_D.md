# A network that sets up multigrid for heat flow in 3D composites

**The answer is no.** Three network designs were trained to set the numbers of a multigrid conditioner for CG. Each had to need at least 10% fewer iterations and at least 10% less total time than the best standard method, as medians over 20 validation materials. None did. The best one needs 9.7% fewer iterations and 1.8% less total time. The test materials were never opened.

The networks do help on average: about 16% fewer iterations and 8% less time as geometric means. That gain is real but small. There is little more to win: numbers fitted to one material at a time save only 17% of the iterations over a whole simulation.

The rules, with every change and its date, are in `PROTOCOL3.md`. All tuning and trials are in `results/three/tuning.md`.

## Main result

20 validation layouts (`val` 140 to 159), 100 time steps each, residual 10⁻⁸, one CPU thread, timed alone. The network's running time is included. Every solve converged. The rule looks at the two columns of medians.

| Method | Median iterations | Fewer | Median time | Less | Iterations, geometric mean (95%) | Time, geometric mean (95%) | Faster on |
|:--|--:|--:|--:|--:|:--|:--|--:|
| Standard method | 446 | | 4.05 s | | 1 | 1 | |
| Design 1* | 412 | 7.4% | 3.95 s | 4.0% | 0.904 (0.889 to 0.920) | 0.942 (0.918 to 0.965) | 17 of 20 |
| Design 2 | 404 | 9.2% | 3.95 s | 2.5% | 0.847 (0.822 to 0.872) | 0.921 (0.895 to 0.948) | 18 of 20 |
| Design 3 | 402 | 9.7% | 3.98 s | 1.8% | 0.844 (0.818 to 0.873) | 0.916 (0.888 to 0.948) | 16 of 20 |
| Control: the same numbers for every material* | 432 | 3.1% | 3.97 s | 1.0% | 0.974 (0.966 to 0.981) | 0.993 (0.972 to 1.016) | 12 of 20 |

\* Design 1 and the control were timed in runs of their own and are compared with the standard method of the same run. They gave the standard method 4.11 s and 4.01 s. An earlier, noisier run of design 2 gave the same medians, 9.2% and 2.5% (`results/three/tuning.md`).

The control has no network. Its small gain shows that the networks do learn something about each material.

Why the time saving is about half of the iteration saving: looking at a material costs the network about 150 ms, or 3.7% of a simulation, and a part of each time step does not depend on the number of iterations.

## The problem

Backward Euler for heat flow in a cube of 64 × 64 × 64 cells. The conductivity jumps by a factor of 10² to 10⁶ between materials. There are five patterns: spheres, fibres, laminates, grains and blobs. A hot spot moves through the cube. The matrix stays the same for all 100 steps.

The moving source matters. If the source stays in place and swings smoothly, the last solutions predict the next one, and a standard projection removes about two thirds of the iterations. The earlier studies in this folder missed that.

## The method to beat

CG with our own box multigrid as the conditioner: two smoothing passes on the finest grid with relaxations 0.8, 1.15, 1.3 and 0.9, a V-cycle that becomes a W-cycle from the third grid, float32 inside the conditioner, and a first guess extrapolated from the last three solutions. It was tuned on training layouts in six rounds.

It is faster than hypre on the same time steps (`val` 140 to 149, first 20 steps, scaled to 100):

| Conditioner for CG | Iterations per step | Seconds for 100 steps |
|:--|--:|--:|
| Ours | 6.3 | 6.1 |
| hypre PFMG | 16.4 | 10.6 |
| hypre BoomerAMG, threshold 0.25 | 6.5 | 17.8 |
| hypre BoomerAMG, threshold 0.5 | 6.4 | 18.9 |

The first steps need more iterations than later ones, so these seconds are higher than in the main table.

## The networks

A network looks at a material once. It sets a relaxation for every cell and a factor for every interpolation weight, on all grids. CG converges for any answer, because the conditioner stays symmetric and positive definite. An iteration costs the same as with the standard method. Training goes backwards through real CG runs with exact, hand-written gradients.

| Design | What changed |
|:--|:--|
| 1 | Small convolutional network, trained on full-size layouts |
| 2 | Wider, inputs on a log scale, own networks per grid, the finest one treats the three axes alike, trained on 12,000 small cubes |
| 3 | All grids treat the axes alike, training solves from all 100 steps instead of the first 25, 1.5 times as many updates |

Design 3 is about level with design 2, although it had more training and better matched data. On 40 new layouts design 2 did as well as on its training layouts, so it does not overfit.

## How much is possible

All numbers of the conditioner were fitted to one material at a time, with solves from the whole simulation, on 10 training layouts each.

| | Iterations saved over 100 steps | First 30 steps | Last 70 steps |
|:--|--:|--:|--:|
| Mixed materials | 17% | 23% | 14% |
| Fibres, with coarse grids that follow the material | 9% | 14% | 6% |

For every mixed layout, the best of two fits and three networks saves 19%. After the network's running time that leaves about 15% of total time. A fit is the best that was found, not a proven limit.

**A mistake that was corrected:** the room was first given as 26% for the mixed materials. That was measured on 30 time steps only and then used for 100. Fibres looked like 19 to 22% for the same reason.

## Limits

- One random start per design. Three were planned only for a design that passed.
- 20 validation layouts, seen three times. The median of 20 very different materials is a coarse measure. An average time saving of 10% is not excluded by the interval of design 3, but its best estimate is 8%.
- Made-up materials on regular grids, one processor, one thread. The network's running time relies on the matrix units (AMX) of this processor. Without them the set-up of design 3 takes about 690 ms instead of 210 ms, and by our estimate the network is then no faster than the standard method.
- The solves stop after whole iterations. Many late steps need only three or four, so savings below one iteration are lost.
- The idea of learning the parts of multigrid is not new.

## What a paper can say

A careful negative result: against a well-tuned multigrid CG, with total time as the measure, learned multigrid numbers bring about 8% on these problems, and even numbers fitted to each material bring little more. Earlier savings in this project (18.5% of the iterations and 9.3% of the time in 2D) came from a baseline that lacked standard tricks, and must not be quoted.
