# Protocol for the 3D network

**Version 2, 2026-12-29, replaces version 1 below.** Checks without training (`results/three/plan-checks.md`) showed that the baseline of version 1, and the one of the 2D study, lacked standard tricks. Reusing earlier solutions alone removes about two thirds of the CG iterations on the old test, because its sources swing smoothly and the last solutions predict the next one. No network trained under version 1 is judged.

## Version 2

Written before any result on the new problems. The label *Arshia* identifies settings specified in the brief. All other settings are experimental defaults.

**Question.** Is there a heat flow problem in 3D composites where a network that sets up the multigrid conditioner saves total time over CG with the strongest standard methods?

**Problems.** 64 × 64 × 64 cells, jumps of 10² to 10⁶, fixed matrix per simulation, held side temperatures, and a hot spot that moves through the material at constant speed (0.01 to 0.1 of the side per step, width 0.04 to 0.08) and turns back at the sides. True relative residual 10⁻⁸, one CPU thread, float64 solution.

| Problem | Materials | Steps per material |
|:--|:--|--:|
| A | the five patterns of `problems3.py` | 100 |
| B | conducting fibres only, jumps of 10⁴ to 10⁶, large time steps | 100 |
| C | the materials of A and of B | 3 and 10 |

**Baseline.** Box multigrid CG, tuned on training layouts for each problem over: smoothing passes on the finest grid, relaxation, cycle, float32 or float64 conditioner, projection on earlier corrections, slow patterns of the second grid found during set-up, and slow patterns learned from the first solves. The lowest geometric mean of the total time wins. hypre PFMG and BoomerAMG are timed as outside references. If one of them is faster, it becomes the baseline.

**Room for a network.** A perfect network is imitated without training: its outputs are tuned for each material separately, or computed exactly. Only the running time of a small network is charged. Room is the total time that this saves over the baseline, as a geometric mean over at least 10 layouts.

**What counts as enough.** *(approved by Arshia on 2026-12-29)*

- **Yes:** on new test layouts, median iterations and median total time are both at least 10% below the baseline, every solve converges, and at least three networks with different random starts agree.
- **No:** the room is below 15% of total time on every problem, or three designs were trained on the problem with the most room and none reached 10% on validation layouts.

At most three designs are trained. The test layouts are opened once. Every trained network is reported.

---

# Version 1

Written before the long training, so before any 3D result exists that could shape the rules. Settings marked *chosen* were left open in the brief and fixed before the run.

**Question.** On 100-step simulations of 64 × 64 × 64 composites, does CG with a learned box multigrid need less total time than CG with the best standard conditioner?

**Yes** means the same as in 2D: median iterations and median total time are both at least 10% below the baseline, and every solve converged. The first 2D test ended in a narrow no, and that stays on record.

| Setting | Value |
|:--|:--|
| Problems | `problems3.py`: jumps of 10² to 10⁶, five patterns, held-out pattern "mesh". Backward Euler with a fixed matrix |
| Solves | *chosen:* true relative residual 10⁻⁸, float64, guess extrapolated from the last three solutions |
| Hardware | One CPU thread for every method, network included. The GPU is for training only. Timings are repeated on a second machine |
| Baseline | The fastest on validation layouts among our box multigrid (cycles, sweeps, relaxation) and hypre (PFMG, BoomerAMG). Iterations are compared with the same method |
| Also reported | Sparse Cholesky, reused for all steps. A standard conditioner chosen by trial on early steps. Constants tuned without a network. Training time |

**Order of work**

1. Train a medium and a large network on small blocks, as in the Colab notebook. The large one learns more but costs more to run: about 440 ms per matrix against 170 to 190 ms, which is 5% and 2% of a 9.1 s simulation. The one with the lower total time on validation layouts 100 to 114 continues on whole layouts. Both are charged the same time per iteration, because they run the same cycle. Judge the result on validation layouts 0 to 29.
2. **Stop rule.** If that network saves less than 5% of total time on 30 validation layouts, against the baseline, no more networks of this design are trained and the answer is reported as no. No test layout is opened for it. *(chosen)*
3. Otherwise train at least three networks, better five, that differ only in their random start.
4. Fix the number of test layouts from the spread on validation layouts, so that the 95% interval of the time saving is about ±2.5 points. Write it here before the test.
5. Open the test layouts, the mesh layouts and one larger grid once. Report every network, not the best one. Intervals resample layouts and random starts together.

Main numbers are medians, as in the first brief. The geometric mean of the ratio per layout is reported next to them, because it is far less noisy.
