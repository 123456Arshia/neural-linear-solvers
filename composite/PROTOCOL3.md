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

### Choice of the problem

*Written on 2026-12-29 after the checks without training and before the first network was trained.*

**Baselines after six rounds of tuning** on training layouts 6000 to 6009 of each family (`results/three/tuning.md`):

- A: two smoothing passes with their own relaxation for each pass and colour (0.8, 1.15, 1.3, 0.9), a V-cycle that turns into a W-cycle from grid 3, a float32 conditioner.
- B, and C on fibres: the same plus coarse grids that follow the material (smoothed aggregation on the second grid, `follow3.py`), used before and after the regular ones. This takes 32 to 39% off the total time of the regular grids alone. It is a standard method and needs no network.

**Room.** All relaxations and interpolation weights of all grids were fitted to one material at a time, by gradient descent through real CG runs, and then used in the real solver on 30 time steps. The fitted solver costs the same per iteration as the baseline, so the saving in iterations carries over to the time, minus the network's running time (roughly 150 ms per material).

| Problem | Iterations saved by the fit | Room in total time |
|:--|--:|:--|
| A, 100 steps | 17 to 36%, on average 26% (10 layouts) | about 22%, a simulation takes about 4 s |
| B, 100 steps | 19 to 22% (4 layouts) | about 17% |
| C, 3 and 10 steps | the same, or less | none to 5%: the network's running time eats the saving |

**Problem A is chosen.** It has the most room, and it is also the most general set of materials.

**Design 1** (`designer3.py`): one look at each material. A small convolutional network over blocks of 2 × 2 × 2 cells gives every cell of the finest grid two relaxations and factors on its interpolation weights. A second one does the same for all coarser grids. It is trained on what counts, the fall of the residual in real CG runs, with exact gradients (`gradient3.py`, `teach3.py`).

**Layouts.** Training: `train` from 20000 on. Watching the training: `val` 100 to 111. Deciding whether a design reached 10%: `val` 140 to 159, whole simulations of 100 steps, timed alone. Test: `test` layouts, never used so far with this problem, opened once for at least three networks that differ only in their random start.

### Design 1 missed, and how design 2 is chosen

*Written on 2026-12-29, before design 2 was trained.*

**Design 1, one network, on `val` 140 to 159** (20 layouts, 100 steps, timed alone, fastest of 3): median iterations 446 → 412 (7.4% fewer), median time 4.11 → 3.95 s (4.0% less). The geometric mean of the ratio per layout is 0.904 for iterations (95% interval 0.889 to 0.920) and 0.942 for time (0.918 to 0.965). Faster on 17 of 20, and every solve converged. This misses the 10% mark, so design 1 counts as failed.

**Why.** The network does as badly on its training layouts as on new ones (0.866 and 0.867 on 40 each), so it does not overfit, it underfits. On materials where heat spreads far in one time step it makes things worse, although fitted numbers save about a third there. Switching its parts on one at a time shows that its factors on the interpolation weights of the finest grid do the harm. The same network trained on one such material alone saves 23%. So it can express good answers, but one shared network does not tell the materials apart. Its inputs are fourth roots, which hardly differ between small and very small couplings.

**Design 2** keeps the form of the answers and changes how the network sees and learns. Its exact form is picked in short trial trainings (at most 400 updates each) that all see the same materials in the same order. They are compared on the watching layouts `val` 100 to 111 only. The deciding layouts are not used for this. The trials vary: inputs on a log scale, a wider network of the same cost, and the optimiser. Every trial is listed in `results/three/tuning.md`, whether it helped or not. One full training of the picked form then counts as design 2.

**Picked after eight trials:** width 64 in 4 groups, 3 layers for the finest grid and 2 for the coarser ones, inputs on a log scale, Muon with step 0.02 for the middle layers and Adam with 2e-3 for the rest. Full training: 5000 updates of 4 layouts each, random start 0. It is judged on `val` 140 to 159 exactly like design 1. If it reaches 10% there on both median iterations and median total time, two more networks with random starts 1 and 2 are trained the same way before the test.

**Correction, still before any network of design 2 was judged.** The full training was stopped at update 750. The watching ratio was 0.945, 0.935 and 0.948 after 250, 500 and 750 updates, and the largest singular values of the middle layers had grown to about five. That fits a random walk driven by the noise of small batches, which trials of 300 updates are too short to show. So there is a third round of trials with 1000 updates each: Muon with step 0.02 as before, the same with layers that keep their size, the same with step 0.01, and Adam for all layers. A running average of the network is measured next to the network itself. The best form is then trained in full as design 2.

**Second change, also before any network of design 2 was judged.** Switching parts of the fitted numbers on and off showed that the finest grid alone brings 12%, the coarser grids alone 7%, and both together 28%. One shared network for all coarser grids that sees nothing of the finest grid is a poor match for that. The third round was therefore stopped after 400 updates. The fourth round tries networks where every coarser grid has its own part, which also receives what was learned about the grid above. The layers now run in bfloat16, which makes a network of width 96 as fast as the old one of width 32 on this processor. The report will also give the running time without this hardware feature. The best form is trained in full as design 2.

**Third change, also before any network of design 2 was judged.** No form of the fourth round learned faster than the others, so it was stopped after 250 updates. All trials show the same slow learning, while one material alone is learned within a few hundred updates. The network needs many more different materials per hour. The fifth round therefore trains on cubes of 32 cells per side, which take an eighth of the time: whole layouts made at that size, or windows cut out of layouts of 64 cells. Their numbers start at `train` 30000 and 40000. The watching ratio is still measured on the full-size layouts `val` 100 to 111. A last part of the full training uses full-size layouts.

**Sixth round of trials.** It compares layers that keep their size with layers that may grow, and networks that treat the three axes of space alike with networks that do not. If a material is turned so that its axes trade places, the best numbers of the finest grid turn with it. A network with this property built in learns from every material as if it had seen all six turned versions.

**Design 2 in full, written before its training.** Width 96 with 4 layers for the finest grid, which treats the three axes alike. Own networks of width 96 with 3 layers for the second and the third grid, the third one also for the fourth grid. A summary of the grid guides every block. Inputs on a log scale, bfloat16. Muon with step 0.02 and layers that keep their size, Adam with 2e-3 for the rest. First 8000 updates of 16 cubes with 32 cells per side, then 600 updates of 4 full-size layouts with a tenth of the steps, starting from the best network of the first part. "Best" is always the lowest watching ratio on `val` 100 to 111. Random start 0 is judged on `val` 140 to 159 like design 1.

### Design 2 missed

*Written on 2026-12-29, before design 3 was chosen or trained.*

**Design 2, one network, on `val` 140 to 159** (20 layouts, 100 steps, fastest of 3): median iterations 446 → 404 (9.2% fewer), median time 4.66 → 4.54 s (2.5% less). Every solve converged. Both numbers are below 10%, so design 2 counts as failed, and the test stays closed.

Other ways to sum up the same runs look better. The geometric mean of the ratio per layout is 0.847 for iterations (95% interval 0.822 to 0.874) and 0.896 for time (0.827 to 0.958), and the median of the ratios per layout is 0.837 and 0.927. The rule was fixed as the change of the medians, so these numbers do not decide. They were looked at only after the result was known.

The times of this run are unreliable. The same simulation took up to 1.6 times as long in another repeat, and the baseline's median was 4.66 s against 4.11 s in the run of design 1. On layout 141 the baseline was slowed down in all three repeats, which flatters the network. The iterations do not depend on the clock, and they alone already miss the mark.

**Why.** Design 2 does as well on new layouts (0.782 on 40) as on its training layouts (0.798 on 40), and about equally well on all five patterns. So it does not overfit, and more materials alone will not help. *A suspected cause, not confirmed by the trial below,* is the training set-up: the training solves, and the watching ratio, came only from the first 25 of the 100 time steps. On 24 training layouts the ratio is 0.78 to 0.80 up to step 10, and 0.82 to 0.85 from step 20 on, where most of the CG steps are spent. Presumably the late solves start from residuals of another shape, which the network never saw. Whole CG steps cost some more: many late solves need only three or four, and a saving below one step is lost.

**First change for design 3.** The training solves and the watching solves come from the whole simulation, one from each of the steps 0 to 9, 10 to 29, 30 to 64 and 65 to 99, which hold similar shares of the CG steps. A short trial checks the effect: design 2 trained on for 400 updates with solves from the first 25 steps, and the same with solves from all 100, both watched on `val` 100 to 111 with solves from all 100.

**The trial did not confirm it.** Before: 0.807. After 400 updates: 0.810 with solves from the first 25 steps, 0.818 with solves from all 100. So the choice of training solves is not what holds design 2 back.

**The room was overestimated.** The 26% on problem A came from 30 time steps, and the table above carried it over to 100 steps without checking. Over all 100 steps the same fitted numbers save 17.3% of the iterations (geometric mean of 10 layouts): 26.5% in the first 30 steps and 12.3% in the last 70. Design 2 saves 14.2% on the same ten layouts, and 13.3% in the last 70 steps, more than the fits do there. The fits had only seen the first 25 steps, so they are repeated with solves from the whole simulation. Design 3 waited for that result, because the rule for "no" depends on the room: below 15% of total time on every problem.

**The new fits** save 17.1% over all 100 steps, 22.8% in the first 30 and 14.0% in the last 70. Taking for every layout the best of the two fits and the three networks tried so far saves 19.4%. The network's running time then takes about 3.5 points, so the room in total time on problem A is about 15%, not 22%. A fit is only the best that was found, not a proven limit, so this cannot settle the question. The room on problem B rests on the same 30-step estimate, so it is measured again over 100 steps before the report. Problem C has only 3 or 10 steps and is not affected.

### Design 3, the last one, in full

*Written before its training.* It is judged by the same rule on the same 20 layouts. Differences from design 2:

- The networks of all grids treat the three axes alike, not only that of the finest grid.
- The training solves and the watching solves come from the whole simulation. The trial showed no gain from this, but it is the distribution that counts.
- 12000 updates of 16 cubes instead of 8000, then 600 updates of 4 full-size layouts as before.

Everything else is as in design 2: widths, layers, optimiser, steps, choice of the best network on `val` 100 to 111. Random start 0 first.

**Judging:** `val` 140 to 159, 100 steps, medians of iterations and of total time. The machine is shared and was noisy in the last run, so every method gets 5 repeats instead of 3 and the fastest counts, for the baseline and the network alike. Work outside the conditioner that both methods share has been made leaner, also for both. If design 3 reaches 10% on both medians, random starts 1 and 2 are trained and the test is opened. If it misses either, the answer is no, by the rule approved at the start.

### Design 3 missed. The answer is no

*Written on 2026-12-30.*

**Design 3, one network, on `val` 140 to 159** (20 layouts, 100 steps, fastest of 5): median iterations 446 → 402 (9.7% fewer), median time 4.05 → 3.98 s (1.8% less). Every solve converged. Design 2 in the same run: 9.2% and 2.5%. Both numbers miss the mark, so by the rule approved at the start the answer is no, and the test layouts stay unopened.

As a geometric mean of the ratio per layout, design 3 saves 15.6% of the iterations (95% interval 12.7 to 18.2) and 8.4% of the time (5.2 to 11.2). So the networks do help on average, and a time saving of 10% on average is not excluded by this sample. The rule asks for more than that.

**Problem B measured again over 100 steps:** fitted numbers save 8.9% of the iterations (10 layouts), 13.7% in the first 30 steps and 6.0% in the last 70. The earlier 19 to 22% came from 30 steps. So the choice of problem A was right, and problem B alone would already count as "room below 15%".

**Control without a network:** the same numbers for every material, trained on the same cubes. After 1000 updates the watching ratio is 0.967, flat since update 100, against 0.809 for design 3.

### The test

*Written on 2026-12-29, while the first network of design 2 was in training and before it was judged.*

The test runs once, only for a design that reaches 10% on the deciding layouts, and with three networks that differ only in their random start. All three are reported.

- **Main test:** `test` layouts 0 to 59, 64 cells per side, 100 steps. On `val` 140 to 159 the logarithm of the time ratio of design 1 had a standard deviation of about 0.06 between layouts, so 60 layouts give a 95% interval of about ±1.5 points for the geometric mean.
- **Other materials:** 30 layouts of the pattern "mesh" (split `pattern`, 0 to 29), which no network has seen.
- **Larger size:** 10 layouts with 128 cells per side (split `size`, 0 to 9), 100 steps.
- **Timing:** alone on the machine, one CPU thread, methods take turns, fastest of 3 repeats (1 repeat at 128). The network's running time is part of its set-up. The main test is also timed with the matrix units of the processor switched off for the network.
- **Standard methods in the same run:** the baseline, the W-cycle, and the grids that follow the material. For the last two the oracle is reported as well: the fastest standard method for every layout, chosen with hindsight.
- **Yes** means that for each of the three networks the median number of iterations and the median total time are at least 10% below the baseline in the main test, and every solve converged. The other two sets do not decide. They show how far the result carries.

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
