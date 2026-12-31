# Can a neural network set up multigrid faster than a well-tuned standard method?

**Arshia Taghavinejad**, Amirkabir University of Technology, Tehran

[Full results](composite/THREE_D.md) · [Rules fixed before training](composite/PROTOCOL3.md) · [Method](docs/METHOD.md) · [How to reproduce](REPRODUCING.md) · [Raw records](records/)

A simulation of heat flow in a composite material solves one large sparse linear system per time step, and all steps share one matrix. A network that looks at the material once could choose better numbers for the multigrid preconditioner, and every later step would profit. This study tests whether that saves **total time**, with the network's own running time included, against a standard method that was tuned first.

**The answer is no, by a rule fixed before training.** "Yes" needed at least 10% fewer iterations and at least 10% less total time, both as changes of the median over 20 validation materials. Three network designs were trained. The last one reached 9.7% and 1.8%.

The networks do help on average. As a geometric mean, design 3 saves 15.6% of the iterations and 8.4% of the time.

![Left: change of iterations and total time for design 3 on each of 20 materials. Right: average savings of the three designs in iterations, solve time and total time.](analysis/figures/materials.png)

*Left: design 3 on each validation material. Right: geometric mean savings with 95% bootstrap intervals over materials. The dashed lines mark 10%. The rule applies to medians, not to these means.*

## Main result

20 validation materials, 64 × 64 × 64 cells, 100 time steps each, relative residual 10⁻⁸, one CPU thread. Every solve converged.

| Method | Median iterations | Fewer | Median time | Less | Iterations, ratio (95%) | Total time, ratio (95%) | Faster on |
|:--|--:|--:|--:|--:|:--|:--|--:|
| Standard method | 445.5 | | 4.05 s | | 1 | 1 | |
| Design 1 | 412.5 | 7.4% | 3.95 s | 4.0% | 0.904 (0.889 to 0.920) | 0.942 (0.918 to 0.965) | 17 of 20 |
| Design 2 | 404.5 | 9.2% | 3.95 s | 2.5% | 0.847 (0.822 to 0.874) | 0.921 (0.895 to 0.949) | 18 of 20 |
| Design 3 | 402.5 | 9.7% | 3.98 s | 1.8% | 0.844 (0.818 to 0.872) | 0.916 (0.888 to 0.948) | 16 of 20 |
| Constants, no network | 431.5 | 3.1% | 3.97 s | 1.0% | 0.974 (0.966 to 0.981) | 0.993 (0.972 to 1.015) | 12 of 20 |

Ratios are geometric means over materials, and below 1 is better than the standard method. "Constants" are the same numbers for every material, trained in the same way. Design 1 and the constants were timed in runs of their own, where the standard method took 4.11 s and 4.01 s, and are compared with those.

Three findings explain the result:

- **There is little to win.** Numbers fitted directly to one material at a time, without a network, save 17% of the iterations.
- **Part of the saving is lost on the way.** Design 3 saves 15.6% of the iterations, 12.3% of the solve time and 8.4% of the total time. Looking at a material takes the network about 150 ms, or 3.7% of a simulation.
- **Short measurements flatter the network.** The fitted numbers save 23% over the first 30 time steps, but 17% over all 100.

<img src="analysis/figures/horizon.png" width="560" alt="Iterations saved up to a given time step for the three designs. The saving falls as more steps are counted.">

## The method to beat

Conjugate gradient (CG) with a box multigrid preconditioner, tuned in six rounds on training materials ([all rounds](composite/results/three/tuning.md)). On ten validation materials it is 1.9 times as fast as PFMG and 2.8 to 3.2 times as fast as BoomerAMG, both from hypre, as geometric means and with the settings tried here.

## Limits

- **One training run per design.** How much the result varies between random starts is unknown. This is the most serious gap.
- **Validation materials only.** No design passed, so the test materials for this problem were never opened. The same 20 validation materials judged all three designs.
- **A 10% average time saving is not excluded.** It lies inside the 95% interval of design 3 (5.2% to 11.2%).
- **One problem family.** Synthetic materials on regular grids, with one size, one tolerance and one length of simulation.
- **One processor, one thread.** The network's speed relies on the processor's matrix units (AMX). Without them its set-up takes about 690 ms instead of 210 ms, and by calculation the time saving is gone.
- **The method is not new.** Learned interpolation, learned relaxation and learned multigrid preconditioners were published before, see the [related work](docs/METHOD.md#related-work). What this study adds is the measurement of total time against a tuned standard method.

## How the study got here

| Stage | Question | Answer | Where |
|:--|:--|:--|:--|
| 1 | Could even a nearly perfect starting guess for CG save time? | Not under the rule fixed in advance | [`win_test/`](win_test/) |
| 2 | Does a learned starting guess speed up heat equations? | Fewer iterations, but more total time | [`heat/`](heat/) |
| 3 | Can a network set up multigrid for 2D composites? | No. **The savings measured there are withdrawn**, because the standard method lacked known tricks | [`composite/RESULTS.md`](composite/RESULTS.md) |
| 4 | The same in 3D, with a moving heat source and a stronger standard method? | No, as reported above | [`composite/THREE_D.md`](composite/THREE_D.md) |

## Files in this directory

| Folder | Content |
|:--|:--|
| [`composite/`](composite/) | Solvers, networks, training, comparison, tests, rules and results in 2D and 3D. Files for the 3D study end in `3` |
| [`heat/`](heat/), [`win_test/`](win_test/) | The two earlier stages |
| [`weights/`](weights/) | Trained networks: the three designs, the constants, and the trials |
| [`records/`](records/) | Raw timings, training logs, tuning runs and the scripts that made them |
| [`analysis/`](analysis/) | Recomputes the table above and both figures from the raw records |
| [`docs/`](docs/) | The method with its equations, and related work |
| [`notebooks/`](notebooks/) | Google Colab notebooks |

## Quick start

Start at the root of the combined repository. The analysis regenerates the two figures in `analysis/figures/`.

```bash
cd multigrid
python -m pip install -r requirements.txt
python analysis/tables_and_figures.py    # the numbers above, from the raw records, in seconds
python -m pytest composite heat          # 155 tests, a few minutes
```

The [reproduction guide](REPRODUCING.md) also covers new timings and training. To run it in a browser, use the [Colab notebook](https://colab.research.google.com/github/123456Arshia/neural-linear-solvers/blob/main/multigrid/notebooks/Reproduce_Colab.ipynb).

The [3D protocol](composite/PROTOCOL3.md) records when each rule was written. The original multigrid repository was assembled after the study ended.

This work has not been peer reviewed. To cite it, see [CITATION.cff](CITATION.cff).
