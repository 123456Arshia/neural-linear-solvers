# Tuning the standard method

Training layouts 6000 to 6009 of each family with a moving hot spot, 64 × 64 × 64 cells, residual 1e-8, one CPU thread. Iterations are counted on the first steps of real simulations. Times are set-up plus iterations times the fastest measured time per iteration, so they carry a noise of about 4%. All numbers are ratios to "2 passes" of the same round, as geometric means over the layouts. Lower is better. Later steps than were run count as the average of the last half.

## First round

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 1 pass, float64 | 56 | 7.9 | 1.07 | 1.11 | 1.00 | 1.01 | 1.08 |
| 1 pass | 60 | 6.3 | 1.07 | 1.11 | 0.83 | 0.82 | 0.87 |
| 2 passes | 58 | 8.3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 passes | 58 | 11.3 | 0.97 | 0.96 | 1.28 | 1.30 | 1.29 |
| 2 passes, relax 0.9 | 58 | 8.5 | 1.03 | 1.02 | 1.04 | 1.04 | 1.05 |
| 2 passes, relax 1.1 | 57 | 8.5 | 0.97 | 0.97 | 0.99 | 0.99 | 0.99 |
| 2 passes, relax 1.2 | 57 | 8.6 | 0.97 | 0.97 | 1.00 | 1.00 | 1.01 |
| 2 passes, V-cycle | 57 | 8.0 | 1.26 | 1.25 | 1.19 | 1.21 | 1.22 |
| 2 passes, W from grid 2 | 59 | 10.3 | 0.73 | 0.74 | 0.93 | 0.93 | 0.98 |
| 2 passes, project on 2 | 60 | 8.9 | 0.95 | 1.16 | 0.96 | 1.01 | 1.39 |
| 2 passes, project on 4 | 57 | 8.9 | 0.94 | 1.13 | 0.96 | 1.00 | 1.37 |
| 2 passes, project on 8 | 57 | 9.2 | 0.88 | 1.09 | 0.98 | 0.97 | 1.41 |
| 2 passes, 8 coarse patterns | 93 | 8.5 | 0.89 | 0.90 | 0.98 | 0.94 | 0.97 |
| 2 passes, 16 coarse patterns | 135 | 9.2 | 0.75 | 0.77 | 1.00 | 0.90 | 0.92 |
| 2 passes, 32 coarse patterns | 216 | 9.4 | 0.61 | 0.63 | 1.02 | 0.83 | 0.81 |
| 2 passes, 8 learned patterns, 1 step | 57 | 10.5 | 0.78 | 0.80 | 1.13 | 1.06 | 1.18 |
| 2 passes, 8 learned patterns, 3 steps | 60 | 11.0 | 0.71 | 0.71 | 1.64 | 1.20 | 1.05 |
| 2 passes, 16 learned patterns, 2 steps | 57 | 12.0 | 0.67 | 0.68 | 1.77 | 1.35 | 1.37 |
| 2 passes, 16 learned patterns, 4 steps | 57 | 12.3 | 0.62 | 0.60 | 2.57 | 1.61 | 1.26 |

Mixed, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 1 pass, float64 | 56 | 7.9 | 1.39 | 1.40 | 1.26 | 1.28 | 1.36 |
| 1 pass | 60 | 6.3 | 1.39 | 1.40 | 1.06 | 1.04 | 1.09 |
| 2 passes | 58 | 8.3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 passes | 58 | 11.3 | 0.92 | 0.93 | 1.19 | 1.23 | 1.26 |
| 2 passes, relax 0.9 | 58 | 8.5 | 1.05 | 1.05 | 1.06 | 1.06 | 1.07 |
| 2 passes, relax 1.1 | 57 | 8.5 | 0.96 | 0.97 | 0.97 | 0.98 | 0.99 |
| 2 passes, relax 1.2 | 57 | 8.6 | 0.96 | 0.97 | 0.99 | 1.00 | 1.01 |
| 2 passes, V-cycle | 57 | 8.0 | 1.05 | 1.06 | 1.03 | 1.04 | 1.06 |
| 2 passes, W from grid 2 | 59 | 10.3 | 0.89 | 0.90 | 1.11 | 1.14 | 1.21 |
| 2 passes, project on 2 | 60 | 8.9 | 0.93 | 1.01 | 0.96 | 0.99 | 1.09 |
| 2 passes, project on 4 | 57 | 8.9 | 0.90 | 0.98 | 0.95 | 0.96 | 1.06 |
| 2 passes, project on 8 | 57 | 9.2 | 0.86 | 0.96 | 0.98 | 0.95 | 1.11 |
| 2 passes, 8 coarse patterns | 93 | 8.5 | 0.96 | 0.96 | 1.12 | 1.04 | 1.00 |
| 2 passes, 16 coarse patterns | 135 | 9.2 | 0.95 | 0.95 | 1.32 | 1.17 | 1.08 |
| 2 passes, 32 coarse patterns | 216 | 9.4 | 0.94 | 0.95 | 1.62 | 1.31 | 1.13 |
| 2 passes, 8 learned patterns, 1 step | 57 | 10.5 | 0.91 | 0.93 | 1.30 | 1.28 | 1.38 |
| 2 passes, 8 learned patterns, 3 steps | 60 | 11.0 | 0.88 | 0.91 | 2.27 | 1.64 | 1.33 |
| 2 passes, 16 learned patterns, 2 steps | 57 | 12.0 | 0.85 | 0.90 | 2.51 | 1.99 | 1.90 |
| 2 passes, 16 learned patterns, 4 steps | 57 | 12.3 | 0.83 | 0.88 | 4.04 | 2.60 | 1.90 |

## Second round

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 58 | 8.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 pass | 59 | 5.8 | 1.07 | 1.11 | 0.75 | 0.74 | 0.78 |
| relax 1.1 | 58 | 8.2 | 0.97 | 0.97 | 0.94 | 0.93 | 0.92 |
| W2 | 58 | 9.5 | 0.73 | 0.74 | 0.88 | 0.89 | 0.95 |
| 2 inner | 59 | 11.3 | 0.56 | 0.56 | 0.80 | 0.75 | 0.76 |
| 3 inner | 59 | 13.6 | 0.44 | 0.46 | 0.76 | 0.72 | 0.77 |
| V, 2 inner | 59 | 11.1 | 0.67 | 0.67 | 0.92 | 0.88 | 0.88 |
| V, 3 inner | 59 | 13.7 | 0.51 | 0.51 | 0.87 | 0.82 | 0.84 |
| 2 inner, relax 1.1 | 58 | 12.3 | 0.54 | 0.55 | 0.84 | 0.79 | 0.80 |
| 1 pass, 2 inner | 58 | 9.5 | 0.73 | 0.75 | 0.86 | 0.82 | 0.86 |
| 1 pass, 3 inner | 58 | 10.4 | 0.64 | 0.67 | 0.85 | 0.80 | 0.89 |
| 16 patterns | 136 | 9.1 | 0.75 | 0.77 | 0.97 | 0.88 | 0.87 |
| 16 patterns, 2 inner | 135 | 12.7 | 0.50 | 0.52 | 0.93 | 0.82 | 0.83 |
| 32 patterns | 224 | 9.7 | 0.61 | 0.63 | 1.03 | 0.84 | 0.78 |
| 32 patterns, 2 inner | 224 | 14.0 | 0.46 | 0.48 | 1.10 | 0.89 | 0.84 |
| 32 patterns, W2 | 301 | 10.6 | 0.44 | 0.47 | 1.03 | 0.75 | 0.65 |
| 64 patterns | 405 | 10.4 | 0.47 | 0.50 | 1.28 | 0.89 | 0.78 |

Mixed, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 58 | 8.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 pass | 59 | 5.8 | 1.39 | 1.40 | 0.97 | 0.94 | 0.95 |
| relax 1.1 | 58 | 8.2 | 0.96 | 0.97 | 0.92 | 0.93 | 0.92 |
| W2 | 58 | 9.5 | 0.89 | 0.90 | 1.07 | 1.11 | 1.20 |
| 2 inner | 59 | 11.3 | 0.89 | 0.89 | 1.16 | 1.16 | 1.18 |
| 3 inner | 59 | 13.6 | 0.87 | 0.88 | 1.33 | 1.36 | 1.41 |
| V, 2 inner | 59 | 11.1 | 0.90 | 0.90 | 1.15 | 1.16 | 1.17 |
| V, 3 inner | 59 | 13.7 | 0.88 | 0.89 | 1.34 | 1.36 | 1.41 |
| 2 inner, relax 1.1 | 58 | 12.3 | 0.87 | 0.88 | 1.22 | 1.23 | 1.26 |
| 1 pass, 2 inner | 58 | 9.5 | 1.36 | 1.36 | 1.46 | 1.46 | 1.51 |
| 1 pass, 3 inner | 58 | 10.4 | 1.34 | 1.35 | 1.59 | 1.60 | 1.68 |
| 16 patterns | 136 | 9.1 | 0.95 | 0.95 | 1.29 | 1.14 | 1.04 |
| 16 patterns, 2 inner | 135 | 12.7 | 0.89 | 0.89 | 1.55 | 1.43 | 1.37 |
| 32 patterns | 224 | 9.7 | 0.94 | 0.95 | 1.65 | 1.33 | 1.12 |
| 32 patterns, 2 inner | 224 | 14.0 | 0.88 | 0.89 | 1.96 | 1.67 | 1.49 |
| 32 patterns, W2 | 301 | 10.6 | 0.88 | 0.89 | 1.93 | 1.46 | 1.17 |
| 64 patterns | 405 | 10.4 | 0.94 | 0.94 | 2.39 | 1.75 | 1.36 |

## Third round

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 10 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 59 | 8.4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 pass | 58 | 5.9 | 1.07 | 1.07 | 0.78 | 0.76 | 0.76 |
| 1 pass, W2 | 58 | 7.4 | 0.82 | 0.82 | 0.77 | 0.74 | 0.73 |
| 2 passes, 2 inner | 58 | 11.1 | 0.56 | 0.56 | 0.80 | 0.75 | 0.72 |
| 2 passes, 3 inner | 58 | 13.1 | 0.44 | 0.44 | 0.75 | 0.71 | 0.68 |
| 2 passes, 4 inner | 59 | 14.6 | 0.40 | 0.40 | 0.78 | 0.75 | 0.72 |
| 2 passes, 5 inner | 59 | 16.5 | 0.39 | 0.39 | 0.83 | 0.79 | 0.76 |
| 2 passes, W2, 2 inner | 58 | 15.2 | 0.45 | 0.45 | 0.88 | 0.83 | 0.80 |
| 2 passes, W2, 3 inner | 59 | 18.0 | 0.40 | 0.40 | 0.91 | 0.87 | 0.84 |
| 1 pass, 4 inner | 59 | 11.8 | 0.61 | 0.61 | 0.96 | 0.91 | 0.88 |
| 1 pass, 16 patterns, W2 | 159 | 9.2 | 0.73 | 0.73 | 1.03 | 0.89 | 0.80 |
| 1 pass, 32 patterns, W2 | 256 | 8.4 | 0.66 | 0.66 | 1.08 | 0.83 | 0.67 |
| 2 passes, 16 patterns, W2 | 154 | 10.5 | 0.55 | 0.55 | 0.92 | 0.80 | 0.71 |
| 2 passes, 24 patterns, W2 | 205 | 11.1 | 0.53 | 0.53 | 1.04 | 0.89 | 0.79 |
| 2 passes, 32 patterns, W2 | 264 | 11.1 | 0.47 | 0.47 | 1.05 | 0.81 | 0.65 |
| 2 passes, 48 patterns, W2 | 374 | 11.6 | 0.41 | 0.41 | 1.23 | 0.87 | 0.64 |

## Fourth round: patterns found by the solver, cut into local ones

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 60 | 9.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 passes, 3 inner | 59 | 13.7 | 0.44 | 0.46 | 0.73 | 0.69 | 0.73 |
| 2 passes, 32 patterns, W2 | 261 | 11.4 | 0.47 | 0.51 | 1.01 | 0.80 | 0.80 |
| 16 cut into 4 | 168 | 10.2 | 0.51 | 0.53 | 0.87 | 0.75 | 0.79 |
| 32 cut into 4 | 260 | 10.4 | 0.49 | 0.51 | 0.96 | 0.74 | 0.66 |
| 32 cut into 8 | 319 | 11.9 | 0.40 | 0.43 | 1.09 | 0.82 | 0.80 |
| 64 cut into 4 | 450 | 10.3 | 0.48 | 0.50 | 1.27 | 0.87 | 0.70 |
| 64 cut into 8 | 512 | 12.2 | 0.40 | 0.43 | 1.38 | 0.89 | 0.69 |
| 32 cut into 4, 2 inner | 261 | 15.3 | 0.39 | 0.42 | 1.06 | 0.83 | 0.80 |

## Fifth round: grids that follow the material

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 58 | 8.6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 passes, 3 inner | 60 | 13.9 | 0.44 | 0.46 | 0.77 | 0.72 | 0.75 |
| follow 0.01 | 99 | 12.3 | 0.42 | 0.44 | 0.75 | 0.68 | 0.74 |
| follow 0.02 | 101 | 11.8 | 0.42 | 0.44 | 0.71 | 0.63 | 0.66 |
| follow 0.02, all entries | 120 | 13.6 | 0.41 | 0.43 | 0.81 | 0.71 | 0.74 |
| follow 0.04 | 120 | 13.8 | 0.40 | 0.43 | 0.83 | 0.73 | 0.79 |
| follow 0.02, 2 inner | 103 | 18.6 | 0.37 | 0.40 | 0.92 | 0.84 | 0.94 |
| follow 0.02, 1 pass | 105 | 10.2 | 0.60 | 0.64 | 0.86 | 0.76 | 0.83 |
| follow 0.02, relax 1.1 | 106 | 13.8 | 0.40 | 0.43 | 0.77 | 0.69 | 0.73 |

## Sixth round: one relaxation per pass and colour

Fibres, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 59 | 7.6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| swing | 57 | 8.2 | 0.96 | 0.93 | 0.96 | 0.91 | 0.78 |
| less swing | 58 | 8.2 | 0.96 | 0.94 | 0.95 | 0.91 | 0.79 |
| more swing | 59 | 8.4 | 0.96 | 0.93 | 0.99 | 0.93 | 0.80 |
| swing, W2 | 57 | 9.8 | 0.70 | 0.70 | 0.86 | 0.82 | 0.75 |
| follow 0.02 | 100 | 11.3 | 0.42 | 0.44 | 0.72 | 0.64 | 0.65 |
| swing, follow 0.02 | 103 | 11.2 | 0.39 | 0.42 | 0.66 | 0.56 | 0.53 |
| swing, follow 0.02, relax 1.1 | 99 | 10.9 | 0.40 | 0.43 | 0.63 | 0.54 | 0.53 |
| swing, relax 1.1 | 58 | 7.8 | 0.96 | 0.95 | 0.95 | 0.93 | 0.88 |

Mixed, 10 layouts

| Variant | Set-up ms | ms per iteration | Iterations, 10 steps | Iterations, 30 steps | Time, 3 steps | Time, 10 steps | Time, 100 steps |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 passes | 59 | 7.6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| swing | 57 | 8.2 | 0.94 | 0.94 | 0.85 | 0.80 | 0.70 |
| less swing | 58 | 8.2 | 0.95 | 0.95 | 0.85 | 0.80 | 0.71 |
| more swing | 59 | 8.4 | 0.94 | 0.94 | 0.87 | 0.82 | 0.72 |
| swing, W2 | 57 | 9.8 | 0.83 | 0.84 | 0.92 | 0.87 | 0.81 |
| follow 0.02 | 100 | 11.3 | 0.90 | 0.91 | 1.28 | 1.17 | 1.07 |
| swing, follow 0.02 | 103 | 11.2 | 0.84 | 0.86 | 1.15 | 1.02 | 0.89 |
| swing, follow 0.02, relax 1.1 | 99 | 10.9 | 0.84 | 0.87 | 1.10 | 0.98 | 0.87 |
| swing, relax 1.1 | 58 | 7.8 | 0.94 | 0.95 | 0.90 | 0.88 | 0.84 |

## Trial trainings for design 2, first round

300 updates of 4 training materials, the same materials in the same order for every trial. Ratio of CG steps (with fractions) to the tuned standard method on the watching layouts `val` 100 to 111, after the last update. Design 1's full training needed about 800 updates for 0.92.

| Trial | Ratio | On 24 layouts, `val` 100 to 123 |
|:--|--:|--:|
| Design 1's form (width 32, 3 layers, fourth-root inputs, Adam) | 0.949 | 0.928 |
| + inputs on a log scale | 0.943 | 0.926 |
| + log scale, width 64 in 4 groups (about the same running time) | 0.934 | 0.918 |
| + log scale, optimiser Muon (step 0.02) for the middle layers | 0.921 | 0.906 |

Second round, all with inputs on a log scale and Muon for the middle layers:

| Trial | Ratio |
|:--|--:|
| Width 64 in 4 groups, Muon step 0.02 | 0.915 |
| Width 64 in 4 groups, deeper (5 and 3 layers), Muon step 0.02 | 0.922 |
| Width 32, Muon step 0.02, Adam step 5e-3 for the first and last layers | 0.927 |
| Width 32, Muon step 0.05 | 0.953 |

## The standard method once more

While design 1 was studied, some layouts looked as if they needed more work on the second grid. So the choice of the baseline was checked again on 40 training layouts (`train` 20000 to 20039, 30 steps): the W-cycle from grid 2 takes 14% fewer iterations, but an iteration costs about 16% more. Timed alone on 16 of these layouts, 40 steps, the ratio of total time is 1.005 (95% interval 0.937 to 1.063). The baseline stays the V-cycle that becomes a W-cycle from grid 3.

An oracle that knows the fastest of three standard cycles for every layout (V, W, grids that follow the material) would save 5% of the total time as a geometric mean and 2.5% of the median. The final test runs all three, so that this can be reported.

Numbers fitted to single layouts with the W-cycle from grid 2 take 97, 112, 84 and 78 iterations (layouts 6000, 6001, 6002, 6004), against 98, 142, 91 and 90 with the baseline's cycle. After the 16% higher cost that is no gain, so the network also keeps the baseline's cycle.

Third round: width 64 in 4 groups, 1000 updates planned, seed 1. It was stopped after 400 updates, when the fourth round made these forms obsolete. "Averaged" is a running average of the network.

| Trial | Ratio after 200 | averaged | Ratio after 400 | averaged |
|:--|--:|--:|--:|--:|
| Muon step 0.02 | 0.949 | 0.935 | 0.934 | 0.922 |
| Muon step 0.01, layers keep their size | 0.943 | 0.936 | 0.932 | 0.930 |
| Muon step 0.02, layers keep their size | 0.958 | 0.938 | | |
| Adam 2e-3 everywhere | 0.947 | 0.945 | | |

## What the fitted numbers do

The numbers fitted to eight training layouts (6000 to 6006 and 6008) were switched on in parts, 30 real time steps. Geometric mean of the iterations relative to the standard method:

| Fitted numbers in use | Ratio |
|:--|--:|
| all | 0.721 |
| only the finest grid | 0.881 |
| only the coarser grids | 0.928 |
| all, but averaged over cells of the same kind far from borders between materials | 0.735 |
| all, but averaged over cells of the same kind near borders | 0.918 |
| all, but the coarser grids averaged over cells of the same kind | 0.847 |

So the saving comes from the cells near borders, and only when the finest and the coarser grids fit each other. Averages of ten fits, the same for every material, save 2% on twelve other layouts. They do not depend on where a cell sits in the coarser grids.

Fourth round: width 96, bfloat16, Muon step 0.02, 500 updates planned, seed 1. Stopped after 250 updates, because no form learned faster than the ones before, and a new way of training looked more useful.

| Trial | Ratio after 125 | averaged | Ratio after 250 | averaged |
|:--|--:|--:|--:|--:|
| One shared network for the coarser grids | 0.945 | 0.945 | 0.919 | 0.920 |
| Own networks that see the grid above, layers keep their size | 0.945 | 0.940 | 0.929 | 0.920 |
| Own networks that see the grid above | 0.944 | 0.954 | 0.948 | 0.934 |
| The same, deeper (5 and 3 layers) | 0.945 | 0.950 | 0.935 | 0.940 |

Fifth round: cubes of 32 cells per side, 8 per update, 1000 updates, width 96, bfloat16, Muon step 0.02, seed 1. The ratio is measured on full-size layouts, as before. One of these updates takes about a quarter of the time of an update with 4 full-size layouts, so 1000 of them cost as much as about 250 of the older ones.

| Trial | Ratio after 250 | 500 | 750 | 1000 | averaged, 1000 |
|:--|--:|--:|--:|--:|--:|
| Whole layouts, own networks for the coarser grids | 0.955 | 0.933 | 0.912 | 0.906 | 0.908 |
| Windows of larger layouts, the same network | 0.930 | 0.917 | 0.912 | 0.906 | 0.907 |
| Whole layouts, one shared network for the coarser grids | 0.955 | 0.941 | 0.909 | 0.907 | 0.909 |
| Whole layouts, own networks, and a summary of the grid guides every block | 0.943 | 0.929 | 0.904 | 0.900 | 0.901 |

Sixth round: 12000 cubes (2000 whole layouts of 32 cells per side and 10000 windows of layouts of 64), 16 per update on two cores, 1000 updates. All have width 96, own networks for the coarser grids, a summary of the grid that guides every block, bfloat16, Muon step 0.02 and seed 1.

| Trial | Ratio after 250 | averaged | 500 | averaged | 750 | averaged | 1000 | averaged |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| As in the fifth round (stopped after 500) | 0.923 | 0.930 | 0.901 | 0.916 | | | | |
| Middle layers keep their size | 0.924 | 0.927 | 0.907 | 0.898 | 0.876 | 0.881 | 0.870 | 0.870 |
| The same, and the finest grid's network treats the three axes alike | 0.901 | 0.904 | 0.883 | 0.883 | 0.852 | 0.857 | 0.840 | 0.841 |
| The same, and so do the networks of the coarser grids (cut off after 500 by an interruption) | 0.896 | 0.895 | 0.885 | 0.881 | | | | |

## Design 2 on the deciding layouts

`val` 140 to 159, 100 steps, fastest of 3. The machine was noisy, see PROTOCOL3.md. Raw data: `design-2-val.json`.

| Method | Iterations | Total s | Set-up ms | Fewer iterations | Less time | Ratio of iterations (95%) | Ratio of time (95%) | Faster on | Largest residual |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| standard | 446 | 4.66 | 61 | 0.0% | 0.0% | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0 of 20 | 9.9e-09 |
| standard, one relaxation | 496 | 5.44 | 60 | -11.4% | -16.7% | 1.078 (1.059 to 1.099) | 1.078 (1.029 to 1.122) | 3 of 20 | 9.9e-09 |
| standard, W-cycle | 410 | 5.35 | 61 | 8.0% | -14.9% | 0.905 (0.878 to 0.931) | 1.088 (1.026 to 1.149) | 3 of 20 | 9.9e-09 |
| standard, grids that follow the material | 412 | 6.00 | 104 | 7.5% | -28.8% | 0.903 (0.843 to 0.946) | 1.220 (1.129 to 1.303) | 2 of 20 | 9.9e-09 |
| best standard method, chosen afterwards | 431 | 4.66 | 61 | 3.3% | 0.0% | 0.965 (0.895 to 1.006) | 0.971 (0.935 to 1.000) | 4 of 20 | 9.9e-09 |
| Design 2, random start 0 | 404 | 4.54 | 223 | 9.2% | 2.5% | 0.847 (0.822 to 0.874) | 0.896 (0.827 to 0.958) | 15 of 20 | 9.9e-09 |

## Design 3 on the deciding layouts

`val` 140 to 159, 100 steps, fastest of 5. Design 2 ran again in the same session, with the leaner code. Raw data: `design-3-val.json`.

| Method | Iterations | Total s | Set-up ms | Fewer iterations | Less time | Ratio of iterations (95%) | Ratio of time (95%) | Faster on | Largest residual |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| standard | 446 | 4.05 | 58 | 0.0% | 0.0% | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0 of 20 | 9.9e-09 |
| Design 3, random start 0 | 402 | 3.98 | 208 | 9.7% | 1.8% | 0.844 (0.818 to 0.873) | 0.916 (0.888 to 0.948) | 16 of 20 | 9.9e-09 |
| Design 2, random start 0 | 404 | 3.95 | 208 | 9.2% | 2.5% | 0.847 (0.822 to 0.872) | 0.921 (0.895 to 0.948) | 18 of 20 | 9.9e-09 |
