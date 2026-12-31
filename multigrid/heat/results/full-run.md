# Heat warm start: full training, 3 random starts (2026-12-25, Colab)

Three networks (width 24, 4 directions, 30,000 steps each) trained on 6,000 heat equations on a 64 x 64 grid, on a T4 GPU.
Checked on 300 validation equations (900 systems). No solve failed the final check. The test equations have not been opened.
Timings are for one CPU thread on the Colab machine.

## Mean Jacobi-CG iterations

| Starting guess | Easy 1e-2 | Medium 1e-2 | Hard 1e-2 | Easy 1e-4 | Medium 1e-4 | Hard 1e-4 | Easy 1e-6 | Medium 1e-6 | Hard 1e-6 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Zero | 18.0 | 51.0 | 102.9 | 35.2 | 99.1 | 215.4 | 51.8 | 142.3 | 287.7 |
| Previous temperature | 11.0 | 29.6 | 50.2 | 28.8 | 78.9 | 145.3 | 45.8 | 123.3 | 233.2 |
| Extrapolated from two steps | 10.2 | 32.5 | 65.9 | 27.7 | 81.8 | 164.6 | 44.8 | 127.3 | 252.1 |
| Previous + 12 Jacobi sweeps | 4.3 | 21.1 | 44.8 | 19.5 | 68.0 | 135.5 | 35.5 | 112.2 | 222.8 |
| Previous + POD, 64 patterns | 6.5 | 14.8 | 41.0 | 23.5 | 60.1 | 135.3 | 41.2 | 109.9 | 230.9 |
| Network, start 0 | 0.0 | 2.3 | 16.5 | 6.2 | 22.6 | 82.4 | 23.5 | 69.6 | 185.0 |
| Network, start 1 | 0.0 | 2.3 | 17.2 | 6.1 | 22.8 | 82.4 | 23.5 | 69.7 | 184.7 |
| Network, start 2 | 0.0 | 2.1 | 17.4 | 6.0 | 22.7 | 82.3 | 23.5 | 70.2 | 186.2 |

Every 95% interval for iterations saved against the best other guess is above zero, for every start, group and tolerance.

## Mean total time in ms, one CPU thread

| Method | Easy 1e-2 | Medium 1e-2 | Hard 1e-2 | Easy 1e-4 | Medium 1e-4 | Hard 1e-4 | Easy 1e-6 | Medium 1e-6 | Hard 1e-6 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Zero | 1.19 | 3.12 | 6.28 | 2.28 | 6.06 | 13.00 | 3.31 | 8.68 | 17.18 |
| Previous temperature | 0.76 | 1.82 | 3.12 | 1.90 | 4.85 | 8.87 | 2.97 | 7.55 | 14.11 |
| Extrapolated from two steps | 0.72 | 1.98 | 4.07 | 1.81 | 4.96 | 9.95 | 2.91 | 7.71 | 15.09 |
| Previous + 12 Jacobi sweeps | 0.82 | 1.75 | 3.29 | 1.77 | 4.57 | 8.75 | 2.76 | 7.25 | 13.87 |
| Previous + POD, 64 patterns | 3.55 | 3.96 | 5.68 | 4.63 | 6.68 | 11.38 | 5.75 | 9.72 | 17.01 |
| Network, start 0 | 22.37 | 22.35 | 23.06 | 22.78 | 23.56 | 27.15 | 23.88 | 26.42 | 33.32 |
| Network, start 1 | 22.37 | 22.04 | 23.01 | 22.77 | 23.27 | 27.05 | 23.91 | 26.12 | 33.18 |
| Network, start 2 | 22.33 | 21.99 | 23.13 | 22.72 | 23.20 | 27.13 | 23.84 | 26.04 | 33.32 |
| Multigrid-CG, new setup | 11.52 | 10.83 | 10.70 | 12.73 | 12.50 | 12.85 | 14.08 | 14.03 | 15.07 |
| Sparse Cholesky, reused while the matrix is fixed | 4.30 | 3.29 | 2.71 | 4.30 | 3.29 | 2.71 | 4.30 | 3.29 | 2.71 |

## Limits

- The validation equations also chose which saved network to keep, so the iteration numbers may be slightly optimistic.
- One grid size only. The network's time on a GPU was not measured.
