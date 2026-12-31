# Method

## The problem

Let k(x) be the conductivity on the unit cube, scaled so that its largest value is 1, and u the temperature. The heat equation is

```math
\partial_t u = \nabla\cdot(k\nabla u) + q(x,t).
```

Backward Euler in time and seven-point finite volumes on 64³ cells give one linear system per time step:

```math
A u_t = b_t,\qquad A = I + \Delta t\,L,\qquad b_t = u_{t-1} + \Delta t\,s + q_t .
```

Here L is the discrete diffusion operator, s holds the temperatures of the held sides, and q_t is the heat that the source adds in step t. The conductivity between two cells is the harmonic mean of their values. A is symmetric positive definite and stays the same for all 100 steps.

| Part | Choice |
|:--|:--|
| Materials | Spheres, fibres, laminates, grains or smooth blobs, at random. About 30% have a third material |
| Jump of the conductivity | Log-uniform between 10² and 10⁶ |
| Step length Δt | Log-uniform between 10⁻³ and 1 |
| Sides | Each is insulated or held at a fixed temperature, with equal probability |
| Source | A hot spot that crosses the cube at 0.01 to 0.1 of the side per step and turns back at the sides |
| End of a solve | ‖b − Au‖ ≤ 10⁻⁸ ‖b‖, recomputed in double precision |

The source has to move. If it stays in place and only swings in strength, earlier solutions predict the next one so well that little work is left for any preconditioner.

## The standard method

CG with a box multigrid preconditioner. The interpolation P follows from the matrix, coarse matrices are Galerkin products PᵀAP, and the grids have 64³, 32³, 16³, 8³ and 4³ cells. The coarsest system is solved exactly.

- Two red-black smoothing passes on the finest grid, with relaxations 0.8 and 1.15, then 1.3 and 0.9. After the coarse correction they run in the opposite order.
- One Gauss-Seidel pass on each coarser grid.
- A V-cycle on the two finest grids that becomes a W-cycle from the third grid on.
- Single precision inside the preconditioner, double precision for CG.
- The starting guess $3u_{t-1}-3u_{t-2}+u_{t-3}$, extrapolated from the last three solutions.

## What the network sets

The network looks at a material once. For every block of 2 × 2 × 2 cells it answers with

- a relaxation for each cell, two on the finest grid (one per pass) and one on the coarser grids that are smoothed. A raw output a becomes ω = 2σ(a + a₀), which lies between 0 and 2. Here σ is the logistic function, and a₀ is chosen so that a = 0 gives the standard value.
- a factor for each interpolation weight. A raw output g multiplies the weight by exp(3 tanh(g/3)). The weights of each cell are then rescaled so that the sum of their sizes stays the same.

A network that answers zero everywhere gives the standard method. An iteration performs the same operations for both.

**CG stays valid for every output.** Write ‖e‖²_A = eᵀAe. Relaxing cell i of an error e with residual r = Ae changes ‖e‖²_A by −ω_i(2 − ω_i) r_i²/a_ii ≤ 0, so every smoothing pass shrinks the error. The passes after the coarse correction are the A-adjoint of those before it, restriction is the transpose of interpolation, and coarse matrices are Galerkin products. The preconditioner is therefore symmetric positive definite in exact arithmetic. The tests check symmetry and positivity numerically for networks with random weights.

## The three designs

| | Design 1 | Design 2 | Design 3 |
|:--|:--|:--|:--|
| Width | 32 | 96 | 96 |
| Layers, finest and coarser grids | 3 and 2 | 4 and 3 | 4 and 3 |
| Free parameters | 0.16 million | 2.15 million | 0.53 million |
| Inputs | Fourth roots | Fourth roots and logarithms | Fourth roots and logarithms |
| Coarser grids | One shared network | Two networks that also see the grid above | Two networks that also see the grid above |
| Treats the three axes alike | No | On the finest grid | On all grids |
| Training solves from | The first 25 steps | The first 25 steps | All 100 steps |
| Updates | 3600 on 64³ | 8000 on 32³, 600 on 64³ | 12000 on 32³, 600 on 64³ |
| Training time, four CPU cores | 2.1 hours | 3.2 hours | 4.4 hours |
| Set-up time, network included | 177 ms | 208 ms | 208 ms |

The standard method needs 58 ms for its set-up.

**Training.** The loss is the measured convergence of CG. From stored residuals of real time steps, up to nine CG iterations run with the network's preconditioner. Training minimises the negative logarithm of the average fall of log₁₀‖r‖ per iteration. The gradient passes through CG and all operations of the preconditioner by hand-written adjoint code (`composite/gradient3.py`), which the tests compare with finite differences. No reference solution is needed.

## How it was judged

- **Yes** needed median iterations and median total time at least 10% below the standard method, every solve converged, and three networks with different random starts that agree on new test materials.
- **No** followed if three designs missed the 10% on the 20 deciding validation materials, or if perfect numbers would save less than 15% of the total time on every problem considered.
- Methods take turns on each material, and the fastest repeat counts for each of them. The network's running time is part of its set-up. Training time is reported but not charged.
- Intervals are 95% percentile bootstrap intervals over materials. They do not cover variation between training runs.

All changes made on the way are dated in [PROTOCOL3.md](../composite/PROTOCOL3.md).

## Related work

- **Learned interpolation:** Greenfeld et al., *Learning to optimize multigrid PDE solvers*, ICML 2019, [arXiv:1902.10248](https://arxiv.org/abs/1902.10248). Luz et al., *Learning algebraic multigrid using graph neural networks*, 2020, [arXiv:2003.05744](https://arxiv.org/abs/2003.05744).
- **Learned smoothing:** Kuznichov, *Learning relaxation for multigrid*, 2022, [arXiv:2207.11255](https://arxiv.org/abs/2207.11255). Huang, Li and Xi, *Learning optimal multigrid smoothers via neural networks*, SIAM J. Sci. Comput. 45(3), [doi:10.1137/21M1430030](https://doi.org/10.1137/21M1430030). Weymouth, *Data-driven multi-grid solver for accelerated pressure projection*, Computers & Fluids 246, [doi:10.1016/j.compfluid.2022.105620](https://doi.org/10.1016/j.compfluid.2022.105620).
- **Total time:** Chillón et al., *Acceleration of an algebraic multigrid pressure solver using graph neural networks*, 2026, [arXiv:2606.19251](https://arxiv.org/abs/2606.19251), report 4% to 37% less wall-clock time.
- **A related negative result:** Ranjan, *Learned smoothing in operator-adapted multigrid*, 2026, [arXiv:2610.30692](https://arxiv.org/abs/2610.30692), finds no computational advantage in 2D with jumps of 10⁴.
- **Weak baselines:** McGreivy and Hakim, Nature Machine Intelligence 6, 2024, [doi:10.1038/s42256-024-00897-5](https://doi.org/10.1038/s42256-024-00897-5).
- **Building blocks:** box multigrid, Dendy, J. Comput. Phys. 48, 1982, [doi:10.1016/0021-9991(82)90057-2](https://doi.org/10.1016/0021-9991(82)90057-2). hypre, Falgout and Yang, 2002, [doi:10.1007/3-540-47789-6_66](https://doi.org/10.1007/3-540-47789-6_66).
