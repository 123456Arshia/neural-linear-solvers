import numpy as np
import pytest

from composite.gradient3 import INNER, Gradient
from composite.problems3 import make
from composite.solver3 import Options, Setup, condition

N = 16


def settings(p, rng):
    """Free relaxations and weights on every grid, and a function that hands them out."""
    fields, sizes = [rng.uniform(0.7, 1.4, (N,) * 3) for _ in range(2)], {}

    def choose(k, matrix, mass, loss, W):
        if k not in sizes:
            sizes[k] = [rng.uniform(0.7, 1.4, mass[INNER].shape), W[INNER] * rng.uniform(0.8, 1.2, W[INNER].shape)]
            sizes[k][1][::2, ::2, ::2, 0] = 1  # A cell that stays on the coarse grid keeps its value.
        W[INNER] = sizes[k][1]
        return sizes[k][0] if k else np.ones_like(sizes[k][0])  # The fields are for the finest grid.
    return fields, sizes, choose


@pytest.mark.parametrize("family", ["mixed", "fibres"])
def test_gradient(family):
    p, rng = make("train", 3, N, family=family), np.random.default_rng(0)
    fields, sizes, choose = settings(p, rng)
    r, g = np.zeros_like(p.d), np.zeros_like(p.d)
    r[INNER], g[INNER] = rng.standard_normal((2, N, N, N))

    def value(r=r):
        return (Gradient(p, fields, choose, kind=np.float64).apply(r) * g).sum()
    run = Gradient(p, fields, choose, kind=np.float64)
    out = run.apply(r)
    fast = np.zeros_like(r)
    data = Setup(p, Options(single=False), choose=choose, passes=lambda: fields).data
    condition(data, r, fast)
    assert np.allclose(out, fast, rtol=1e-10, atol=1e-12 * np.abs(fast).max())
    rbar = run.back(g)
    assert np.isclose((rbar * r).sum(), (out * g).sum(), rtol=1e-9)  # M is linear, and symmetric:
    assert np.allclose(rbar, run.apply(g), rtol=1e-7, atol=1e-9 * np.abs(rbar).max())
    passes, relax, weights = run.finish()
    for name, field, slope in [("passes", fields[0], passes[0]), ("passes", fields[1], passes[1]),
                               ("relax", sizes[1][0], relax[1]), ("weights 0", sizes[0][1], weights[0]), ("weights 1", sizes[1][1], weights[1])]:
        move = rng.standard_normal(field.shape) * field
        if name.startswith("weights"):
            move[::2, ::2, ::2, 0] = 0
        keep, step = field.copy(), 1e-5
        field[:] = keep + step * move
        above = value()
        field[:] = keep - step * move
        below = value()
        field[:] = keep
        assert np.isclose((above - below) / (2 * step), (slope * move).sum(), rtol=1e-5), name


def test_with_the_grids_that_follow_the_material():
    p, rng = make("train", 3, 32, family="fibres"), np.random.default_rng(0)
    r, g, out = np.zeros_like(p.d), np.zeros_like(p.d), np.zeros_like(p.d)
    r[INNER], g[INNER] = rng.standard_normal((2, 32, 32, 32))
    one = np.ones((32,) * 3)
    run = Gradient(p, [one, one], kind=np.float64, bar=0.02)
    mine = run.apply(r)
    condition(Setup(p, Options(single=False, follow=0.02)).data, r, out)
    assert np.allclose(mine, out, rtol=1e-9, atol=1e-11 * np.abs(out).max())
    assert np.allclose(run.back(g), run.apply(g), rtol=1e-7, atol=1e-9 * np.abs(g).max())
