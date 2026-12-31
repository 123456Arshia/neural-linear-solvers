import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from composite.kernels3 import box_apply, box_setup
from composite.problems3 import INNER, make, moving_spot
from composite.setup3 import grids
from composite.solver3 import Options, Setup, coarse_product, condition, simulate

N, STEPS = 16, 12
EVERY = [Options(), Options(fine=1, single=False), Options(fine=3, relax=1.1), Options(history=4), Options(coarse_patterns=6, dig=12),
         Options(patterns=6), Options(history=3, coarse_patterns=6, dig=12, patterns=6, learn=3), Options(cycles=1), Options(twice_from=1), Options(inner=3), Options(swing=(0.8, 1.15, 1.3, 0.9))]
LOCAL = Options(coarse_patterns=12, dig=20, local=3)
FOLLOW = Options(follow=0.02)


@pytest.fixture(scope="module", params=["mixed", "fibres"])
def problem(request):
    return make("train", 11, N, family=request.param)


@pytest.mark.parametrize("options", EVERY)
def test_every_variant_gives_the_direct_solution(problem, options):
    p, spots = problem, moving_spot("train", 11, STEPS, N)
    A, u = p.matrix().tocsc(), p.start[INNER].ravel()
    for e in spots:
        u = spsolve(A, u + p.loads[0][INNER].ravel() + np.einsum("i,j,k->ijk", *e).ravel())
    record = simulate(p, Setup(p, options), spots, STEPS)
    assert record.residuals.max() <= 1e-8
    assert np.abs(record.last[INNER].ravel() - u).max() < 1e-4 * np.abs(u).max()


@pytest.mark.parametrize("options", [o for o in EVERY if o.inner == 1])
def test_the_conditioner_is_symmetric_and_positive(problem, options):
    p, rng = problem, np.random.default_rng(0)
    data = Setup(p, Options(**{**options.__dict__, "single": False})).data
    a, b, Ma, Mb = (np.zeros_like(p.d) for _ in range(4))
    a[INNER], b[INNER] = rng.standard_normal((2, N, N, N))
    condition(data, a, Ma), condition(data, b, Mb)
    assert np.isclose((a * Mb).sum(), (b * Ma).sum(), rtol=1e-8)
    assert (a * Ma).sum() > 0 and (b * Mb).sum() > 0


def test_one_pass_is_the_old_box_multigrid(problem):
    p = problem
    r, new, old = (np.zeros_like(p.d) for _ in range(3))
    r[INNER] = np.random.default_rng(1).standard_normal((N, N, N))
    condition(Setup(p, Options(fine=1, single=False)).data, r, new)
    box_apply(box_setup(p.d, p.x, p.y, p.z, cycles=2, twice_from=2), r, old)
    assert np.allclose(new, old, rtol=1e-10, atol=1e-12 * np.abs(old).max())


def test_coarse_patterns_are_solved_exactly(problem):
    from composite.solver3 import coarse_product, coarse_solve
    data = Setup(problem, Options(coarse_patterns=5, dig=12, single=False)).data
    levels, inverse, cycles, twice_from, _, V, AV, inner, local, other, passes = data
    assert np.allclose(V @ AV.T, np.eye(5), atol=1e-8)
    f = coarse_product(levels[1][4], V[2]).reshape(levels[1][7].shape)
    levels[1][7][:] = f
    coarse_solve(levels, inverse, cycles, twice_from, V, AV, inner, local, other)
    assert np.allclose(levels[1][8].ravel(), V[2], atol=1e-8 * np.abs(V[2]).max())


def test_relaxations_of_every_pass(problem):
    first = (np.indices((N,) * 3).sum(0) % 2 == 0)  # The colour that is smoothed first holds the corner cell.
    swing, fields = (0.8, 1.15, 1.3, 0.9), [np.where(first, 0.8, 1.15), np.where(first, 1.3, 0.9)]
    r, one, two, a, b, Ma, Mb = (np.zeros_like(problem.d) for _ in range(7))
    r[INNER], a[INNER], b[INNER] = np.random.default_rng(0).standard_normal((3, N, N, N))
    data = Setup(problem, Options(swing=swing, single=False)).data
    condition(data, r, one)
    condition(Setup(problem, Options(single=False), passes=lambda: fields).data, r, two)
    assert np.allclose(one, two, rtol=1e-12, atol=1e-14)
    condition(data, a, Ma), condition(data, b, Mb)
    assert np.isclose((a * Mb).sum(), (b * Ma).sum(), rtol=1e-10) and (a * Ma).sum() > 0


def test_the_fast_setup_gives_the_same_grids(problem):
    p, seen = problem, []

    def choose(k, C, mass, loss, W):
        seen.append(k)
        W *= 0.9
        return np.full(tuple(n - 2 for n in mass.shape), 1.1)
    for change in (None, choose):
        a, inverse, second = grids(p.d, p.x, p.y, p.z, 1.05, change)
        b, old_inverse, *_ = box_setup(p.d, p.x, p.y, p.z, 1.05, choose=change)
        assert len(a) == len(b) and np.allclose(inverse, old_inverse, rtol=1e-8, atol=1e-10 * np.abs(inverse).max())
        for u, v in zip(a, b):
            for q in range(7):
                inner = (slice(1, -1),) * 3 if u[q].shape[0] > 1 else ()
                assert np.allclose(u[q][inner], v[q][inner], rtol=1e-9, atol=1e-10 * np.abs(v[q]).max(initial=0.0))
        assert np.array_equal(second, a[1][4])
    assert seen == [0, 1, 0, 1]


def test_the_spot_stays_inside_and_moves():
    e = moving_spot("train", 3, 200, 32)
    place = e.argmax(2) / 32
    assert place.min() >= 0 and place.max() < 1 and np.ptp(place, axis=0).max() > 0.2
    assert np.array_equal(e[:50], moving_spot("train", 3, 50, 32))


def test_the_fibre_family_does_not_change_the_old_layouts():
    old, new = make("train", 6, N), make("train", 6, N, family="fibres")
    assert new.pattern == "fibres" and new.contrast >= 1e4 and not np.array_equal(old.k, new.k)


def test_grids_that_follow_the_material():
    from composite.follow3 import groups, product, smooth_groups, sparse_rows, turned
    p = make("train", 5, 32, family="fibres")
    C = grids(p.d, p.x, p.y, p.z)[2]
    A = sparse_rows(C)
    v, out = np.random.default_rng(0).standard_normal(16**3), np.zeros(16**3)
    for i in range(16**3):
        out[i] = A[2][A[0][i]:A[0][i + 1]] @ v[A[1][A[0][i]:A[0][i + 1]]]
    u = np.zeros(C.shape[:3])
    u[INNER] = v.reshape(16, 16, 16)
    assert np.allclose(out, coarse_product(C, u.ravel()).reshape(u.shape)[INNER].ravel(), rtol=1e-9, atol=1e-9 * np.abs(out).max())
    group, count = groups(*A, 0.02)
    assert group.max() == count - 1 and len(np.unique(group[group >= 0])) == count
    P = smooth_groups(*A, group, count, 2 / 3, 0.1)
    dense = lambda M, m: np.array([np.bincount(M[1][a:b], M[2][a:b], m) for a, b in zip(M[0], M[0][1:])])
    small = product(*turned(*P, count), *product(*A, *P, count, 10, False), count, 10, True)
    assert np.allclose(dense(small, count), dense(P, count).T @ dense(A, 16**3) @ dense(P, count))
    assert (small[1][small[0][:-1]] == np.arange(count)).all()


@pytest.fixture(scope="module")
def larger():
    return make("train", 4, 32, family="fibres")  # The second grid needs at least one block of 8 cells.


@pytest.mark.parametrize("extra", [LOCAL, FOLLOW])
def test_local_patterns_and_other_grids_keep_the_solution_and_the_symmetry(larger, extra):
    p, rng, spots = larger, np.random.default_rng(0), moving_spot("train", 4, 6, 32)
    plain, local = simulate(p, Setup(p, Options()), spots, 6), simulate(p, Setup(p, extra), spots, 6)
    assert np.abs(plain.last - local.last).max() < 1e-5 * np.abs(plain.last).max()
    assert local.counts.sum() <= plain.counts.sum()
    data = Setup(p, Options(**{**extra.__dict__, "single": False})).data
    a, b, Ma, Mb = (np.zeros_like(p.d) for _ in range(4))
    a[INNER], b[INNER] = rng.standard_normal((2, 32, 32, 32))
    condition(data, a, Ma), condition(data, b, Mb)
    assert np.isclose((a * Mb).sum(), (b * Ma).sum(), rtol=1e-8) and (a * Ma).sum() > 0


def test_the_matrix_of_the_local_patterns(larger):
    from composite.local3 import assemble, down, hats, nodes, up
    p, rng = larger, np.random.default_rng(0)
    C, corner = grids(p.d, p.x, p.y, p.z)[2], nodes(2)
    B = rng.standard_normal((8, 512, 16)) * np.repeat(hats(8), 2, 1)
    E, F, G = assemble(C, B, corner, 54), rng.standard_normal(54), np.zeros(54)
    u = np.zeros(C.shape[:3])
    up(B, corner, F, u)
    down(B, corner, coarse_product(C, u.ravel()).reshape(u.shape), G)
    assert np.allclose(E @ F, G, rtol=1e-10, atol=1e-10 * np.abs(G).max()) and np.allclose(E, E.T)
    assert np.allclose(hats(8).sum(1), 1)
