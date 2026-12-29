"""CG for many time steps with one 3D matrix, with every standard way to save time that we know of. One CPU thread.

    setup = Setup(problem, Options(fine=2, single=True))
    record = simulate(problem, setup, spots, steps=100)

The conditioner is the box multigrid of composite.kernels3. On top of it come:
- several smoothing passes on the finest grid, and the conditioner in float32
- a starting guess extrapolated from the last three solutions and projected on the latest corrections
- slow patterns of the second grid, found by a few CG steps on that grid during the set-up
- slow patterns of the finest grid, learned from the CG runs of the first time steps

A slow pattern is an error that the conditioner barely reduces. Both kinds are removed exactly in every CG step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from composite.kernels3 import (advance, coarse_residual, dot, first_sweeps, half_sweep, prolong, residual,
                                restrict, sweep, update)
from composite.follow3 import fill, follow, hierarchy
from composite.local3 import assemble, down, exact_inverse, localise, nodes, up
from composite.setup3 import grids
from heat.fast import jit


@dataclass(frozen=True)
class Options:
    fine: int = 2  # smoothing passes on the finest grid, before and after the coarse grids
    relax: float = 1.0
    swing: tuple = ()  # factors on the relaxations of the finest grid: two for each pass, one per colour
    cycles: int = 2
    twice_from: int = 2
    inner: int = 1  # CG steps on the second grid per use of the conditioner, each with one cycle (a K-cycle)
    single: bool = True  # conditioner in float32
    history: int = 0  # earlier corrections that the guess is projected on
    coarse_patterns: int = 0  # slow patterns of the second grid
    dig: int = 30  # CG steps on the second grid to find them
    follow: float = 0.0  # coarse grids that follow the material: how strong a coupling must be, see composite.follow3
    drop: float = 0.1  # small entries that are left out of their interpolation
    local: int = 0  # patterns per node of a coarse lattice that they are cut into, see composite.local3
    patterns: int = 0  # slow patterns of the finest grid
    learn: int = 2  # time steps that they are learned from


@jit
def first_sweep(C, w, f, u):
    """The forward sweep from a guess of zero. Only cells that were already visited count."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v, c = f[i, j, k], C[i, j, k]
                v += (c[0] * u[i - 1, j - 1, k - 1] + c[1] * u[i - 1, j - 1, k] + c[2] * u[i - 1, j - 1, k + 1]
                      + c[3] * u[i - 1, j, k - 1] + c[4] * u[i - 1, j, k] + c[5] * u[i - 1, j, k + 1]
                      + c[6] * u[i - 1, j + 1, k - 1] + c[7] * u[i - 1, j + 1, k] + c[8] * u[i - 1, j + 1, k + 1]
                      + c[9] * u[i, j - 1, k - 1] + c[10] * u[i, j - 1, k] + c[11] * u[i, j - 1, k + 1] + c[12] * u[i, j, k - 1])
                u[i, j, k] = w[i, j, k] * v


@jit
def rest_after(C, w, u, r):
    """The residual after first_sweep. What the sweep already balanced is u / w."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                c = C[i, j, k]
                r[i, j, k] = ((1 / w[i, j, k] - c[13]) * u[i, j, k] + c[14] * u[i, j, k + 1]
                              + c[15] * u[i, j + 1, k - 1] + c[16] * u[i, j + 1, k] + c[17] * u[i, j + 1, k + 1]
                              + c[18] * u[i + 1, j - 1, k - 1] + c[19] * u[i + 1, j - 1, k] + c[20] * u[i + 1, j - 1, k + 1]
                              + c[21] * u[i + 1, j, k - 1] + c[22] * u[i + 1, j, k] + c[23] * u[i + 1, j, k + 1]
                              + c[24] * u[i + 1, j + 1, k - 1] + c[25] * u[i + 1, j + 1, k] + c[26] * u[i + 1, j + 1, k + 1])


@njit(fastmath=True)
def coarse_cycle(levels, inverse, cycles, twice_from):
    """One cycle on the second grid from a guess of zero. Symmetric. The right-hand side is levels[1][7], the result levels[1][8]."""
    last = len(levels) - 1
    visits, k, down = np.zeros(last + 1, np.int64), 1, True
    visits[1] = 1
    levels[1][8][:] = 0.0
    while True:
        if down:
            if k == last:
                f, u = levels[k][7], levels[k][8]
                m = f.shape[0] - 2
                u[1:-1, 1:-1, 1:-1] = np.dot(inverse, f[1:-1, 1:-1, 1:-1].copy().reshape(m**3)).reshape((m, m, m))
                if k == 1:
                    return
                down = False
                continue
            _, _, _, _, C, w, W, f, u, rest = levels[k]
            if visits[k] == 1:
                first_sweep(C, w, f, u)
                rest_after(C, w, u, rest)
            else:
                sweep(C, w, f, u, False)
                coarse_residual(C, f, u, rest)
            k += 1
            restrict(W, rest, levels[k][7])
            levels[k][8][:] = 0.0
            visits[k] = 1
        else:
            k -= 1
            _, _, _, _, C, w, W, f, u, rest = levels[k]
            prolong(W, levels[k + 1][8], u)
            sweep(C, w, f, u, True)
            if k >= twice_from and visits[k] < cycles:
                visits[k] += 1
                down = True
            elif k == 1:
                return


@njit(fastmath=True)
def with_patterns(levels, inverse, cycles, twice_from, V, AV, local, other):
    """coarse_cycle with patterns solved exactly before and after. V is orthonormal in the energy of the second grid.

    local holds patterns that live around the nodes of a lattice instead, as (B, corner, inverse of their matrix).
    other holds the grids that follow the material. They are also used before and after.
    """
    f, u = levels[1][7], levels[1][8]
    B, corner, exact = local
    C, rest = levels[1][4], levels[1][9]
    if other[1]:
        mine = np.zeros_like(f)
        follow(*other, f, mine)
        coarse_residual(C, f, mine, rest)
        f[:] = rest
        coarse_cycle(levels, inverse, cycles, twice_from)
        coarse_residual(C, f, u, rest)
        follow(*other, rest, u)
        for i in range(1, u.shape[0] - 1):
            for j in range(1, u.shape[0] - 1):
                for k in range(1, u.shape[0] - 1):
                    u[i, j, k] += mine[i, j, k]
        return
    if B.shape[0]:
        F, mine = np.zeros(exact.shape[0], f.dtype), np.zeros_like(f)
        down(B, corner, f, F)
        up(B, corner, np.dot(exact, F), mine)
        coarse_residual(C, f, mine, rest)
        f[:] = rest
        coarse_cycle(levels, inverse, cycles, twice_from)
        coarse_residual(C, f, u, rest)
        down(B, corner, rest, F)
        up(B, corner, np.dot(exact, F), u)
        for i in range(1, u.shape[0] - 1):
            for j in range(1, u.shape[0] - 1):
                for k in range(1, u.shape[0] - 1):
                    u[i, j, k] += mine[i, j, k]
        return
    if V.shape[0] == 0:
        coarse_cycle(levels, inverse, cycles, twice_from)
        return
    size, shape = f.size, f.shape
    c = np.dot(V, f.reshape(size))
    f -= np.dot(c, AV).reshape(shape)
    coarse_cycle(levels, inverse, cycles, twice_from)
    u += np.dot(c - np.dot(AV, u.reshape(size)), V).reshape(shape)


@jit
def coarse_advance(C, h, beta, p, q):
    """p = h + beta p and q = C p. Returns p'q."""
    n, total = C.shape[0] - 2, 0.0
    beta = p.dtype.type(beta)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                p[i, j, k] = h[i, j, k] + beta * p[i, j, k]
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v, t = 2 * C[i, j, k, 13] * p[i, j, k], 0
                for a in range(i - 1, i + 2):
                    for b in range(j - 1, j + 2):
                        v -= C[i, j, k, t] * p[a, b, k - 1] + C[i, j, k, t + 1] * p[a, b, k] + C[i, j, k, t + 2] * p[a, b, k + 1]
                        t += 3
                q[i, j, k] = v
                total += p[i, j, k] * v
    return total


@jit
def coarse_update(alpha, p, q, u, r, f):
    """u += alpha p and r -= alpha q, with a copy of r in f."""
    n = p.shape[0] - 2
    alpha = p.dtype.type(alpha)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                u[i, j, k] += alpha * p[i, j, k]
                r[i, j, k] -= alpha * q[i, j, k]
                f[i, j, k] = r[i, j, k]


@njit(fastmath=True)
def coarse_solve(levels, inverse, cycles, twice_from, V, AV, inner, local, other):
    """inner CG steps on the second grid. With more than one, the conditioner depends on the right-hand side."""
    if inner == 1:
        with_patterns(levels, inverse, cycles, twice_from, V, AV, local, other)
        return
    C, f, h = levels[1][4], levels[1][7], levels[1][8]
    r, u, p, q = f.copy(), np.zeros_like(f), np.zeros_like(f), np.zeros_like(f)
    rz = 0.0
    for step in range(inner):
        with_patterns(levels, inverse, cycles, twice_from, V, AV, local, other)
        old, rz = rz, dot(r, h)
        energy = coarse_advance(C, h, rz / old if step else 0.0, p, q)
        if not energy > 0:
            break
        coarse_update(rz / energy, p, q, u, r, f)
    h[:] = u


@njit(fastmath=True)
def condition(data, r, out):
    """out = M r. Symmetric positive definite for relaxations in (0, 2) and inner = 1.

    passes[k] are the relaxations of smoothing pass k over the diagonal. The passes run backwards after the coarse grids."""
    levels, inverse, cycles, twice_from, fine, V, AV, inner, local, other, passes = data
    d, x, y, z, _, w, W, f, u, rest = levels[0]
    f[:] = r
    first_sweeps(d, x, y, z, passes[0], f, u)
    for k in range(1, fine):
        half_sweep(d, x, y, z, passes[k], f, u, 0)
        half_sweep(d, x, y, z, passes[k], f, u, 1)
    residual(d, x, y, z, f, u, rest)
    restrict(W, rest, levels[1][7])
    coarse_solve(levels, inverse, cycles, twice_from, V, AV, inner, local, other)
    prolong(W, levels[1][8], u)
    for k in range(fine - 1, -1, -1):
        half_sweep(d, x, y, z, passes[k], f, u, 1)
        half_sweep(d, x, y, z, passes[k], f, u, 0)
    out[:] = u


@njit(fastmath=True)
def correct(V, AV, r, h, h4):
    """h = h - V V'A h + V V'r, in float32. The patterns' share of the error is solved exactly instead of by the conditioner.

    In exact arithmetic V'r is zero from the first step on. Keeping the term removes the rounding errors that would pile up.
    """
    size = h.size
    h4[:] = r.reshape(size)
    c = np.dot(V, h4)
    h4[:] = h.reshape(size)
    c -= np.dot(AV, h4)
    h4[:] = np.dot(c, V)
    flat = h.reshape(size)
    for i in range(size):
        flat[i] += h4[i]


@njit(fastmath=True)
def solve(d, x, y, z, f, u, r, data, exact, V, AV, tol, most, work, keep, Z, R, T):
    """CG from the guess u, whose residual is r. With keep, the scaled directions of the Lanczos process go to Z, R and T.

    V are patterns to solve exactly in every step, and exact are the same ones in float64.
    """
    h, p, q, h4 = work
    before = np.zeros_like(r) if data[7] > 1 else r
    whole, size, k = np.sqrt(dot(f, f)), np.sqrt(dot(r, r)), 0
    while size > tol * whole and k < most:
        if exact.shape[0]:  # The correction below expects that the patterns' share of the error is gone.
            u += np.dot(np.dot(exact, r.reshape(r.size)), exact).reshape(u.shape)
            residual(d, x, y, z, f, u, r)
        first, rz, alpha = True, 0.0, 1.0
        while size > 0.99 * tol * whole and k < most:
            condition(data, r, h)
            if V.shape[0]:
                correct(V, AV, r, h, h4)
            old, rz = rz, dot(r, h)
            beta = 0.0 if first else rz / old
            if data[7] > 1:  # The conditioner changes from step to step, so beta needs the last residual.
                if not first:
                    beta -= dot(before, h) / old
                before[:] = r
            if keep and k < Z.shape[0]:
                s = 1 / np.sqrt(rz)
                Z[k] = s * h.reshape(h.size)
                R[k] = s * r.reshape(r.size)
                T[k, k] = beta / alpha
                if not first:
                    T[k, k - 1] = T[k - 1, k] = -np.sqrt(beta) / alpha
            first = False
            alpha = rz / advance(d, x, y, z, h, beta, p, q)
            if keep and k < Z.shape[0]:
                T[k, k] += 1 / alpha
            size = np.sqrt(update(alpha, p, q, u, r))
            k += 1
        residual(d, x, y, z, f, u, r)
        size = np.sqrt(dot(r, r))
    return k, size / whole


@njit(fastmath=True)
def coarse_lanczos(levels, inverse, C, cycles, twice_from, f, Z, T):
    """CG on the second grid with its own cycle as the conditioner, only to collect the directions of the Lanczos process."""
    work = levels[1][7]
    r, p, q, zero = f.copy(), np.zeros_like(f), np.zeros_like(f), np.zeros_like(f)
    rz, alpha, start = 0.0, 1.0, dot(f, f)
    for k in range(Z.shape[0]):
        work[:] = r
        coarse_cycle(levels, inverse, cycles, twice_from)
        h = levels[1][8]
        old, rz = rz, dot(r, h)
        beta = rz / old if k else 0.0
        Z[k] = h.reshape(h.size) / np.sqrt(rz)
        T[k, k] = beta / alpha
        if k:
            T[k, k - 1] = T[k - 1, k] = -np.sqrt(beta) / alpha
        p[:] = h + beta * p
        coarse_residual(C, zero, p, q)
        alpha = -rz / dot(p, q)
        T[k, k] += 1 / alpha
        r += alpha * q
        if dot(r, r) < 1e-20 * start:
            return k + 1
    return Z.shape[0]


def slow_coarse(Z, T, count: int, product):
    """The slowest patterns in the span of the collected directions Z, orthonormal in the energy. Returns V, A V and the values."""
    values, S = np.linalg.eigh(T)
    V = S[:, :count].T @ Z
    return *orthonormal(V, np.stack([product(v) for v in V])), values[:count]


def orthonormal(V, AV):
    """The same span with V'A V = 1. Directions that are nearly copies of others are dropped."""
    size = 1 / np.sqrt((V * AV).sum(1))
    values, S = np.linalg.eigh(size[:, None] * (V @ AV.T) * size)
    keep = values > 1e-6 * values[-1]
    S = (S[:, keep] / np.sqrt(values[keep])).T * size
    return S @ V, S @ AV


def slowest(Z, R, T, count: int, product, old=None):
    """The patterns that the conditioner reduces least, orthonormal in the energy. old holds earlier (V, AV, MV) to combine with.

    The pairs solve A v = value M^-1 v in the span of the collected directions. Returns V, A V, M^-1 V and the values.
    """
    values, S = np.linalg.eigh(T)
    S = S[:, :count].T
    V, MV = S @ Z, S @ R
    AV = np.stack([product(v) for v in V])
    if old is not None:
        V, AV, MV = (np.concatenate(pair) for pair in zip(old, (V, AV, MV)))
    G, H = V @ AV.T, V @ MV.T
    # Directions that are nearly copies of others are dropped.
    size, Q = np.linalg.eigh(0.5 * (H + H.T))
    Q = Q[:, size > 1e-6 * size[-1]] / np.sqrt(size[size > 1e-6 * size[-1]])
    values, S = np.linalg.eigh(Q.T @ (0.5 * (G + G.T)) @ Q)
    S = ((Q @ S[:, :count]) / np.sqrt(values[:count])).T
    return S @ V, S @ AV, S @ MV, values[:count]


class Setup:
    """The conditioner of one matrix, and what is learned about it during the time steps."""

    def __init__(self, p, options: Options, choose=None, patterns=None, blocks=None, passes=None):
        """choose is as in setup3.grids. patterns(levels, C) may return ready patterns of the second grid, as V and A V.
        blocks(C) may return ready local patterns, as in composite.local3.
        passes() may return the relaxations of the finest grid, one field over the inner cells for each pass."""
        begin = time.perf_counter()
        o = self.options = options
        kind = np.float32 if o.single else np.float64
        levels, inverse, C = grids(p.d, p.x, p.y, p.z, o.relax, choose, kind)
        self.values = None
        V = AV = np.zeros((0, 1))
        if patterns:
            V, AV = patterns(levels, C)
        elif o.coarse_patterns:
            Z = np.zeros((o.dig, C[..., 0].size))
            T, f = np.zeros((o.dig, o.dig)), np.zeros(C.shape[:3])
            f[1:-1, 1:-1, 1:-1] = np.random.default_rng(0).standard_normal(tuple(n - 2 for n in f.shape))
            count = coarse_lanczos(levels, inverse, C, o.cycles, o.twice_from, f, Z, T)
            V, AV, self.values = slow_coarse(Z[:count], T[:count, :count], o.coarse_patterns, lambda v: coarse_product(C, v))
        B, corner, exact = np.zeros((0, 1, 1)), np.zeros((0, 8), np.int64), np.zeros((0, 0))
        if blocks or o.local:
            inner = C[1:-1, 1:-1, 1:-1]
            B = blocks(C) if blocks else localise(V.reshape(-1, *C.shape[:3])[:, 1:-1, 1:-1, 1:-1], inner[..., 13], o.local)
            V = AV = np.zeros((0, 1))
            corner = nodes(len(inner) // 8)
            exact = exact_inverse(assemble(C, B, corner, (corner.max() + 1) * B.shape[2] // 8))
        other = hierarchy(C, o.follow, drop=o.drop, kind=kind) if o.follow else (fill([], kind), 0, np.zeros((0, 0), kind))
        local = B.astype(kind), corner, exact.astype(kind)
        self.data = (levels, inverse, o.cycles, o.twice_from, o.fine, V.astype(kind), AV.astype(kind), o.inner, local, other,
                     self.relaxations(levels[0][5], passes() if passes else None))
        self.time = time.perf_counter() - begin

    def relaxations(self, w, fields):
        """One array of relaxation / diagonal for each smoothing pass."""
        o = self.options
        if fields is None and not o.swing:
            return np.stack([w] * o.fine)
        out = np.zeros((o.fine, *w.shape), w.dtype)
        if fields is not None:
            for k, field in enumerate(fields):
                np.multiply(w[1:-1, 1:-1, 1:-1], field, out[k, 1:-1, 1:-1, 1:-1])
        else:
            color(w, np.array(o.swing, w.dtype).reshape(o.fine, 2), out)
        return out


@jit
def color(w, swing, out):
    """out[k] = w times the factor of pass k and of the colour of the cell. The colour that is smoothed first comes first."""
    for k in range(len(swing)):
        for a in range(1, w.shape[0] - 1):
            for b in range(1, w.shape[0] - 1):
                for c in range(1, w.shape[0] - 1):
                    out[k, a, b, c] = w[a, b, c] * swing[k, (a + b + c + 1) % 2]


def coarse_product(C, v):
    u, out = v.reshape(C.shape[:3]), np.zeros(C.shape[:3])
    coarse_residual(C, np.zeros_like(u), u, out)
    return -out.ravel()


@dataclass
class Record:
    setup: float  # ms
    times: np.ndarray  # ms per step
    counts: np.ndarray
    residuals: np.ndarray
    last: np.ndarray

    def total(self, steps: int) -> float:
        """The set-up and the first steps. Later steps than were run cost as much as the last half of them on average."""
        ran = len(self.times)
        return self.setup + self.times[:steps].sum() + max(steps - ran, 0) * self.times[ran // 2:].mean()


@jit
def add_spot(e, f):
    n = f.shape[0] - 2
    for i in range(n):
        for j in range(n):
            a = e[0, i] * e[1, j]
            for k in range(n):
                f[i + 1, j + 1, k + 1] += a * e[2, k]


@jit
def begin_step(a, b, c, constant, first, second, third, f, u):
    """f = c + constant and the guess u = first a + second b + third c, from the solutions a, b and c of the last steps."""
    n = f.shape[0]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                f[i, j, k] = c[i, j, k] + constant[i, j, k]
                u[i, j, k] = first * a[i, j, k] + second * b[i, j, k] + third * c[i, j, k]


def simulate(p, setup: Setup, spots, steps: int, tol: float = 1e-8, most: int = 500, loads=None, keep=None) -> Record:
    """spots is from problems3.moving_spot. loads(t) may add another heat field. The side temperatures are constant.
    keep(f, u) sees the right-hand side and the guess of every step."""
    o, shape = setup.options, p.d.shape
    big = p.d.size
    past = [p.start.copy() for _ in range(3)]
    r, r0, f, u = (np.zeros(shape) for _ in range(4))
    work = (np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(big, np.float32))
    H = np.zeros((o.history, big))  # Corrections, orthonormal in the energy.
    held, oldest = 0, 0
    V = AV = np.zeros((0, 1), np.float32)
    found, exact = None, np.zeros((0, 1))
    room = 40 if o.patterns else 1
    Z, R = (np.zeros((room, big if o.patterns else 1)) for _ in range(2))
    times, counts, residuals = np.zeros(steps), np.zeros(steps, np.int64), np.zeros(steps)
    constant = p.loads[0]
    fine = p.d, p.x, p.y, p.z

    def product(v):
        residual(*fine, np.zeros(shape), v.reshape(shape), work[0])
        return -work[0].ravel()
    for t in range(steps):
        begin = time.perf_counter()
        begin_step(*past, constant, *((1.0, -3.0, 3.0) if t > 1 else (0.0, -1.0, 2.0)), f, u)
        if spots is not None:
            add_spot(spots[t], f)
        if loads is not None:
            f += loads(t)
        start = u.copy() if o.history else u
        if keep:
            keep(f, u)
        residual(*fine, f, u, r)
        if held:
            u += ((H[:held] @ r.ravel()) @ H[:held]).reshape(shape)
            residual(*fine, f, u, r)
        if o.history:
            r0[:] = r
            start = u.copy()
        T, learns = np.zeros((room, room)), o.patterns > 0 and t < o.learn
        counts[t], residuals[t] = solve(*fine, f, u, r, setup.data, exact, V, AV, tol, most, work, learns, Z, R, T)
        if learns and counts[t] > 1:
            k = min(counts[t], room)
            W, AW, MW, _ = slowest(Z[:k], R[:k], T[:k, :k], o.patterns, product, found)
            found, exact = (W, AW, MW), W
            V, AV = W.astype(np.float32), AW.astype(np.float32)
        if o.history and counts[t] > 1:
            e, b = (u - start).ravel(), (r0 - r).ravel()
            if held:
                c = H[:held] @ b
                e -= c @ H[:held]
                size = e @ b - c @ c
            else:
                size = e @ b
            if size > 0:
                H[oldest] = e / np.sqrt(size)
                oldest, held = (oldest + 1) % o.history, min(held + 1, o.history)
        past, u = [past[1], past[2], u], past[0]  # The oldest solution makes room for the next one.
        times[t] = 1e3 * (time.perf_counter() - begin)
    return Record(1e3 * setup.time, times, counts, residuals, past[2])
