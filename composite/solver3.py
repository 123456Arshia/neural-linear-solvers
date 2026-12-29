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
from composite.setup3 import grids
from heat.fast import jit


@dataclass(frozen=True)
class Options:
    fine: int = 2  # smoothing passes on the finest grid, before and after the coarse grids
    relax: float = 1.0
    cycles: int = 2
    twice_from: int = 2
    single: bool = True  # conditioner in float32
    history: int = 0  # earlier corrections that the guess is projected on
    coarse_patterns: int = 0  # slow patterns of the second grid
    dig: int = 30  # CG steps on the second grid to find them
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
def coarse_solve(levels, inverse, cycles, twice_from, V, AV):
    """coarse_cycle with the patterns V removed exactly before and after. V is orthonormal in the energy of the second grid."""
    if V.shape[0] == 0:
        coarse_cycle(levels, inverse, cycles, twice_from)
        return
    f, u = levels[1][7], levels[1][8]
    size, shape = f.size, f.shape
    c = np.dot(V, f.reshape(size))
    f -= np.dot(c, AV).reshape(shape)
    coarse_cycle(levels, inverse, cycles, twice_from)
    u += np.dot(c - np.dot(AV, u.reshape(size)), V).reshape(shape)


@njit(fastmath=True)
def condition(data, r, out):
    """out = M r. Symmetric positive definite for relaxations in (0, 2)."""
    levels, inverse, cycles, twice_from, fine, V, AV = data
    d, x, y, z, _, w, W, f, u, rest = levels[0]
    f[:] = r
    first_sweeps(d, x, y, z, w, f, u)
    for _ in range(fine - 1):
        half_sweep(d, x, y, z, w, f, u, 0)
        half_sweep(d, x, y, z, w, f, u, 1)
    residual(d, x, y, z, f, u, rest)
    restrict(W, rest, levels[1][7])
    coarse_solve(levels, inverse, cycles, twice_from, V, AV)
    prolong(W, levels[1][8], u)
    for _ in range(fine):
        half_sweep(d, x, y, z, w, f, u, 1)
        half_sweep(d, x, y, z, w, f, u, 0)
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
def coarse_lanczos(levels, inverse, C, cycles, twice_from, f, Z, R, T):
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
        s = 1 / np.sqrt(rz)
        Z[k] = s * h.reshape(h.size)
        R[k] = s * r.reshape(r.size)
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

    def __init__(self, p, options: Options, choose=None, patterns=None):
        """choose is as in setup3.grids. patterns(levels, C) may return ready patterns of the second grid, as V and A V."""
        begin = time.perf_counter()
        o = self.options = options
        kind = np.float32 if o.single else np.float64
        levels, inverse, C = grids(p.d, p.x, p.y, p.z, o.relax, choose, kind)
        self.values = None
        V = AV = np.zeros((0, 1))
        if patterns:
            V, AV = patterns(levels, C)
        elif o.coarse_patterns:
            Z, R = np.zeros((2, o.dig, C[..., 0].size))
            T, f = np.zeros((o.dig, o.dig)), np.zeros(C.shape[:3])
            f[1:-1, 1:-1, 1:-1] = np.random.default_rng(0).standard_normal(tuple(n - 2 for n in f.shape))
            count = coarse_lanczos(levels, inverse, C, o.cycles, o.twice_from, f, Z, R, T)
            V, AV, _, self.values = slowest(Z[:count], R[:count], T[:count, :count], o.coarse_patterns, lambda v: coarse_product(C, v))
        self.data = (levels, inverse, o.cycles, o.twice_from, o.fine, V.astype(kind), AV.astype(kind))
        self.time = time.perf_counter() - begin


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


def simulate(p, setup: Setup, spots, steps: int, tol: float = 1e-8, most: int = 500, loads=None) -> Record:
    """spots is from problems3.moving_spot. loads(t) may add another heat field. The side temperatures are constant."""
    o, shape = setup.options, p.d.shape
    big = p.d.size
    past = [p.start.copy() for _ in range(3)]
    r, r0 = np.zeros(shape), np.zeros(shape)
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
        f = past[2] + constant
        if spots is not None:
            add_spot(spots[t], f)
        if loads is not None:
            f += loads(t)
        u = 3 * (past[2] - past[1]) + past[0] if t > 1 else 2 * past[2] - past[1]
        start = u.copy() if o.history else u
        residual(*fine, f, u, r)
        if held:
            u += ((H[:held] @ r.ravel()) @ H[:held]).reshape(shape)
            residual(*fine, f, u, r)
        if o.history:
            r0[:] = r
            start = u.copy()
        T, keep = np.zeros((room, room)), o.patterns > 0 and t < o.learn
        counts[t], residuals[t] = solve(*fine, f, u, r, setup.data, exact, V, AV, tol, most, work, keep, Z, R, T)
        if keep and counts[t] > 1:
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
        past = [past[1], past[2], u]
        times[t] = 1e3 * (time.perf_counter() - begin)
    return Record(1e3 * setup.time, times, counts, residuals, past[2])
