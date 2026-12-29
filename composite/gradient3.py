"""Exact gradients of the conditioner of composite.solver3 with respect to all of its numbers, written by hand and compiled.

    run = Gradient(problem, passes, W, relax)   the finest grid's relaxations and weights, and the coarse grids' relaxations
    out = run.apply(r)                          M r, and everything the way back needs is kept
    rbar = run.back(gbar)                       the gradient with respect to r. The gradients of the numbers are added up.
    run.finish()                                carries the gradients of the coarse matrices back to the numbers

Every step of the cycle is linear in its inputs, so the way back runs the same steps in reverse. A gradient costs about four
uses of the conditioner, which makes training possible on one CPU thread. test_gradient3 compares it with differences.
"""
from __future__ import annotations

import numpy as np

from composite.follow3 import follow, hierarchy
from composite.kernels3 import coarse_residual, first_sweeps, half_sweep, prolong, residual, restrict, sweep
from composite.setup3 import grids
from heat.fast import jit

INNER = np.s_[1:-1, 1:-1, 1:-1]


@jit
def half_sweep_back(d, x, y, z, w, fbar, ubar, old, new, gw, colour):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1 + (i + j + colour) % 2, n + 1, 2):
                v = ubar[i, j, k]
                gw[i, j, k] += v * (new[i, j, k] - old[i, j, k]) / w[i, j, k]
                t = w[i, j, k] * v
                fbar[i, j, k] += t
                ubar[i, j, k] -= d[i, j, k] * t
                ubar[i, j, k + 1] += x[i, j, k] * t
                ubar[i, j, k - 1] += x[i, j, k - 1] * t
                ubar[i, j + 1, k] += y[i, j, k] * t
                ubar[i, j - 1, k] += y[i, j - 1, k] * t
                ubar[i + 1, j, k] += z[i, j, k] * t
                ubar[i - 1, j, k] += z[i - 1, j, k] * t
    ubar[0], ubar[-1], ubar[:, 0], ubar[:, -1], ubar[:, :, 0], ubar[:, :, -1] = 0, 0, 0, 0, 0, 0


@jit
def sweep_back(C, w, fbar, ubar, old, new, gw, gC, backward):
    """The way back through kernels3.sweep. The cells are visited in the opposite order."""
    n = C.shape[0] - 2
    order = range(1, n + 1) if backward else range(n, 0, -1)
    for i in order:
        for j in order:
            for k in order:
                v = ubar[i, j, k]
                gw[i, j, k] += v * (new[i, j, k] - old[i, j, k]) / w[i, j, k]
                p = w[i, j, k] * v
                fbar[i, j, k] += p
                c, g, t = C[i, j, k], gC[i, j, k], 0
                for a in range(i - 1, i + 2):
                    for b in range(j - 1, j + 2):
                        for h in range(k - 1, k + 2):
                            if t == 13:
                                g[t] -= p * old[i, j, k]
                                ubar[i, j, k] -= c[t] * p
                            else:
                                done = (t < 13) != backward  # This neighbour was relaxed before the cell.
                                g[t] += p * (new[a, b, h] if done else old[a, b, h])
                                ubar[a, b, h] += c[t] * p
                            t += 1
    ubar[0], ubar[-1], ubar[:, 0], ubar[:, -1], ubar[:, :, 0], ubar[:, :, -1] = 0, 0, 0, 0, 0, 0


@jit
def product_back(C, rbar, u, ubar, gC):
    """The way back through r = f - C u, without the part of f."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                c, g, p, v, t = C[i, j, k], gC[i, j, k], rbar[i, j, k], ubar[i, j, k], 0
                for a in range(i - 1, i + 2):
                    for b in range(j - 1, j + 2):
                        for h in range(k - 1, k + 2):
                            if t == 13:
                                g[t] -= p * u[i, j, k]
                                v -= c[t] * p
                            else:
                                g[t] += p * u[a, b, h]
                                v += c[t] * rbar[a, b, h]
                            t += 1
                ubar[i, j, k] = v


@jit
def weights_back(W, fine, coarse, gW):
    """gW[i, q] += fine[i] * coarse[node q of cell i], for the weights that are in use."""
    n = W.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                a, b, c = (i + 1) // 2, (j + 1) // 2, (k + 1) // 2
                w, g, v = W[i, j, k], gW[i, j, k], fine[i, j, k]
                for q in range(8):
                    if w[q] != 0.0:
                        g[q] += v * coarse[a + (q >> 2), b + (q >> 1 & 1), c + (q & 1)]


@jit
def pair(g, I, J, K, t):
    """dL/dK_IJ + dL/dK_JI, where K is the coarse matrix and g the gradient of its stencils. Couplings are stored as -K."""
    a, b, c = I + t // 9 - 1, J + t // 3 % 3 - 1, K + t % 3 - 1
    m = g.shape[0] - 2
    if not (1 <= a <= m and 1 <= b <= m and 1 <= c <= m):
        return 0.0
    v = g[I, J, K, t] + g[a, b, c, 26 - t]
    return v if t == 13 else -v


@jit
def galerkin_back(d, x, y, z, C, W, g, gW, gC):
    """The way back through W'AW. A is the seven-point matrix (d, x, y, z), or the 27-point matrix C if gC is not empty."""
    n, coarse = W.shape[0] - 2, gC.shape[0] > 1
    m = n // 2
    H = np.zeros((m + 2, m + 2, m + 2, 27))
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            for K in range(1, m + 1):
                for t in range(27):
                    H[I, J, K, t] = pair(g, I, J, K, t)
    AW, left = np.zeros((4, 4, 4)), np.zeros((4, 4, 4))
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                I, J, K = (i + 1) // 2, (j + 1) // 2, (k + 1) // 2
                mine = W[i, j, k]
                AW[:] = 0.0  # Row i of A W, for the nodes from (I - 1, J - 1, K - 1) to (I + 2, J + 2, K + 2).
                for t in range(27):
                    u, v, w = t // 9 - 1, t // 3 % 3 - 1, t % 3 - 1
                    if coarse:
                        value = C[i, j, k, t] if t == 13 else -C[i, j, k, t]
                    elif t == 13:
                        value = d[i, j, k]
                    elif abs(u) + abs(v) + abs(w) != 1:
                        continue
                    else:
                        value = -(x[i, j, k + min(w, 0)] if w else y[i, j + min(v, 0), k] if v else z[i + min(u, 0), j, k])
                    if value == 0.0:
                        continue
                    a, b, c = (i + u + 1) // 2 - I + 1, (j + v + 1) // 2 - J + 1, (k + w + 1) // 2 - K + 1
                    other = W[i + u, j + v, k + w]
                    for q in range(8):
                        if other[q] != 0.0:
                            AW[a + (q >> 2), b + (q >> 1 & 1), c + (q & 1)] += value * other[q]
                if coarse:
                    left[:] = 0.0
                for q in range(8):
                    if mine[q] == 0.0:
                        continue
                    a, b, c = q >> 2, q >> 1 & 1, q & 1
                    h, total, t = H[I + a, J + b, K + c], 0.0, 0
                    for u in range(3):
                        for v in range(3):
                            for w in range(3):
                                total += h[t] * AW[a + u, b + v, c + w]
                                if coarse:
                                    left[a + u, b + v, c + w] += 0.5 * mine[q] * h[t]
                                t += 1
                    gW[i, j, k, q] += total
                if coarse:
                    for t in range(27):
                        u, v, w = t // 9 - 1, t // 3 % 3 - 1, t % 3 - 1
                        if not (1 <= i + u <= n and 1 <= j + v <= n and 1 <= k + w <= n):
                            continue
                        a, b, c = (i + u + 1) // 2 - I + 1, (j + v + 1) // 2 - J + 1, (k + w + 1) // 2 - K + 1
                        other, total = W[i + u, j + v, k + w], 0.0
                        for q in range(8):
                            if other[q] != 0.0:
                                total += other[q] * left[a + (q >> 2), b + (q >> 1 & 1), c + (q & 1)]
                        gC[i, j, k, t] += total if t == 13 else -total


class Gradient:
    """passes: one field of relaxations over the inner cells for each smoothing pass of the finest grid, or a function that
    returns them once choose has been called. choose(k, matrix, mass,
    loss, W) is as in setup3.grids and may change the weights of every grid. Its relaxations count on the coarse grids only.
    bar adds the grids of composite.follow3. The gradient takes them as given, although they follow the second grid."""

    def __init__(self, p, passes, choose=None, cycles: int = 2, twice_from: int = 2, kind=np.float32, bar: float = 0.0):
        self.levels, self.inverse, second = grids(p.d, p.x, p.y, p.z, 1.0, choose, kind)
        self.cycles, self.twice_from, self.kind, self.fine = cycles, twice_from, kind, (p.d, p.x, p.y, p.z)
        passes = passes() if callable(passes) else passes
        self.relax = [np.asarray(v, kind) for v in passes]
        self.w = [np.zeros(p.d.shape, kind) for _ in passes]
        for w, v in zip(self.w, self.relax):
            w[INNER] = v / p.d[INNER]
        zero = lambda a: np.zeros_like(a)
        self.gpasses = [zero(w) for w in self.w]  # with respect to relaxation / diagonal until finish
        self.gw, self.gW = [zero(l[5]) for l in self.levels], [zero(l[6]) for l in self.levels]
        self.gC = [zero(l[4]) for l in self.levels]
        self.tape = []
        self.other = hierarchy(second, bar, drop=0.1, kind=kind) if bar else None

    def apply(self, r):
        d, x, y, z, _, _, W, _, _, _ = self.levels[0]
        f = r.astype(self.kind)
        u, states = np.zeros_like(f), []

        def smooth(k, colour):
            old = u.copy()
            half_sweep(d, x, y, z, self.w[k], f, u, colour)
            states.append((k, colour, old, u.copy()))
        for k in range(len(self.w)):
            smooth(k, 0), smooth(k, 1)
        rest, F = np.zeros_like(f), np.zeros_like(self.levels[1][7])
        residual(d, x, y, z, f, u, rest)
        restrict(W, rest, F)
        X, below = self._second(F)
        prolong(W, X, u)
        for k in reversed(range(len(self.w))):
            smooth(k, 1), smooth(k, 0)
        self.tape.append((states, rest, X, below))
        return u.astype(r.dtype)

    def _second(self, f):
        """The second grid and everything below, as with_patterns in composite.solver3."""
        if self.other is None:
            return self._down(1, f)
        C, first, r, last = self.levels[1][4], np.zeros_like(f), np.zeros_like(f), np.zeros_like(f)
        follow(*self.other, f, first)
        coarse_residual(C, f, first, r)
        u, tape = self._down(1, r)
        middle = u.copy()
        coarse_residual(C, r, u, last)
        follow(*self.other, last, u)
        return u + first, (first, middle, tape)

    def _second_back(self, ubar, tape):
        if self.other is None:
            return self._up(1, ubar, tape)
        first, middle, tape = tape
        C, gC, lbar, start = self.levels[1][4], self.gC[1], np.zeros_like(ubar), ubar.copy()
        follow(*self.other, ubar, lbar)
        product_back(C, lbar, middle, ubar, gC)
        rbar = self._up(1, ubar, tape) + lbar
        product_back(C, rbar, first, start, gC)
        fbar = rbar.copy()
        follow(*self.other, start, fbar)
        return fbar

    def _down(self, k, f):
        if k == len(self.levels) - 1:
            u = np.zeros_like(f)
            u[INNER] = (self.inverse @ f[INNER].ravel()).reshape(u[INNER].shape)
            return u, u
        C, w, W = self.levels[k][4:7]
        u, visits = np.zeros_like(f), []
        for _ in range(self.cycles if k >= self.twice_from else 1):
            before = u.copy()
            sweep(C, w, f, u, False)
            rest, F = np.zeros_like(f), np.zeros_like(self.levels[k + 1][7])
            coarse_residual(C, f, u, rest)
            restrict(W, rest, F)
            after = u.copy()
            X, below = self._down(k + 1, F)
            prolong(W, X, u)
            middle = u.copy()
            sweep(C, w, f, u, True)
            visits.append((before, after, rest, X, below, middle, u.copy()))
        return u, visits

    def back(self, g):
        """The last use that has not been taken back yet is the one that is taken back."""
        states, rest, X, below = self.tape.pop()
        d, x, y, z, _, _, W, _, _, _ = self.levels[0]
        ubar = g.astype(self.kind)
        fbar, half = np.zeros_like(ubar), len(states) // 2

        def smooth(state):
            k, colour, old, new = state
            half_sweep_back(d, x, y, z, self.w[k], fbar, ubar, old, new, self.gpasses[k], colour)
        for state in reversed(states[half:]):
            smooth(state)
        Xbar = np.zeros_like(X)
        restrict(W, ubar, Xbar)
        weights_back(W, ubar, X, self.gW[0])
        Fbar, rbar, moved = self._second_back(Xbar, below), np.zeros_like(ubar), np.zeros_like(ubar)
        prolong(W, Fbar, rbar)
        weights_back(W, rest, Fbar, self.gW[0])
        fbar += rbar
        residual(d, x, y, z, ubar, rbar, moved)
        ubar[:] = moved
        for state in reversed(states[:half]):
            smooth(state)
        return fbar.astype(g.dtype)

    def _up(self, k, ubar, tape):
        fbar = np.zeros_like(ubar)
        if k == len(self.levels) - 1:
            fbar[INNER] = (self.inverse @ ubar[INNER].ravel()).reshape(fbar[INNER].shape)
            product_back(self.levels[k][4], fbar, tape, np.zeros_like(ubar), self.gC[k])
            return fbar
        C, w, W = self.levels[k][4:7]
        for before, after, rest, X, below, middle, last in reversed(tape):
            sweep_back(C, w, fbar, ubar, middle, last, self.gw[k], self.gC[k], True)
            Xbar = np.zeros_like(X)
            restrict(W, ubar, Xbar)
            weights_back(W, ubar, X, self.gW[k])
            Fbar, rbar = self._up(k + 1, Xbar, below), np.zeros_like(ubar)
            prolong(W, Fbar, rbar)
            weights_back(W, rest, Fbar, self.gW[k])
            fbar += rbar
            product_back(C, rbar, after, ubar, self.gC[k])
            sweep_back(C, w, fbar, ubar, before, after, self.gw[k], self.gC[k], False)
        return fbar

    def finish(self):
        """Returns the gradients (passes, [relaxations of grid k], [weights of grid k]) over the inner cells. Grid 0 has no
        relaxations of its own. The standard weights of a coarse grid are treated as given, although they follow its matrix."""
        relax = [None]
        for k in range(len(self.levels) - 1, 0, -1):
            d, x, y, z, C, w = self.levels[k][:6]
            if k < len(self.levels) - 1:
                D = C[..., 13]
                self.gC[k][INNER + (13,)] -= (self.gw[k] * w)[INNER] / D[INNER]
                relax.insert(1, (self.gw[k][INNER] / D[INNER]))
            up = self.levels[k - 1]
            galerkin_back(*(self.fine if k == 1 else up[:4]), up[4], up[6], self.gC[k], self.gW[k - 1],
                          self.gC[k - 1] if k > 1 else np.zeros((1, 1, 1, 27), self.kind))
        d = self.fine[0][INNER]
        return [g[INNER] / d for g in self.gpasses], relax, [g[INNER] for g in self.gW[:-1]]
