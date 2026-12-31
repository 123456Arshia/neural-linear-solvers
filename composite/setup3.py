"""A faster set-up of the 3D box multigrid. It gives the same grids as composite.kernels3.box_setup.

P'AP is added up edge by edge. A coupling c between cells i and j contributes c (w_i - w_j)(w_i - w_j)', where w are their
interpolation weights, and what is left of the diagonal of cell i contributes s w_i w_i'. All of this happens inside one block
of eight kept cells, so each contribution is a small 8 x 8 matrix. This is also more accurate for large jumps of the material,
because large numbers no longer cancel.
"""
from __future__ import annotations

import numpy as np

from composite.kernels3 import dense_inverse, restrict
from composite.kernels3 import interpolation as coarse_interpolation
from heat.fast import jit


SMALLEST = 4


def _edges():
    """For each cell of a block (3 bits) and each of the 13 forward neighbours: the block that holds both, and the corner bits to add."""
    table = np.zeros((8, 13, 9), np.int64)
    for cell in range(8):
        o = np.array([cell >> 2 & 1, cell >> 1 & 1, cell & 1])
        for t in range(14, 27):
            s = np.array([t // 9 - 1, t // 3 % 3 - 1, t % 3 - 1])
            base = np.where(o + s < 0, -1, 0)
            mine, other = o - 2 * base, o + s - 2 * base
            bits = lambda v: int(4 * (v[0] == 2) + 2 * (v[1] == 2) + (v[2] == 2))
            table[cell, t - 14] = (*base, bits(mine), bits(other), t, *s)
    return table


EDGES = _edges()
CORNER = np.array([[9 * ((p >> 2) - (q >> 2) + 1) + 3 * ((p >> 1 & 1) - (q >> 1 & 1) + 1) + (p & 1) - (q & 1) + 1 for p in range(8)]
                   for q in range(8)])


@jit
def fine_interpolation(x, y, z, loss, W):
    """The weights of the finest grid, where every cell has six neighbours."""
    n = loss.shape[0] - 2
    for i in range(1, n + 1, 2):
        for j in range(1, n + 1, 2):
            for k in range(1, n + 1, 2):
                W[i, j, k, 0] = 1.0
                a, b = x[i, j, k], x[i, j, k + 1]
                t = 1 / max(a + b + loss[i, j, k + 1], 1e-300)
                W[i, j, k + 1, 0], W[i, j, k + 1, 1] = a * t, b * t
                a, b = y[i, j, k], y[i, j + 1, k]
                t = 1 / max(a + b + loss[i, j + 1, k], 1e-300)
                W[i, j + 1, k, 0], W[i, j + 1, k, 2] = a * t, b * t
                a, b = z[i, j, k], z[i + 1, j, k]
                t = 1 / max(a + b + loss[i + 1, j, k], 1e-300)
                W[i + 1, j, k, 0], W[i + 1, j, k, 4] = a * t, b * t
    for i in range(1, n + 1, 2):
        for j in range(1, n + 1, 2):
            for k in range(1, n + 1, 2):
                J, K = j + 1, k + 1
                a, b, c, d = x[i, J, k], x[i, J, K], y[i, j, K], y[i, J, K]
                t = 1 / max(a + b + c + d + loss[i, J, K], 1e-300)
                w = W[i, J, K]
                w[0] = t * (a * W[i, J, k, 0] + c * W[i, j, K, 0])
                w[1] = t * (b * W[i, J, K + 1, 0] + c * W[i, j, K, 1])
                w[2] = t * (a * W[i, J, k, 2] + d * W[i, J + 1, K, 0])
                w[3] = t * (b * W[i, J, K + 1, 2] + d * W[i, J + 1, K, 1])
                I = i + 1
                a, b, c, d = x[I, j, k], x[I, j, K], z[i, j, K], z[I, j, K]
                t = 1 / max(a + b + c + d + loss[I, j, K], 1e-300)
                w = W[I, j, K]
                w[0] = t * (a * W[I, j, k, 0] + c * W[i, j, K, 0])
                w[1] = t * (b * W[I, j, K + 1, 0] + c * W[i, j, K, 1])
                w[4] = t * (a * W[I, j, k, 4] + d * W[I + 1, j, K, 0])
                w[5] = t * (b * W[I, j, K + 1, 4] + d * W[I + 1, j, K, 1])
                a, b, c, d = y[I, j, k], y[I, J, k], z[i, J, k], z[I, J, k]
                t = 1 / max(a + b + c + d + loss[I, J, k], 1e-300)
                w = W[I, J, k]
                w[0] = t * (a * W[I, j, k, 0] + c * W[i, J, k, 0])
                w[2] = t * (b * W[I, J + 1, k, 0] + c * W[i, J, k, 2])
                w[4] = t * (a * W[I, j, k, 4] + d * W[I + 1, J, k, 0])
                w[6] = t * (b * W[I, J + 1, k, 4] + d * W[I + 1, J, k, 2])
    for i in range(2, n + 1, 2):
        for j in range(2, n + 1, 2):
            for k in range(2, n + 1, 2):
                a, b, c, d, e, f = x[i, j, k - 1], x[i, j, k], y[i, j - 1, k], y[i, j, k], z[i - 1, j, k], z[i, j, k]
                t = 1 / max(a + b + c + d + e + f + loss[i, j, k], 1e-300)
                w, A, B, C, D, E, F = W[i, j, k], W[i, j, k - 1], W[i, j, k + 1], W[i, j - 1, k], W[i, j + 1, k], W[i - 1, j, k], W[i + 1, j, k]
                w[0] = t * (a * A[0] + c * C[0] + e * E[0])
                w[1] = t * (b * B[0] + c * C[1] + e * E[1])
                w[2] = t * (a * A[2] + d * D[0] + e * E[2])
                w[3] = t * (b * B[2] + d * D[1] + e * E[3])
                w[4] = t * (a * A[4] + c * C[4] + f * F[0])
                w[5] = t * (b * B[4] + c * C[5] + f * F[1])
                w[6] = t * (a * A[6] + d * D[4] + f * F[2])
                w[7] = t * (b * B[6] + d * D[5] + f * F[3])


@jit
def scatter(E, corner, I, J, K, D):
    """Add the 8 x 8 matrix of one block to the stencils of its corners."""
    for q in range(8):
        v = D[I + (q >> 2), J + (q >> 1 & 1), K + (q & 1)]
        for p in range(8):
            v[corner[q, p]] += E[q, p] if p == q else -E[q, p]


@jit
def fine_galerkin(x, y, z, rest, W, corner, D):
    """P'AP for the finest grid. rest is the heat capacity plus the losses of every cell."""
    m = (x.shape[0] - 2) // 2
    E, w = np.zeros((8, 8)), np.zeros(8)
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            for K in range(1, m + 1):
                E[:] = 0.0
                for o in range(8):
                    i, j, k = 2 * I - 1 + (o >> 2), 2 * J - 1 + (o >> 1 & 1), 2 * K - 1 + (o & 1)
                    mine = W[i, j, k]
                    s = rest[i, j, k]
                    for q in range(8):
                        v = s * mine[q]
                        for p in range(8):
                            E[q, p] += v * mine[p]
                    for axis in range(3):
                        bit = 4 >> axis
                        c = z[i, j, k] if axis == 0 else y[i, j, k] if axis == 1 else x[i, j, k]
                        if c == 0.0:
                            continue
                        other = W[i + (axis == 0), j + (axis == 1), k + (axis == 2)]
                        if o & bit:  # The neighbour lies on the far side of the block, where its own block starts.
                            for q in range(8):
                                w[q] = mine[q]
                            for q in range(8):
                                if not q & bit:
                                    w[q | bit] -= other[q]
                        else:
                            for q in range(8):
                                w[q] = mine[q] - other[q]
                        for q in range(8):
                            v = c * w[q]
                            for p in range(8):
                                E[q, p] += v * w[p]
                scatter(E, corner, I, J, K, D)


@jit
def coarse_galerkin(C, rest, W, corner, edges, D):
    """P'CP for a 27-point grid."""
    n = C.shape[0] - 2
    m = n // 2
    E, w = np.zeros((m + 2, m + 2, m + 2, 8, 8)), np.zeros(8)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                o = 4 * ((i - 1) & 1) + 2 * ((j - 1) & 1) + ((k - 1) & 1)
                I, J, K = (i + 1) // 2, (j + 1) // 2, (k + 1) // 2
                mine, s, block = W[i, j, k], rest[i, j, k], E[I, J, K]
                for q in range(8):
                    v = s * mine[q]
                    for p in range(8):
                        block[q, p] += v * mine[p]
                for e in range(13):
                    a, b, c, first, second, t, u, v0, w0 = edges[o, e]
                    value = C[i, j, k, t]
                    if value == 0.0:
                        continue
                    other = W[i + u, j + v0, k + w0]
                    w[:] = 0.0
                    for q in range(8):
                        if not q & first:
                            w[q | first] += mine[q]
                        if not q & second:
                            w[q | second] -= other[q]
                    block2 = E[I + a, J + b, K + c]
                    for q in range(8):
                        v = value * w[q]
                        for p in range(8):
                            block2[q, p] += v * w[p]
    for I in range(m + 1):
        for J in range(m + 1):
            for K in range(m + 1):
                scatter(E[I, J, K], corner, I, J, K, D)


@jit
def add_up(C, mass, loss, rest):
    """The losses as in kernels3, and what is left of the diagonal after the couplings."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                c, v = C[i, j, k], 2 * C[i, j, k, 13]
                for t in range(27):
                    v -= c[t]
                rest[i, j, k] = v
                v -= mass[i, j, k]
                loss[i, j, k] = v if v > 1e-9 * c[13] else 0.0


@jit
def fine_add_up(d, x, y, z, mass, loss, rest):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v = d[i, j, k] - x[i, j, k] - x[i, j, k - 1] - y[i, j, k] - y[i, j - 1, k] - z[i, j, k] - z[i - 1, j, k]
                rest[i, j, k] = v
                v -= mass[i, j, k]
                loss[i, j, k] = v if v > 1e-9 * d[i, j, k] else 0.0


def grids(d, x, y, z, relax: float = 1.0, choose=None, kind=np.float64):
    """The levels and the inverse of the coarsest matrix, in the layout of composite.kernels3.box_setup.

    choose(k, matrix, mass, loss, W) may change the weights W of grid k and returns its relaxations. matrix is (d, x, y, z)
    on the finest grid and the 27-point stencil elsewhere. The numbers are computed in float64 and returned as kind.
    The matrix of the second grid is also returned in float64.
    """
    inner, shape = np.s_[1:-1, 1:-1, 1:-1], d.shape
    mass, empty = np.zeros(shape), np.zeros((1, 1, 1))
    mass[inner] = 1.0
    levels, C, k = [], None, 0
    convert = lambda v: v.astype(kind, copy=False)
    while True:
        n = shape[0] - 2
        fine, stencil = (d, x, y, z) if k == 0 else (empty,) * 4, np.zeros((1, 1, 1, 27)) if k == 0 else C
        weight = np.zeros(shape)
        weight[inner] = relax / (d if k == 0 else C[..., 13])[inner]
        work = [np.zeros(shape, kind) for _ in range(3)]
        if n <= SMALLEST:
            levels.append((*map(convert, fine), convert(stencil), convert(weight), np.zeros((1, 1, 1, 8), kind), *work))
            return tuple(levels), convert(dense_inverse(C)), second
        loss, rest, W = np.zeros(shape), np.zeros(shape), np.zeros(shape + (8,))
        half = (n // 2 + 2,) * 3
        D, coarse = np.zeros(half + (27,)), np.zeros(half)
        if k == 0:
            fine_add_up(d, x, y, z, mass, loss, rest)
            fine_interpolation(x, y, z, loss, W)
        else:
            add_up(C, mass, loss, rest)
            coarse_interpolation(C, loss, W)
        if choose:
            weight[inner] *= choose(k, fine if k == 0 else C, mass, loss, W) / relax
        if k == 0:
            fine_galerkin(x, y, z, rest, W, CORNER, D)
        else:
            coarse_galerkin(C, rest, W, CORNER, EDGES, D)
        restrict(W, mass, coarse)
        levels.append((*map(convert, fine), convert(stencil), convert(weight), convert(W), *work))
        if k == 0:
            second = D
        C, mass, shape, k = D, np.maximum(coarse, 0.0), half, k + 1
