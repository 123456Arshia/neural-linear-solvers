"""A few local patterns around each node of a very coarse lattice, solved exactly inside the conditioner of composite.solver3.

The second grid (32 x 32 x 32 for a problem of 64) is cut into blocks of 8 x 8 x 8 cells. The corners of the blocks are
125 nodes. Every node has m patterns that live on the up to eight blocks around it, so a cell takes part in 8 m patterns.
P holds all patterns as columns, and E = P'CP is solved exactly. B[b, l] are the 8 m entries of cell l of block b.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.linalg.lapack import dpotrf, dpotri

from heat.fast import jit

SIDE = 8


def hats(n: int) -> np.ndarray:
    """The share of the eight corners in every cell of a block: products of straight lines. Shape (cells, 8)."""
    x = (np.arange(SIDE) + 0.5) / SIDE
    line = np.stack([1 - x, x])
    return np.stack([np.einsum("i,j,k->ijk", line[q >> 2], line[q >> 1 & 1], line[q & 1]).ravel() for q in range(8)], 1)


def nodes(blocks: int) -> np.ndarray:
    """The numbers of the eight corner nodes of every block."""
    side, a = blocks + 1, np.arange(blocks)
    first = ((a[:, None, None] * side + a[:, None]) * side + a).ravel()
    return np.stack([first + (q >> 2) * side * side + (q >> 1 & 1) * side + (q & 1) for q in range(8)], 1)


@jit
def down(B, corner, f, F):
    """F = P'f."""
    m, blocks = B.shape[2] // 8, (f.shape[0] - 2) // 8
    F[:] = 0
    for a in range(blocks):
        for b in range(blocks):
            for c in range(blocks):
                k = (a * blocks + b) * blocks + c
                part = np.zeros(8 * m, B.dtype)
                l = 0
                for i in range(8):
                    for j in range(8):
                        for h in range(8):
                            v, row = f[8 * a + i + 1, 8 * b + j + 1, 8 * c + h + 1], B[k, l]
                            for t in range(8 * m):
                                part[t] += v * row[t]
                            l += 1
                for q in range(8):
                    for t in range(m):
                        F[corner[k, q] * m + t] += part[q * m + t]


@jit
def up(B, corner, F, u):
    """u += P F."""
    m, blocks = B.shape[2] // 8, (u.shape[0] - 2) // 8
    part = np.zeros(8 * m, B.dtype)
    for a in range(blocks):
        for b in range(blocks):
            for c in range(blocks):
                k = (a * blocks + b) * blocks + c
                for q in range(8):
                    for t in range(m):
                        part[q * m + t] = F[corner[k, q] * m + t]
                l = 0
                for i in range(8):
                    for j in range(8):
                        for h in range(8):
                            row, v = B[k, l], B.dtype.type(0)
                            for t in range(8 * m):
                                v += row[t] * part[t]
                            u[8 * a + i + 1, 8 * b + j + 1, 8 * c + h + 1] += v
                            l += 1


@njit(fastmath=True)
def assemble(C, B, corner, size):
    """E = P'CP. Couplings inside a block and between two blocks are gathered first and then multiplied as whole matrices."""
    blocks, wide = (C.shape[0] - 2) // 8, B.shape[2]
    m = wide // 8
    E, inside = np.zeros((size, size)), np.zeros((512, wide))
    across, rows, count = np.zeros((27, 64, wide)), np.zeros((27, 64), np.int64), np.zeros(27, np.int64)
    for a in range(blocks):
        for b in range(blocks):
            for c in range(blocks):
                k = (a * blocks + b) * blocks + c
                count[:] = 0
                l = 0
                for i in range(8):
                    for j in range(8):
                        for h in range(8):
                            stencil, mine, out = C[8 * a + i + 1, 8 * b + j + 1, 8 * c + h + 1], B[k, l], inside[l]
                            v = stencil[13]
                            for s in range(wide):
                                out[s] = v * mine[s]
                            for t in range(27):
                                v = stencil[t]
                                if t == 13 or v == 0.0:
                                    continue
                                x, y, z = i + t // 9 - 1, j + t // 3 % 3 - 1, h + t % 3 - 1
                                if 0 <= x < 8 and 0 <= y < 8 and 0 <= z < 8:
                                    other = B[k, (x * 8 + y) * 8 + z]
                                    for s in range(wide):
                                        out[s] -= v * other[s]
                                elif t > 13:  # Each pair of blocks once. The other half is the transpose.
                                    side = 9 * (x >> 3) + 3 * (y >> 3) + (z >> 3) + 13
                                    k2 = ((a + (x >> 3)) * blocks + b + (y >> 3)) * blocks + c + (z >> 3)
                                    r = count[side]
                                    if r == 0 or rows[side, r - 1] != l:
                                        rows[side, r] = l
                                        across[side, r] = 0.0
                                        count[side] += 1
                                    else:
                                        r -= 1
                                    other, out2 = B[k2, ((x & 7) * 8 + (y & 7)) * 8 + (z & 7)], across[side, r]
                                    for s in range(wide):
                                        out2[s] -= v * other[s]
                            l += 1
                add(E, np.dot(B[k].T, inside), corner[k], corner[k], m, False)
                for side in range(27):
                    n = count[side]
                    if n:
                        k2 = ((a + side // 9 - 1) * blocks + b + side // 3 % 3 - 1) * blocks + c + side % 3 - 1
                        mine = B[k][rows[side, :n]]
                        add(E, np.dot(mine.T, across[side, :n]), corner[k], corner[k2], m, True)
    return E


@jit
def add(E, block, first, second, m, both: bool):
    for q in range(8):
        for p in range(8):
            for s in range(m):
                for t in range(m):
                    v = block[q * m + s, p * m + t]
                    E[first[q] * m + s, second[p] * m + t] += v
                    if both:
                        E[second[p] * m + t, first[q] * m + s] += v


def exact_inverse(E):
    """The inverse of E after scaling its diagonal to one. A tiny addition keeps copies and empty patterns harmless."""
    d = np.diag(E).copy()
    size = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
    scaled = E * size * size[:, None]
    scaled[np.diag_indices_from(scaled)] = 1 + 1e-8
    factor, _ = dpotrf(scaled, lower=1, overwrite_a=1)
    inverse, _ = dpotri(factor, lower=1, overwrite_c=1)
    inverse = np.tril(inverse) + np.tril(inverse, -1).T
    return inverse * size * size[:, None]


def to_blocks(v):
    """Fields on the inner cells, (count, n, n, n), as (blocks, 512, count)."""
    n = v.shape[-1] // SIDE
    v = v.reshape(-1, n, SIDE, n, SIDE, n, SIDE).transpose(1, 3, 5, 2, 4, 6, 0)
    return np.ascontiguousarray(v).reshape(n**3, SIDE**3, -1)


def localise(V, diagonal, m: int):
    """The m most important local combinations of the patterns V around every node, times the node's hat.

    V is (count, n, n, n) and orthonormal in the energy. Importance is measured with the diagonal of the matrix, so for
    each node these are the first singular vectors of the patterns on its blocks.
    """
    count, h = len(V), hats(SIDE)
    X, D, corner = to_blocks(V), to_blocks(diagonal[None]), nodes(V.shape[-1] // SIDE)
    grams = np.zeros((corner.max() + 1, count, count))
    for k, x in enumerate(X):
        for q in range(8):
            y = x * (h[:, q:q + 1] * np.sqrt(D[k]))
            grams[corner[k, q]] += y.T @ y
    S = np.linalg.eigh(grams)[1][:, :, -m:]
    B = np.stack([(X @ S[corner[:, q]]) * h[None, :, q:q + 1] for q in range(8)], 2)
    return B.reshape(len(X), SIDE**3, 8 * m)
