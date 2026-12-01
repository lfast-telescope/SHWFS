"""Slopes to wavefront: modal (Zernike) and zonal (Southwell) least squares.

Slopes are dimensionless-free here: ``gx, gy`` are the wavefront gradient per
unit pupil radius, in metres (dW/dx_hat with x_hat = x / R_pupil). Everything
that depends only on the calibration (gradient matrices, pseudo-inverses, map
basis) is computed once and cached, so reconstructing a frame is a matrix
multiply. Pseudo-inverses are cached per set of usable lenslets, because a frame
that loses a few lenslets needs a different (but equally cheap) inverse.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .zernike import zernike_gradient_xy, zernike_xy


def annulus_mask(x, y, eps: float) -> np.ndarray:
    r = np.hypot(x, y)
    return (r <= 1.0) & (r >= eps)


class _LRU(OrderedDict):
    def __init__(self, size: int = 16):
        super().__init__()
        self.size = size

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = make()
        self[key] = val
        if len(self) > self.size:
            self.popitem(last=False)
        return val


class Reconstructor:
    """Precomputed reconstruction for one calibration.

    pupil_xy: (K, 2) lenslet centres in pupil units (radius 1), lattice axes.
    half: lenslet half-width in pupil units (0.5 / pupil radius in lenslets).
    indices: (K, 2) integer lattice indices, for the zonal neighbours.
    """

    def __init__(self, pupil_xy, half: float, eps: float, n_modes: int, indices, samples: int = 6,
                 map_grid: int = 128):
        self.pupil_xy = np.asarray(pupil_xy, float)
        self.half = float(half)
        self.eps = float(eps)
        self.modes = list(range(2, n_modes + 1))     # piston has no gradient
        self.indices = np.asarray(indices, int)
        k = len(self.pupil_xy)
        # Average each mode's gradient over the illuminated part of each lenslet: that is
        # what a centroid measures, and it matters for the partly lit lenslets at the edges.
        t = (np.arange(samples) + 0.5) / samples * 2 - 1
        su, sv = np.meshgrid(t * self.half, t * self.half)
        px = self.pupil_xy[:, 0:1] + su.ravel()[None, :]
        py = self.pupil_xy[:, 1:2] + sv.ravel()[None, :]
        w = annulus_mask(px, py, self.eps).astype(float)
        empty = w.sum(axis=1) == 0
        w[empty] = 1.0
        w /= w.sum(axis=1, keepdims=True)
        self.illumination = annulus_mask(px, py, self.eps).mean(axis=1)
        self.Gx = np.empty((k, len(self.modes)))
        self.Gy = np.empty((k, len(self.modes)))
        for c, j in enumerate(self.modes):
            gx, gy = zernike_gradient_xy(j, px, py)
            self.Gx[:, c] = (gx * w).sum(axis=1)
            self.Gy[:, c] = (gy * w).sum(axis=1)
        # Map basis on a square grid over the unit disk
        g = (np.arange(map_grid) + 0.5) / map_grid * 2 - 1
        self.grid_x, self.grid_y = np.meshgrid(g, g)
        self.grid_mask = annulus_mask(self.grid_x, self.grid_y, self.eps)
        self.grid_basis = np.stack([zernike_xy(j, self.grid_x[self.grid_mask], self.grid_y[self.grid_mask])
                                    for j in [1] + self.modes], axis=1)        # (n_pix, 1 + M)
        self._modal = _LRU()
        self._zonal = _LRU()

    # ── modal ────────────────────────────────────────────────────────────────────
    def _modal_pinv(self, valid):
        def make():
            G = np.vstack([self.Gx[valid], self.Gy[valid]])
            return np.linalg.pinv(G, rcond=1e-6)
        return self._modal.get_or(valid.tobytes(), make)

    def modal(self, gx, gy, valid) -> np.ndarray:
        """Zernike coefficients (Noll 2..n_modes), metres."""
        valid = np.asarray(valid, bool)
        P = self._modal_pinv(valid)
        return P @ np.concatenate([np.asarray(gx)[valid], np.asarray(gy)[valid]])

    def modal_slopes(self, coeffs):
        """Slopes predicted by modal coefficients (for residuals)."""
        return self.Gx @ coeffs, self.Gy @ coeffs

    # ── zonal ────────────────────────────────────────────────────────────────────
    def _zonal_pinv(self, valid):
        def make():
            idx = np.flatnonzero(valid)
            pos = {tuple(self.indices[i]): r for r, i in enumerate(idx)}
            rows, pairs = [], []
            for r, i in enumerate(idx):
                m, n = self.indices[i]
                for dm, dn, axis in ((1, 0, 0), (0, 1, 1)):
                    q = pos.get((m + dm, n + dn))
                    if q is not None:
                        rows.append((r, q))
                        pairs.append((i, idx[q], axis))
            A = np.zeros((len(rows) + 1, len(idx)))
            for e, (a, b) in enumerate(rows):
                A[e, a] = -1.0
                A[e, b] = 1.0
            A[-1, :] = 1.0                       # piston: mean phase = 0
            return np.linalg.pinv(A, rcond=1e-9), np.array(pairs, int).reshape(-1, 3), idx
        return self._zonal.get_or(valid.tobytes(), make)

    def zonal(self, gx, gy, valid) -> np.ndarray:
        """Southwell phase at each lenslet centre, metres (NaN where not usable)."""
        valid = np.asarray(valid, bool)
        P, pairs, idx = self._zonal_pinv(valid)
        g = np.stack([np.asarray(gx, float), np.asarray(gy, float)])
        step = 2 * self.half                       # one lenslet, in pupil units
        if len(pairs):
            b = step * 0.5 * (g[pairs[:, 2], pairs[:, 0]] + g[pairs[:, 2], pairs[:, 1]])
        else:
            b = np.zeros(0)
        phase = np.full(len(self.pupil_xy), np.nan)
        phase[idx] = P @ np.concatenate([b, [0.0]])
        return phase

    # ── maps and rms ─────────────────────────────────────────────────────────────
    def modal_map(self, coeffs) -> np.ndarray:
        out = np.full(self.grid_x.shape, np.nan)
        out[self.grid_mask] = self.grid_basis[:, 1:] @ coeffs
        return out

    def rms_after_removing(self, coeffs, remove_noll=(1, 2, 3)) -> float:
        """RMS over the annular pupil after a least-squares removal of the given modes."""
        w = self.grid_basis[:, 1:] @ coeffs
        cols = [0 if j == 1 else self.modes.index(j) + 1 for j in remove_noll if j == 1 or j in self.modes]
        B = self.grid_basis[:, cols]
        sol, *_ = np.linalg.lstsq(B, w, rcond=None)
        r = w - B @ sol
        return float(np.sqrt(np.mean(r ** 2)))
