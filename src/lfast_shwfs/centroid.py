"""Per-lenslet photometry and spot centroids, vectorised over all cells at once.

Each lenslet's cell is a fixed square window (pitch x pitch, whole pixels)
centred on its zero-point position. The window geometry is computed once per
calibration, so measuring a frame is one gather plus a few array reductions.

Per cell: background = median of the outer ``ring`` pixels (diffuse light under
the spots is not counted, as in camera-control's cell_photometry); centroid =
centre of gravity of (signal - cut), clipped at zero, with cut = max(3 sigma,
threshold x the cell peak). Subtracting the cut, rather than only zeroing the
pixels below it, cuts the pixel-phase bias for a sigma = 1.8 px spot from
~0.044 px to ~0.005 px (see docs/LEGACY_REVIEW.md). The 2025 code used the
single brightest pixel, which quantises positions to whole pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    x0: np.ndarray          # (K,) int, left column of each cell
    y0: np.ndarray          # (K,) int, top row of each cell
    size: int               # cell side, px
    ring: int               # background ring width, px

    @classmethod
    def around(cls, centres, size: int, ring: int, frame_shape) -> tuple["Windows", np.ndarray]:
        """Cells of side ``size`` centred on ``centres``; also returns which cells fit on the frame."""
        c = np.asarray(centres, float)
        x0 = np.rint(c[:, 0] - size / 2.0).astype(int)
        y0 = np.rint(c[:, 1] - size / 2.0).astype(int)
        h, w = frame_shape
        on = (x0 >= 0) & (y0 >= 0) & (x0 + size <= w) & (y0 + size <= h)
        return cls(x0, y0, int(size), int(ring)), on

    def subset(self, keep) -> "Windows":
        return Windows(self.x0[keep], self.y0[keep], self.size, self.ring)

    def gather(self, frame) -> np.ndarray:
        """(K, size, size) float32 stack of the cells."""
        r = np.arange(self.size)
        rows = self.y0[:, None] + r[None, :]
        cols = self.x0[:, None] + r[None, :]
        return np.asarray(frame)[rows[:, :, None], cols[:, None, :]].astype(np.float32)


@dataclass
class CellMeasurement:
    flux: np.ndarray        # (K,) background-subtracted flux
    x: np.ndarray           # (K,) centroid x, px (NaN where no signal)
    y: np.ndarray           # (K,) centroid y, px
    peak: np.ndarray        # (K,) highest raw pixel in the cell
    noise: np.ndarray       # (K,) robust sigma of the ring about its background plane
    structured: np.ndarray  # (K,) the border does not fit a plane (an edge of scattered light, a ghost)
    snr: np.ndarray         # (K,) spot peak above background / noise


def despike(cells, noise, ratio: float = 3.0) -> int:
    """Replace isolated hot pixels in place; returns how many were replaced.

    A pixel brighter than ``ratio`` x its brightest 4-neighbour (plus 5 sigma)
    cannot be part of a spot sampled at sigma >~ 1 px (the neighbours of a
    sigma = 1.8 px spot's peak are at 86% of it), so it is set to that neighbour.
    """
    nb = np.zeros_like(cells)
    nb[:, 1:, :] = cells[:, :-1, :]
    np.maximum(nb[:, :-1, :], cells[:, 1:, :], out=nb[:, :-1, :])
    np.maximum(nb[:, :, 1:], cells[:, :, :-1], out=nb[:, :, 1:])
    np.maximum(nb[:, :, :-1], cells[:, :, 1:], out=nb[:, :, :-1])
    hot = cells > ratio * np.clip(nb, 0, None) + 5 * noise[:, None, None]
    n = int(hot.sum())
    if n:
        cells[hot] = nb[hot]
    return n


def measure_cells(frame, windows: Windows, threshold: float = 0.1, despike_ratio: float | None = 3.0
                  ) -> CellMeasurement:
    cells = windows.gather(frame)
    k, s, _ = cells.shape
    r = windows.ring
    ring = np.ones((s, s), bool)
    ring[r:s - r, r:s - r] = False
    # Background: a plane through the medians of the four border strips (robust to a
    # neighbouring spot's wing, and follows a smooth gradient across the cell)
    top = np.median(cells[:, :r, :].reshape(k, -1), axis=1)
    bot = np.median(cells[:, s - r:, :].reshape(k, -1), axis=1)
    lef = np.median(cells[:, :, :r].reshape(k, -1), axis=1)
    rig = np.median(cells[:, :, s - r:].reshape(k, -1), axis=1)
    span = s - r
    gx, gy = (rig - lef) / span, (bot - top) / span
    b0 = (top + bot + lef + rig) / 4.0
    c = (s - 1) / 2.0
    ii = np.arange(s, dtype=np.float32) - c
    plane = b0[:, None, None] + gx[:, None, None] * ii[None, None, :] + gy[:, None, None] * ii[None, :, None]
    sig = cells - plane
    ring_res = sig[:, ring]
    noise = 1.4826 * np.median(np.abs(ring_res - np.median(ring_res, axis=1, keepdims=True)), axis=1)
    typical = np.median(noise) if k else 0.0
    structured = noise > 3.0 * typical + 1.0
    if despike_ratio:
        despike(sig, np.maximum(noise, 1e-3), despike_ratio)
    flux = sig.reshape(k, -1).sum(axis=1)
    smax = sig.reshape(k, -1).max(axis=1)
    cut = np.maximum(3.0 * noise, threshold * smax)
    wgt = np.clip(sig - cut[:, None, None], 0.0, None)
    tot = wgt.reshape(k, -1).sum(axis=1)
    idx = np.arange(s, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (wgt.sum(axis=1) * idx).sum(axis=1) / tot + windows.x0
        cy = (wgt.sum(axis=2) * idx).sum(axis=1) / tot + windows.y0
    bad = tot <= 0
    cx[bad] = np.nan
    cy[bad] = np.nan
    # Flux in an aperture of radius 0.2 x the cell around the spot, not the whole cell: a small
    # background error times ~2900 pixels would otherwise mimic illumination (and pupil-shift) changes
    r_ap = 0.2 * s
    ok = ~bad
    if ok.any():
        xr = (cx[ok] - windows.x0[ok])[:, None, None]
        yr = (cy[ok] - windows.y0[ok])[:, None, None]
        inside = (idx[None, None, :] - xr) ** 2 + (idx[None, :, None] - yr) ** 2 <= r_ap ** 2
        flux[ok] = (sig[ok] * inside).reshape(ok.sum(), -1).sum(axis=1)
    peak = cells.reshape(k, -1).max(axis=1)
    return CellMeasurement(flux.astype(float), cx.astype(float), cy.astype(float), peak.astype(float),
                           noise.astype(float), structured, (smax / np.maximum(noise, 0.5)).astype(float))
