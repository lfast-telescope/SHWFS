"""Lenslet lattice: spot finding and lattice fitting.

``find_spots`` and the affine part of ``fit_lattice`` follow
camera-control/pupil_analysis.py (2026-11), which was tested on the 2026-11-09
on-sky frames; they are reproduced here so the library has no dependency on the
capture scripts.

The *kind* of fit matters for what the sensor can measure. A lattice fitted to
spots absorbs any wavefront term whose spot displacements look like a lattice
change: an origin shift is tip/tilt, a uniform scale is defocus, and anisotropic
scale or shear is astigmatism. ``refit`` therefore offers:

- ``affine``     origin + two free vectors (absorbs tip/tilt, defocus, astigmatism)
- ``similarity`` origin + rotation + one scale (absorbs tip/tilt, defocus)
- ``rigid``      origin + rotation, pitch fixed (absorbs tip/tilt only)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


def find_spots(img, pitch_guess: float = 54.5, nsigma: float = 8.0, min_fraction: float = 0.08):
    """Spot positions (N, 2: x, y) and peak heights in a background-subtracted SHWFS image."""
    img = np.asarray(img, dtype=np.float32)
    smooth = ndimage.gaussian_filter(img, 2.0)
    noise = 1.4826 * np.median(np.abs(smooth - np.median(smooth))) + 1e-6
    size = max(3, int(pitch_guess * 0.6) | 1)
    peaks = smooth == ndimage.maximum_filter(smooth, size=size)
    top = np.percentile(smooth[peaks], 99) if peaks.any() else 0.0
    peaks &= smooth > max(np.median(smooth) + nsigma * noise, min_fraction * top)
    ys, xs = np.nonzero(peaks)
    half = max(2, int(pitch_guess / 4))
    h, w = img.shape
    pos, heights = [], []
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(y - half, 0), min(y + half + 1, h), max(x - half, 0), min(x + half + 1, w)
        box = np.clip(img[y0:y1, x0:x1], 0, None)
        tot = box.sum()
        if tot <= 0:
            continue
        pos.append(((box.sum(axis=0) * np.arange(x0, x1)).sum() / tot,
                    (box.sum(axis=1) * np.arange(y0, y1)).sum() / tot))
        heights.append(smooth[y, x])
    return np.array(pos, dtype=float).reshape(-1, 2), np.array(heights, dtype=float)


@dataclass
class Lattice:
    origin: np.ndarray          # (2,) x, y of lenslet (0, 0), px
    a1: np.ndarray              # (2,) lattice vector along index m, px
    a2: np.ndarray              # (2,) lattice vector along index n, px
    rms: float = 0.0            # rms of fitted spots about the lattice, px
    kind: str = "affine"
    extra: dict = field(default_factory=dict)

    @property
    def basis(self) -> np.ndarray:
        return np.column_stack([self.a1, self.a2])

    @property
    def pitch(self) -> float:
        return float(math.sqrt(abs(np.linalg.det(self.basis))))

    @property
    def rotation_deg(self) -> float:
        return float(math.degrees(math.atan2(self.a1[1], self.a1[0])))

    def nodes(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=float)
        return self.origin + idx[:, :1] * self.a1 + idx[:, 1:2] * self.a2

    def index_of(self, xy) -> np.ndarray:
        """Fractional lattice coordinates (m, n) of pixel positions."""
        return np.linalg.solve(self.basis, (np.asarray(xy, dtype=float) - self.origin).T).T

    def to_dict(self) -> dict:
        return {"origin": self.origin.tolist(), "a1": self.a1.tolist(), "a2": self.a2.tolist(),
                "pitch_px": self.pitch, "rotation_deg": self.rotation_deg, "rms_px": self.rms, "kind": self.kind}

    @classmethod
    def from_dict(cls, d: dict) -> "Lattice":
        return cls(np.array(d["origin"], float), np.array(d["a1"], float), np.array(d["a2"], float),
                   float(d.get("rms_px", 0.0)), d.get("kind", "affine"))


def fit_lattice(spots, pitch_guess: float = 54.5) -> tuple[Lattice, np.ndarray]:
    """Affine square-lattice fit. Returns the lattice and each spot's integer (m, n)."""
    spots = np.asarray(spots, dtype=float)
    if len(spots) < 6:
        raise ValueError(f"only {len(spots)} SHWFS spots found; need at least 6 to fit the lenslet lattice")
    d = spots[:, None, :] - spots[None, :, :]
    dist = np.hypot(d[..., 0], d[..., 1])
    np.fill_diagonal(dist, np.inf)
    near = (dist > 0.6 * pitch_guess) & (dist < 1.4 * pitch_guess)
    vecs = d[near]
    if len(vecs) < 4:
        raise ValueError(f"SHWFS spots are not on a lattice near the expected pitch ({pitch_guess:.1f} px)")
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    theta = np.angle(np.mean(np.exp(4j * ang))) / 4          # square lattice: angles repeat every 90 deg
    pitch = float(np.median(np.hypot(vecs[:, 0], vecs[:, 1])))
    a1 = pitch * np.array([math.cos(theta), math.sin(theta)])
    a2 = pitch * np.array([-math.sin(theta), math.cos(theta)])
    centre = np.median(spots, axis=0)
    origin = spots[np.argmin(np.hypot(*(spots - centre).T))]
    use = np.ones(len(spots), bool)
    for _ in range(3):
        mn = np.rint(np.linalg.solve(np.column_stack([a1, a2]), (spots - origin).T).T).astype(int)
        keys, inverse, counts = np.unique(mn, axis=0, return_inverse=True, return_counts=True)
        use = counts[inverse.ravel()] == 1                 # a site claimed by two spots is left out of the fit
        A = np.column_stack([np.ones(use.sum()), mn[use, 0], mn[use, 1]])
        sol, *_ = np.linalg.lstsq(A, spots[use], rcond=None)
        origin, a1, a2 = sol[0], sol[1], sol[2]
    resid = spots[use] - (origin + mn[use, :1] * a1 + mn[use, 1:2] * a2)
    rms = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1))))
    return Lattice(origin, a1, a2, rms, "affine"), mn


def refit(spots, mn, kind: str, pitch_px: float | None = None, weights=None) -> Lattice:
    """Refit a lattice of the given kind to spots with known integer indices."""
    spots = np.asarray(spots, float)
    mn = np.asarray(mn, float)
    w = np.ones(len(spots)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)[:, None]
    if kind == "affine":
        A = np.column_stack([np.ones(len(mn)), mn[:, 0], mn[:, 1]])
        sol, *_ = np.linalg.lstsq(A * sw, spots * sw, rcond=None)
        lat = Lattice(sol[0], sol[1], sol[2], kind="affine")
    elif kind in ("similarity", "rigid"):
        # x = ox + c m - s n ;  y = oy + s m + c n   (c = p cos t, s = p sin t)
        m, n = mn[:, 0], mn[:, 1]
        one, zero = np.ones_like(m), np.zeros_like(m)
        A = np.vstack([np.column_stack([one, zero, m, -n]), np.column_stack([zero, one, n, m])])
        b = np.concatenate([spots[:, 0], spots[:, 1]])
        ww = np.concatenate([w, w])
        sol, *_ = np.linalg.lstsq(A * np.sqrt(ww)[:, None], b * np.sqrt(ww), rcond=None)
        ox, oy, c, s = sol
        if kind == "rigid":
            if pitch_px is None:
                raise ValueError("a rigid lattice needs pitch_px")
            scale = pitch_px / math.hypot(c, s)
            c, s = c * scale, s * scale
            r = spots - (np.column_stack([c * m - s * n, s * m + c * n]))
            ox, oy = np.average(r, axis=0, weights=w)
        lat = Lattice(np.array([ox, oy]), np.array([c, s]), np.array([-s, c]), kind=kind)
    else:
        raise ValueError(f"unknown lattice kind {kind!r}")
    resid = spots - lat.nodes(mn)
    lat.rms = float(np.sqrt(np.average(np.sum(resid ** 2, axis=1), weights=w)))
    return lat
