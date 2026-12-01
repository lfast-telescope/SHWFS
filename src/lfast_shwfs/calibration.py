"""Calibration: everything about the sensor that is fixed between frames.

Built once from a series of frames (``Calibration.from_frames``), saved as one
self-describing ``.npz`` (arrays + a JSON metadata string; no pickle), and
loaded by every later reconstruction.

Zero point (``zero_point``) — what counts as a flat wavefront:

- ``similarity`` (default) the calibration spots fitted with origin + rotation +
  one scale, then adjusted so the calibration frames read exactly zero tip,
  tilt and defocus (Noll 2-4). Those three are relative to the calibration;
  astigmatism, coma, spherical and higher are absolute (up to lenslet-array
  errors and non-common-path aberrations).
- ``rigid``      as similarity with the pitch fixed to lenslet_pitch_um /
  pixel_um, so defocus is absolute too. A 0.1% pitch error reads as ~160 nm of
  defocus, so only use it once the pitch has been calibrated.
- ``affine``     origin + two free vectors: what the 2025 code effectively did.
  Astigmatism is absorbed as well.
- ``reference``  each lenslet's measured calibration spot. Everything is
  relative to the calibration frames (standard with a calibration source, and
  what push/pull differences need).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .centroid import Windows, measure_cells
from .config import OpticsConfig
from .lattice import Lattice, find_spots, fit_lattice, refit

SCHEMA = 1
ZERO_POINTS = ("similarity", "rigid", "affine", "reference")
# Modes that read exactly zero on the calibration frames (the rest stay absolute)
ZEROED_MODES = {"similarity": (2, 3, 4), "rigid": (2, 3), "affine": (2, 3, 4, 5, 6)}
PIXEL_CONVENTION = "raw SDK pixels, 0-based, x = column, y = row, no flip, unbinned"


def _main_component(indices, keep) -> np.ndarray:
    """keep restricted to its largest 8-connected group of lattice sites."""
    sites = {tuple(ix): i for i, ix in enumerate(indices) if keep[i]}
    best: list[int] = []
    seen: set = set()
    for start in sites:
        if start in seen:
            continue
        group, todo = [], deque([start])
        seen.add(start)
        while todo:
            m, n = todo.popleft()
            group.append(sites[(m, n)])
            for dm in (-1, 0, 1):
                for dn in (-1, 0, 1):
                    q = (m + dm, n + dn)
                    if q in sites and q not in seen:
                        seen.add(q)
                        todo.append(q)
        if len(group) > len(best):
            best = group
    out = np.zeros(len(indices), bool)
    out[best] = True
    return out


def _annulus_fraction(indices, centre, radius, eps, samples=8):
    t = (np.arange(samples) + 0.5) / samples - 0.5
    su, sv = np.meshgrid(t, t)
    px = indices[:, 0:1] + su.ravel()[None, :] - centre[0]
    py = indices[:, 1:2] + sv.ravel()[None, :] - centre[1]
    r = np.hypot(px, py)
    return ((r <= radius) & (r >= eps * radius)).mean(axis=1)


def estimate_pupil(indices, fraction, eps=None, radius=None):
    """Centre (m, n), outer radius and obscuration ratio of the lit annulus, in lenslets.

    Starts from the fraction-weighted moments of the lenslet centres (for a
    uniform annulus, area = pi R^2 (1 - eps^2) and <r^2> = R^2 (1 + eps^2) / 2),
    then fits the annulus model to every lenslet's lit fraction (robust least
    squares, so spider vanes or a clipped edge don't drag it). The moments alone
    are biased by about half a percent in radius, which is ~2% in defocus.
    """
    from scipy.optimize import least_squares
    idx = np.asarray(indices, float)
    f = np.clip(np.asarray(fraction, float), 0, 1)
    c0, r0, e0 = _moments(idx, f, eps, radius)
    free = [True, True, radius is None, eps is None]
    x0 = np.array([c0[0], c0[1], r0, e0])

    def full(x):
        p = x0.copy()
        p[np.array(free)] = x
        return p

    def resid(x):
        p = full(x)
        return _annulus_fraction(idx, p[:2], p[2], p[3]) - f

    sol = least_squares(resid, x0[np.array(free)], loss="soft_l1", f_scale=0.1, diff_step=1e-3)
    p = full(sol.x)
    return np.array(p[:2]), float(p[2]), float(np.clip(p[3], 0.0, 0.95))


def _moments(xy, f, eps=None, radius=None):
    f = np.where(f > 0.05, f, 0.0)
    centre = (xy * f[:, None]).sum(axis=0) / f.sum()
    r2 = ((xy - centre) ** 2).sum(axis=1)
    area = f.sum()
    mean_r2 = (r2 * f).sum() / area
    if radius is None and eps is None:
        R2 = mean_r2 + area / (2 * np.pi)
        e2 = max(mean_r2 - area / (2 * np.pi), 0.0) / R2
        return centre, float(np.sqrt(R2)), float(np.sqrt(e2))
    if eps is not None and radius is None:
        return centre, float(np.sqrt(area / (np.pi * (1 - eps ** 2)))), float(eps)
    if radius is not None and eps is None:
        return centre, float(radius), float(np.sqrt(max(1 - area / (np.pi * radius ** 2), 0.0)))
    return centre, float(radius), float(eps)


@dataclass
class Calibration:
    config: OpticsConfig
    lattice: Lattice                 # affine fit: geometry, windows and slope axes
    zero_point: str
    indices: np.ndarray              # (K, 2) lattice indices of the lenslets in use
    reference: np.ndarray            # (K, 2) zero-point spot positions, px
    ref_flux: np.ndarray             # (K,) calibration flux of each lenslet
    full_flux: float                 # flux of a fully lit lenslet
    window: int                      # cell side, px
    pupil_centre: np.ndarray         # (2,) lattice index coordinates
    pupil_radius: float              # lenslets
    obscuration: float               # ratio
    frame_shape: tuple
    zero_lattice: Lattice | None = None
    created_utc: str = ""
    source: list = field(default_factory=list)
    notes: str = ""
    zeroed_modes: list = field(default_factory=list)
    schema: int = SCHEMA

    # ── derived ──────────────────────────────────────────────────────────────────
    @property
    def pupil_xy(self) -> np.ndarray:
        return (self.indices - self.pupil_centre) / self.pupil_radius

    @property
    def axes(self) -> np.ndarray:
        """(2, 2) unit vectors of the lattice axes (rows), px."""
        a1 = self.lattice.a1 / np.linalg.norm(self.lattice.a1)
        a2 = self.lattice.a2 / np.linalg.norm(self.lattice.a2)
        return np.vstack([a1, a2])

    @property
    def cal_id(self) -> str:
        h = hashlib.sha1(self.reference.tobytes() + self.indices.tobytes() + self.created_utc.encode())
        return h.hexdigest()[:12]

    def windows(self) -> Windows:
        w, _ = Windows.around(self.reference, self.window, self.config.ring_px, self.frame_shape)
        return w

    def reconstructor(self):
        from .reconstruct import Reconstructor
        return Reconstructor(self.pupil_xy, 0.5 / self.pupil_radius, self.obscuration, self.config.n_modes,
                             self.indices, map_grid=self.config.map_grid)

    # ── building ─────────────────────────────────────────────────────────────────
    @classmethod
    def from_frames(cls, frames, config: OpticsConfig | None = None, zero_point: str = "similarity",
                    source=None, notes: str = "") -> "Calibration":
        if zero_point not in ZERO_POINTS:
            raise ValueError(f"zero_point must be one of {ZERO_POINTS}")
        cfg = config or OpticsConfig()
        frames = [np.asarray(f, np.float32) for f in frames]
        if not frames:
            raise ValueError("no frames to calibrate from")
        img = np.mean(frames, axis=0)
        img = img - np.median(img)
        spots, _ = find_spots(img, pitch_guess=cfg.nominal_pitch_px)
        lat, mn = fit_lattice(spots, pitch_guess=cfg.nominal_pitch_px)
        window = int(np.floor(lat.pitch))
        lo, hi = mn.min(axis=0) - 2, mn.max(axis=0) + 2
        mm, nn = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        cand = np.column_stack([mm.ravel(), nn.ravel()])
        win, on = Windows.around(lat.nodes(cand), window, cfg.ring_px, img.shape)
        cand, win = cand[on], win.subset(on)
        cells = measure_cells(img, win, cfg.centroid_threshold)
        positive = cells.flux[cells.flux > 0]
        if len(positive) < 6:
            raise ValueError("no lit lenslets found")
        full = float(np.percentile(positive, 90))
        frac = cells.flux / full
        lit = (frac >= cfg.min_lit_fraction) & np.isfinite(cells.x) & ~cells.structured
        lit = _main_component(cand, lit)
        near = _main_component(cand, frac > 0.05)
        centre, radius, eps = estimate_pupil(cand[near], frac[near], cfg.obscuration_ratio,
                                             cfg.pupil_radius_lenslets)
        use = lit
        meas = np.column_stack([cells.x[use], cells.y[use]])
        idx = cand[use]
        zero_lat = None
        if zero_point == "reference":
            ref = meas
        else:
            zero_lat = refit(meas, idx, zero_point, pitch_px=cfg.nominal_pitch_px,
                             weights=np.clip(frac[use], 0, 1))
            ref = zero_lat.nodes(idx)
        # Final cells are centred on the zero point; drop any that no longer fit on the frame
        _, on = Windows.around(ref, window, cfg.ring_px, img.shape)
        cal = cls(config=cfg, lattice=refit(meas[on], idx[on], "affine"), zero_point=zero_point,
                  indices=idx[on], reference=ref[on], ref_flux=cells.flux[use][on], full_flux=full,
                  window=window, pupil_centre=np.asarray(centre, float), pupil_radius=radius,
                  obscuration=eps, frame_shape=tuple(int(s) for s in img.shape), zero_lattice=zero_lat,
                  created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                  source=[str(s) for s in (source or [])], notes=notes)
        if zero_point in ZEROED_MODES:
            cal._zero_modes(meas[on], ZEROED_MODES[zero_point])
        return cal

    def _zero_modes(self, spots, modes):
        """Move the zero point by a pure gradient field of ``modes`` so the calibration spots read zero in them.

        A lattice fit absorbs pixel-space shift/scale/shear, not Zernike modes: coma has a mean
        gradient and spherical a radial-linear one, so without this the calibration frames would
        read non-zero tip, tilt and defocus. Adding a pure Z2/Z3/Z4 gradient field changes only those
        coefficients, so every other mode stays absolute.
        """
        recon = self.reconstructor()
        k = self.config.spot_shift_rad_per_px * self.config.pupil_radius_m
        d = spots - self.reference
        ax = self.axes
        d1, d2 = d @ ax[0], d @ ax[1]
        c = recon.modal(d1 * k, d2 * k, np.ones(len(d1), bool))
        cols = [recon.modes.index(j) for j in modes if j in recon.modes]
        sel = np.zeros_like(c)
        sel[cols] = c[cols]
        g1, g2 = recon.Gx @ sel / k, recon.Gy @ sel / k
        self.reference = self.reference + g1[:, None] * ax[0] + g2[:, None] * ax[1]
        self.zeroed_modes = list(modes)

    # ── saving ───────────────────────────────────────────────────────────────────
    def metadata(self) -> dict:
        return {
            "schema": self.schema, "kind": "lfast_shwfs.Calibration", "cal_id": self.cal_id,
            "created_utc": self.created_utc, "zero_point": self.zero_point, "window": self.window,
            "full_flux": self.full_flux, "pupil_radius_lenslets": self.pupil_radius,
            "obscuration_ratio": self.obscuration, "frame_shape": list(self.frame_shape),
            "lattice": self.lattice.to_dict(),
            "zero_lattice": self.zero_lattice.to_dict() if self.zero_lattice else None,
            "n_lenslets": int(len(self.indices)), "pixel_convention": PIXEL_CONVENTION,
            "zeroed_modes": list(self.zeroed_modes),
            "config": self.config.to_dict(), "source": self.source, "notes": self.notes,
        }

    def save(self, path) -> Path:
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        np.savez(path, meta=np.array(json.dumps(self.metadata())), indices=self.indices,
                 reference=self.reference, ref_flux=self.ref_flux, pupil_centre=self.pupil_centre)
        return path

    @classmethod
    def load(cls, path) -> "Calibration":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("schema") != SCHEMA:
                raise ValueError(f"calibration schema {meta.get('schema')} is not supported (expected {SCHEMA})")
            zl = meta.get("zero_lattice")
            return cls(config=OpticsConfig.from_dict({k: v for k, v in meta["config"].items()}),
                       lattice=Lattice.from_dict(meta["lattice"]), zero_point=meta["zero_point"],
                       indices=z["indices"], reference=z["reference"], ref_flux=z["ref_flux"],
                       full_flux=float(meta["full_flux"]), window=int(meta["window"]),
                       pupil_centre=z["pupil_centre"], pupil_radius=float(meta["pupil_radius_lenslets"]),
                       obscuration=float(meta["obscuration_ratio"]), frame_shape=tuple(meta["frame_shape"]),
                       zero_lattice=Lattice.from_dict(zl) if zl else None, created_utc=meta["created_utc"],
                       source=meta.get("source", []), notes=meta.get("notes", ""),
                       zeroed_modes=meta.get("zeroed_modes", []))
