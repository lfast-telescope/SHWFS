"""Synthetic SHWFS frames from a known wavefront, for tests and stress tests.

Defaults follow camera-control/pupil_sim.py, which was matched to the
2026-11-09 on-sky frames: 2048x2048 Mono8, ~54.5 px pitch, 0.6 deg lattice
rotation, pupil 23 lenslets across with a ~7-lenslet central obscuration,
spots with sigma 1.8 px peaking near 120 counts on a background of ~2.

Each spot moves by the wavefront gradient averaged over the *illuminated* part
of its lenslet, sampled more finely (8x8) than the reconstructor's model (6x6),
so the tests are not an inverse crime. Spot flux follows the illuminated
fraction (central obscuration, edge, optional spider vanes).
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ARCSEC, OpticsConfig
from .zernike import zernike_gradient_xy


@dataclass
class SimSensor:
    size: int = 2048
    pitch_px: float = 300.0 / 5.5
    rotation_deg: float = 0.6
    lattice_offset_px: tuple = (0.37, -0.21)       # lattice node nearest the centre, relative to the frame centre
    pupil_radius_lenslets: float = 11.5
    obscuration_ratio: float = 0.30
    pupil_offset_lenslets: tuple = (0.23, -0.12)   # pupil centre relative to that lattice node
    spider_vanes: int = 0
    spider_width_lenslets: float = 0.21           # 0.25" vanes on a 30.4 mm lenslet footprint
    spider_angle_deg: float = 45.0
    spot_sigma_px: float = 1.8
    peak: float = 120.0                             # counts at the centre of a fully lit spot
    background: float = 2.0
    read_noise: float = 1.0
    gain_e_per_count: float = 2.0                   # sets photon noise
    bit_depth: int | None = 8                       # None: float output, no quantisation or clipping
    scale_error: float = 0.0                        # fractional change of the lattice pitch
    optics: OpticsConfig = field(default_factory=OpticsConfig)

    def lattice(self):
        r = math.radians(self.rotation_deg)
        p = self.pitch_px * (1 + self.scale_error)
        a1 = p * np.array([math.cos(r), math.sin(r)])
        a2 = p * np.array([-math.sin(r), math.cos(r)])
        origin = np.array([self.size / 2, self.size / 2]) + np.asarray(self.lattice_offset_px)
        n = int(math.ceil(self.pupil_radius_lenslets + 2))
        m, k = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
        mn = np.column_stack([m.ravel(), k.ravel()]).astype(float)
        return origin, a1, a2, mn


def _illumination(px, py, eps, vanes, width, angle_deg):
    r = np.hypot(px, py)
    lit = (r <= 1.0) & (r >= eps)
    if vanes:
        for k in range(vanes // 2 if vanes % 2 == 0 else vanes):
            a = math.radians(angle_deg) + k * math.pi / (vanes // 2 if vanes % 2 == 0 else vanes)
            dist = np.abs(-math.sin(a) * px + math.cos(a) * py)
            lit &= dist >= width / 2
    return lit


def displacements(sensor: SimSensor, coeffs_nm: dict, tilt_arcsec=(0.0, 0.0), pupil_shift=(0.0, 0.0),
                  samples: int = 8):
    """Per-lenslet (d1, d2) spot shift along the lattice axes, px, and illuminated fraction."""
    _, _, _, mn = sensor.lattice()
    R = sensor.pupil_radius_lenslets
    off = np.asarray(sensor.pupil_offset_lenslets) + np.asarray(pupil_shift)
    t = (np.arange(samples) + 0.5) / samples - 0.5
    su, sv = np.meshgrid(t, t)
    px = ((mn[:, 0:1] - off[0]) + su.ravel()[None, :]) / R
    py = ((mn[:, 1:2] - off[1]) + sv.ravel()[None, :]) / R
    lit = _illumination(px, py, sensor.obscuration_ratio, sensor.spider_vanes,
                        sensor.spider_width_lenslets / R, sensor.spider_angle_deg)
    frac = lit.mean(axis=1)
    gx = np.zeros_like(px)
    gy = np.zeros_like(py)
    for j, a in coeffs_nm.items():
        zx, zy = zernike_gradient_xy(int(j), px, py)
        gx += a * 1e-9 * zx
        gy += a * 1e-9 * zy
    w = np.where(lit, 1.0, 0.0)
    n = np.maximum(w.sum(axis=1), 1)
    to_px = 1.0 / (sensor.optics.pupil_radius_m * sensor.optics.spot_shift_rad_per_px)
    d1 = (gx * w).sum(axis=1) / n * to_px + tilt_arcsec[0] * ARCSEC / sensor.optics.spot_shift_rad_per_px
    d2 = (gy * w).sum(axis=1) / n * to_px + tilt_arcsec[1] * ARCSEC / sensor.optics.spot_shift_rad_per_px
    return d1, d2, frac


def render(sensor: SimSensor, coeffs_nm: dict | None = None, rng=None, tilt_arcsec=(0.0, 0.0),
           pupil_shift=(0.0, 0.0), transparency: float = 1.0, hot_pixels: int = 0,
           gradient: float = 0.0, patch: float = 0.0) -> np.ndarray:
    """One frame. ``gradient``: background counts added across the frame; ``patch``: counts of a
    diffuse rectangular glow (like the scattered light in the 2026-11-09 frames)."""
    rng = np.random.default_rng() if rng is None else rng
    origin, a1, a2, mn = sensor.lattice()
    d1, d2, frac = displacements(sensor, coeffs_nm or {}, tilt_arcsec, pupil_shift)
    e1, e2 = a1 / np.linalg.norm(a1), a2 / np.linalg.norm(a2)
    pos = origin + mn[:, :1] * a1 + mn[:, 1:2] * a2 + d1[:, None] * e1 + d2[:, None] * e2
    s = sensor.size
    img = np.full((s, s), sensor.background, dtype=np.float64)
    if gradient:
        img += gradient * np.linspace(0, 1, s)[None, :]
    if patch:
        img[s // 3: s // 3 + 150, s // 2: s // 2 + 420] += patch
    half = int(math.ceil(5 * sensor.spot_sigma_px))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    for (x, y), f in zip(pos, frac):
        if f <= 0:
            continue
        ix, iy = int(round(x)), int(round(y))
        if ix - half < 0 or iy - half < 0 or ix + half >= s or iy + half >= s:
            continue
        g = sensor.peak * f * transparency * np.exp(-((xx + ix - x) ** 2 + (yy + iy - y) ** 2)
                                                    / (2 * sensor.spot_sigma_px ** 2))
        img[iy - half:iy + half + 1, ix - half:ix + half + 1] += g
    electrons = rng.poisson(np.clip(img, 0, None) * sensor.gain_e_per_count)
    img = electrons / sensor.gain_e_per_count + rng.normal(0.0, sensor.read_noise, img.shape)
    if hot_pixels:
        img[rng.integers(0, s, hot_pixels), rng.integers(0, s, hot_pixels)] = 255.0
    if sensor.bit_depth is None:
        return img.astype(np.float32)
    top = 2 ** sensor.bit_depth - 1
    return np.clip(np.rint(img), 0, top).astype(np.uint8 if sensor.bit_depth <= 8 else np.uint16)


def series(sensor: SimSensor, coeffs_nm: dict | None, n: int, rng=None, seeing_tilt_arcsec: float = 0.0,
           seeing_nm: float = 0.0, seeing_modes=range(4, 16), **kw):
    """n frames with independent seeing: random tip/tilt (rms per axis) and random low-order modes."""
    rng = np.random.default_rng() if rng is None else rng
    out = []
    for _ in range(n):
        c = dict(coeffs_nm or {})
        if seeing_nm:
            for j in seeing_modes:
                c[j] = c.get(j, 0.0) + rng.normal(0.0, seeing_nm)
        tilt = tuple(rng.normal(0.0, seeing_tilt_arcsec, 2)) if seeing_tilt_arcsec else (0.0, 0.0)
        out.append(render(sensor, c, rng, tilt_arcsec=tilt, **kw))
    return out


def write_series(directory, frames, object_name: str = "sim", truth: dict | None = None,
                 pixel_um: float = 5.5, exptime_ms: float = 20.0) -> list[Path]:
    """Write frames like camera-control's wfs_capture: <dir>/<HHMMSS.ffffff>_<object>.fits."""
    from astropy.io import fits
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    t = _dt.datetime.now(_dt.timezone.utc)
    for i, f in enumerate(frames):
        ti = t + _dt.timedelta(seconds=i * exptime_ms / 1000)
        h = fits.Header()
        h["XSIZE"] = (pixel_um, "pixel width in microns")
        h["YSIZE"] = (pixel_um, "pixel height in microns")
        h["DATE-OBS"] = ti.isoformat()
        h["OBJECT"] = object_name
        h["EXPTIME"] = (exptime_ms, "Exptime in milli-seconds")
        h["SIMULATD"] = (True, "lfast_shwfs.sim synthetic frame")
        for j, a in (truth or {}).items():
            h[f"SIMZ{int(j):03d}"] = (float(a), f"true Noll {int(j)} coefficient, nm wavefront")
        p = d / f"{ti.strftime('%H%M%S.%f')}_{object_name}.fits"
        fits.PrimaryHDU(np.asarray(f), header=h).writeto(p, overwrite=True)
        paths.append(p)
    return paths
