import math

import numpy as np
import pytest

from lfast_shwfs.centroid import Windows, measure_cells
from lfast_shwfs.lattice import fit_lattice, refit


def grid(pitch=54.5, rot_deg=0.6, n=8, origin=(500.0, 480.0)):
    r = math.radians(rot_deg)
    a1 = pitch * np.array([math.cos(r), math.sin(r)])
    a2 = pitch * np.array([-math.sin(r), math.cos(r)])
    m, k = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
    mn = np.column_stack([m.ravel(), k.ravel()])
    return np.asarray(origin) + mn[:, :1] * a1 + mn[:, 1:2] * a2, mn


def test_affine_fit_recovers_pitch_and_rotation():
    pts, _ = grid()
    pts = pts + np.random.default_rng(0).normal(0, 0.05, pts.shape)
    lat, mn = fit_lattice(pts)
    assert lat.pitch == pytest.approx(54.5, abs=0.01)
    assert lat.rotation_deg == pytest.approx(0.6, abs=0.01)
    assert lat.rms < 0.1


def test_what_each_zero_point_absorbs():
    pts, mn = grid()
    scaled = pts + 0.004 * (pts - pts.mean(axis=0))             # defocus-like: uniform scale
    assert refit(scaled, mn, "similarity").rms < 1e-6           # absorbed
    assert refit(scaled, mn, "rigid", pitch_px=54.5).rms > 0.5  # still visible
    sheared = pts.copy()
    sheared[:, 0] += 0.004 * (pts[:, 1] - pts[:, 1].mean())      # astigmatism-like: shear
    assert refit(sheared, mn, "affine").rms < 1e-6              # absorbed
    assert refit(sheared, mn, "similarity").rms > 0.3           # still visible


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.37, -0.21), (-1.6, 2.3), (4.0, -3.5)])
def test_subpixel_centroid(dx, dy):
    size = 54
    img = np.full((200, 200), 2.0) + np.linspace(0, 6, 200)[None, :]    # background gradient
    yy, xx = np.mgrid[0:200, 0:200]
    cx, cy = 100.0 + dx, 98.0 + dy
    img += 120 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.8 ** 2))
    w, on = Windows.around(np.array([[100.0, 98.0]]), size, 3, img.shape)
    m = measure_cells(img, w)
    assert m.x[0] == pytest.approx(cx, abs=0.02)
    assert m.y[0] == pytest.approx(cy, abs=0.02)
