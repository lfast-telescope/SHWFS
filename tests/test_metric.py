"""The demonstration metric: circular-to-annular conversion, invariance, A/A statistics."""

import numpy as np
import pytest

from lfast_shwfs.metric import (CONTROLLED_MODES, aa_summary, circular_to_annular_matrix, subspace_rms,
                                to_annular)
from lfast_shwfs.zernike import zernike_xy

EPS = 0.20


def _annulus_grid(eps=EPS, n=161):
    t = np.linspace(-1, 1, n)
    x, y = np.meshgrid(t, t)
    r = np.hypot(x, y)
    m = (r <= 1) & (r >= eps)
    return x[m], y[m]


def _fit_circular(w, x, y, n_modes=36):
    """Least-squares circular Noll coefficients (1..n_modes) of samples w over the annulus."""
    A = np.column_stack([zernike_xy(j, x, y) for j in range(1, n_modes + 1)])
    return np.linalg.lstsq(A, w, rcond=None)[0]


def _mahajan(j, x, y, e=EPS):
    """Closed forms from Mahajan (1981) for a few modes, unit RMS over the annulus."""
    r2, th = x**2 + y**2, np.arctan2(y, x)
    if j == 4:
        return np.sqrt(3) * (2 * r2 - 1 - e**2) / (1 - e**2)
    if j == 6:
        return np.sqrt(6) * r2 * np.cos(2 * th) / np.sqrt(1 + e**2 + e**4)
    if j == 11:
        return np.sqrt(5) * (6 * r2**2 - 6 * (1 + e**2) * r2 + 1 + 4 * e**2 + e**4) / (1 - e**2) ** 2
    raise KeyError(j)


@pytest.mark.parametrize("j", [4, 6, 11])
def test_pure_annular_mode_maps_to_a_unit_vector(j):
    x, y = _annulus_grid()
    c = _fit_circular(_mahajan(j, x, y), x, y)
    a = circular_to_annular_matrix(36, EPS) @ c
    expect = np.zeros(36)
    expect[j - 1] = 1.0
    np.testing.assert_allclose(a[1:], expect[1:], atol=1e-6)    # piston is free


def test_eps_zero_is_identity():
    np.testing.assert_allclose(circular_to_annular_matrix(36, 0.0), np.eye(36), atol=1e-10)


def test_conversion_preserves_the_wavefront():
    rng = np.random.default_rng(3)
    c = rng.normal(0, 100, 36)
    x, y = _annulus_grid()
    a = to_annular(range(1, 37), c)
    # rebuild through the annular modes: Z_ann = L^-1 Z_circ, so W = a . (L^-1 Z_circ)
    T = circular_to_annular_matrix(36, EPS)
    Zc = np.array([zernike_xy(j, x, y) for j in range(1, 37)])
    Za = np.linalg.solve(T.T, Zc)
    np.testing.assert_allclose(a @ Za, c @ Zc, atol=1e-8)
    # and the annular modes are orthonormal over the annulus (the grid is only approximately uniform)
    gram = Za @ Za.T / Za.shape[1]
    np.testing.assert_allclose(gram, np.eye(36), atol=0.02)


def test_controlled_rms_is_invariant_under_rotation_flip_and_sign():
    rng = np.random.default_rng(7)
    c = np.zeros(36)
    c[[j - 1 for j in CONTROLLED_MODES]] = rng.normal(0, 150, len(CONTROLLED_MODES))
    c[[6, 7, 10]] = [300.0, -200.0, 150.0]                      # coma and spherical, outside the set
    x, y = _annulus_grid()
    w = sum(c[j - 1] * zernike_xy(j, x, y) for j in range(1, 37))
    base = subspace_rms(to_annular(range(1, 37), _fit_circular(w, x, y)))
    for phi in (0.3, 1.7, np.pi):
        xr, yr = x * np.cos(phi) - y * np.sin(phi), x * np.sin(phi) + y * np.cos(phi)
        # the same wavefront seen in a rotated frame: sample it at the rotated coordinates
        wr = sum(c[j - 1] * zernike_xy(j, xr, yr) for j in range(1, 37))
        assert subspace_rms(to_annular(range(1, 37), _fit_circular(wr, x, y))) == pytest.approx(base, rel=1e-6)
    wf = sum(c[j - 1] * zernike_xy(j, -x, y) for j in range(1, 37))   # parity flip
    assert subspace_rms(to_annular(range(1, 37), _fit_circular(wf, x, y))) == pytest.approx(base, rel=1e-6)
    assert subspace_rms(to_annular(range(1, 37), _fit_circular(-w, x, y))) == pytest.approx(base, rel=1e-6)


def test_missing_piston_changes_only_annular_piston():
    rng = np.random.default_rng(11)
    c = rng.normal(0, 50, 36)
    a_with = to_annular(range(1, 37), c)
    a_without = to_annular(range(2, 37), c[1:])
    np.testing.assert_allclose(a_with[1:], a_without[1:], atol=1e-10)


def test_incomplete_radial_order_is_refused():
    with pytest.raises(ValueError):
        circular_to_annular_matrix(22, EPS)


def test_aa_summary():
    s = np.zeros((3, 36))
    s[:, 4] = [100.0, 110.0, 90.0]           # Z5
    s[:, 5] = [0.0, 0.0, 0.0]
    out = aa_summary(s)
    assert out["n"] == 3
    assert out["mode_std_nm"][0] == pytest.approx(10.0)
    assert out["rms_of_mean_nm"] == pytest.approx(100.0)
    assert out["rms_std_nm"] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        aa_summary(s[:1])


def test_matches_nenecwfs_basis_when_available():
    basis = pytest.importorskip("nenecwfs.basis")
    x, y = _annulus_grid()
    rho, th = np.hypot(x, y), np.arctan2(y, x)
    for j in (5, 6, 9, 10, 14, 15, 20, 21, 7, 8, 11, 22, 36):
        c = _fit_circular(basis.zernike_annular(j, rho, th, EPS), x, y)
        a = circular_to_annular_matrix(36, EPS) @ c
        expect = np.zeros(36)
        expect[j - 1] = 1.0
        np.testing.assert_allclose(a[1:], expect[1:], atol=1e-6, err_msg=f"Noll {j}")


def test_measure_end_to_end_on_synthetic_frames():
    from lfast_shwfs import sim
    from lfast_shwfs.calibration import Calibration
    from lfast_shwfs.metric import measure
    from lfast_shwfs.pipeline import Processor
    rng = np.random.default_rng(5)
    s = sim.SimSensor()
    proc = Processor(Calibration.from_frames(sim.series(s, {}, 3, rng)))
    rec = measure(proc, sim.series(s, {6: 200.0, 9: -120.0}, 4, rng), label="synthetic")
    assert rec["ok"]
    c = np.zeros(36)
    for j, v in rec["circular_nm"].items():
        c[j - 1] = v
    np.testing.assert_allclose(list(rec["annular_nm"].values()), circular_to_annular_matrix(36, EPS) @ c)
    # the injected modes dominate the controlled RMS (annular normalisation differs slightly from circular)
    assert rec["controlled_rms_nm"] == pytest.approx(np.hypot(200.0, 120.0), rel=0.1)


def test_saturation_of_summed_sweep_frames():
    from lfast_shwfs.io import saturation_for
    f = np.zeros((4, 4), np.uint32)
    assert saturation_for(f, {"NCOMBINE": 3, "COMBINE": "sum"}) == 765.0
    assert saturation_for(f, {"SATURATE": 4095.0, "NCOMBINE": 3}) == 4095.0
    assert saturation_for(f.astype(np.uint8), {}) == 255.0
    assert saturation_for(f, {}) is None
