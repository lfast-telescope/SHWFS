"""The closed-loop demonstration's wavefront metric, on neneCWFS's basis.

The 2026-12-14 demonstration (neneCWFS ``docs/provisional/P3/onsky_demo_sequence_2026-11-30.md``) judges
the loop by the SHWFS: the RMS over the controlled modes must fall by more than its A/A repeatability,
and return when the correction is removed (A/B/A). This module computes that RMS on the same basis as
neneCWFS's E1, and the repeatability statistics that set the threshold.

**Basis.** ``lfast_shwfs`` fits circular Noll Zernikes (unit RMS over the full unit disk) over the
annular pupil. E1 reports annular Noll Zernikes (Mahajan 1981: unit RMS over the annulus, here
eps = 0.20, neneCWFS ``src/nenecwfs/basis.py``). Up to Noll 36 (radial order 7, complete) both sets
span the same polynomials, so the conversion is exact. With G the Gram matrix of the circular modes
over the annulus (area-normalised) and G = L L^T its Cholesky factor in Noll order, the annular modes
are L^-1 Z_circ: Gram-Schmidt in order of n within each azimuthal family, with a positive coefficient on
the newest mode, which is Mahajan's sign (highest power positive). A wavefront c^T Z_circ is then
(L^T c)^T Z_ann, so the annular coefficients are a = L^T c. Piston, which a SHWFS cannot measure,
enters only a_1. Both use nm of wavefront (optical path), not mirror surface.

**Invariance.** The RMS over ``CONTROLLED_MODES`` does not change under a rotation or a flip of the
pupil frame, or the overall sign. The set holds both members (cos, sin) of each azimuthal order m:
a rotation mixes them as a 2-D rotation, and a flip changes the sign of one. The SHWFS frame is not yet
registered to the mirror (README), so the metric does not depend on that registration. The
individual coefficients do.

**Repeatability (A/A).** ``aa_summary`` takes repeated measurements of one mirror state and reports
the scatter of each mode and of the subspace RMS. Between two measurements, the change of the RMS
that counts as real must exceed this scatter; the preregistered criterion uses it.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .zernike import noll_to_nm, zernike_xy

#: The modes the TECs control well (interferometer-001, 2026-11-30): Noll 5, 6, 9, 10, 14, 15, 20, 21.
CONTROLLED_MODES = (5, 6, 9, 10, 14, 15, 20, 21)
#: The plan's M2 set: the controlled modes plus 27, 28, which the TECs move about 8x more weakly.
M2_MODES = CONTROLLED_MODES + (27, 28)
#: Coma, for the collimation response.
COMA_MODES = (7, 8)
#: E1's annular basis (neneCWFS ``optics.obscuration_ratio``, fixed in training by the PI).
E1_EPS = 0.20


def _complete(n_modes: int) -> None:
    n, _ = noll_to_nm(n_modes)
    if (n + 1) * (n + 2) // 2 != n_modes:
        raise ValueError(f"n_modes {n_modes} is not a complete radial order (1, 3, 6, 10, 15, 21, 28, 36, ...); "
                         "only then is the circular-to-annular conversion exact")


@lru_cache(maxsize=None)
def gram_circular(n_modes: int, eps: float) -> np.ndarray:
    """<Z_i, Z_j> of the circular Noll modes 1..n_modes, averaged over the annulus eps <= rho <= 1.

    Exact quadrature: Gauss-Legendre in u = rho^2 (the products are polynomials in u of degree
    <= n_max once rho^|m| is factored), and a uniform grid in theta (trigonometric of order <= 2 n_max)."""
    n_max, _ = noll_to_nm(n_modes)
    u, w = np.polynomial.legendre.leggauss(n_max + 4)
    u = eps**2 + (1 - eps**2) * (u + 1) / 2                 # nodes on [eps^2, 1]
    w = w / 2                                                # weights averaging over u
    n_theta = 4 * n_max + 8
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    rr, tt = np.meshgrid(np.sqrt(u), theta, indexing="ij")
    x, y = rr * np.cos(tt), rr * np.sin(tt)
    weights = (w[:, None] * np.ones(n_theta)[None, :] / n_theta).ravel()
    Z = np.array([zernike_xy(j, x, y).ravel() for j in range(1, n_modes + 1)])
    return (Z * weights) @ Z.T


@lru_cache(maxsize=None)
def circular_to_annular_matrix(n_modes: int = 36, eps: float = E1_EPS) -> np.ndarray:
    """T (n_modes x n_modes) with a = T @ c: circular Noll coefficients c (index 0 = Noll 1) to annular
    (Mahajan) coefficients a on the annulus of obscuration ``eps``. T = L^T, G = L L^T."""
    _complete(n_modes)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"eps must satisfy 0 <= eps < 1, got {eps}")
    G = gram_circular(n_modes, float(eps))
    G = np.where(np.abs(G) < 1e-12, 0.0, G)                 # quadrature round-off between families
    L = np.linalg.cholesky(G)
    T = L.T
    T.setflags(write=False)
    return T


def to_annular(noll, coeffs_nm, eps: float = E1_EPS, n_modes: int = 36) -> np.ndarray:
    """Annular coefficients (index 0 = Noll 1, length n_modes) from circular ones given by Noll index.

    ``noll``: the Noll indices of ``coeffs_nm`` (piston may be absent; it is taken as 0 and affects
    only the annular piston). Any mode missing up to ``n_modes`` is taken as 0, so pass every fitted mode.
    NaN in, NaN out."""
    c = np.zeros(n_modes)
    for j, v in zip(noll, coeffs_nm):
        if 1 <= j <= n_modes:
            c[j - 1] = v
    return circular_to_annular_matrix(n_modes, float(eps)) @ c


def subspace_rms(coeffs_by_index, modes=CONTROLLED_MODES) -> float:
    """sqrt(sum of squares) of the coefficients of ``modes`` (Noll), from an array indexed Noll - 1.
    On an orthonormal basis this is the RMS of that part of the wavefront."""
    a = np.asarray(coeffs_by_index, float)
    return float(np.sqrt(np.sum(a[[j - 1 for j in modes]] ** 2)))


#: Header cards copied into a measurement record (focus sweeps and series), when present.
RECORD_CARDS = ("DATE-OBS", "FOCOFFUM", "FOCUSUM", "TIPAS", "TILTAS", "NCOMBINE", "TOTEXP", "EXPTIME", "OBJECT")


def measure(processor, frames, headers=(), label: str = "", eps: float = E1_EPS) -> dict:
    """One measurement: the frames of one input (a series, or one summed sweep plane) reconstructed
    together, then put on the annular basis. Returns a JSON-ready record."""
    from .io import saturation_for
    frames = [np.asarray(f, np.float32) for f in frames]
    sat = saturation_for(frames[0], headers[0] if headers else None)
    r, _ = processor.process_series(frames, saturation=sat)
    a = to_annular(r.noll, r.coeffs_nm, eps=eps, n_modes=max(r.noll))
    hdr = headers[0] if headers else {}
    return {
        "label": label,
        "header": {k: hdr[k] for k in RECORD_CARDS if k in hdr},
        "n_frames": r.n_frames, "ok": r.ok, "flags": list(r.flags), "notes": list(r.notes),
        "n_lenslets_used": r.n_lenslets_used, "n_lenslets_calibrated": r.n_lenslets_calibrated,
        "fit_residual_px_rms": r.fit_residual_px_rms, "pupil_shift_lenslets": list(r.pupil_shift_lenslets),
        "saturation_level": sat,
        "circular_nm": dict(zip(r.noll, r.coeffs_nm)),
        "annular_eps": eps,
        "annular_nm": {j: float(v) for j, v in enumerate(a, start=1)},
        "controlled_rms_nm": subspace_rms(a, CONTROLLED_MODES),
        "m2_rms_nm": subspace_rms(a, M2_MODES),
        "coma_nm": [float(a[6]), float(a[7])],
    }


def aa_summary(samples, modes=CONTROLLED_MODES) -> dict:
    """Repeatability of a set of measurements of one state.

    ``samples``: (N, n_modes) annular coefficients (index Noll - 1), N >= 2.
    Returns, in nm: per mode the mean and the standard deviation (ddof 1); the subspace RMS of each
    sample, their mean and standard deviation; the subspace RMS of the mean; and the RSS of the
    per-mode standard deviations (the expected size of a difference vector between two measurements,
    divided by sqrt 2)."""
    s = np.asarray(samples, float)
    if s.ndim != 2 or s.shape[0] < 2:
        raise ValueError("aa_summary needs at least two measurements")
    idx = [j - 1 for j in modes]
    sub = s[:, idx]
    per = np.sqrt(np.sum(sub**2, axis=1))
    mean = sub.mean(axis=0)
    std = sub.std(axis=0, ddof=1)
    return {
        "n": int(s.shape[0]),
        "modes": list(modes),
        "mode_mean_nm": mean.tolist(),
        "mode_std_nm": std.tolist(),
        "rms_each_nm": per.tolist(),
        "rms_mean_nm": float(per.mean()),
        "rms_std_nm": float(per.std(ddof=1)),
        "rms_of_mean_nm": float(np.sqrt(np.sum(mean**2))),
        "rss_mode_std_nm": float(np.sqrt(np.sum(std**2))),
    }
