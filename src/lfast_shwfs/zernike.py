"""Zernike polynomials: Noll ordering, RMS-normalised over the unit disk.

Noll index j starts at 1 (piston). Mode (n, m) uses cos(m theta) for m > 0 and
sin(|m| theta) for m < 0; theta is measured from +x toward +y of the pupil frame
(see ``pupil frame`` in README). Gradients are exact to ~1e-10 (central
differences of the analytic polynomial), which is far below any measurement
error and keeps the code short.

The 2025 code used ANSI/OSA single indices starting at 0 (``ansi_to_noll``
converts) with the same normalisation.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial, sqrt

import numpy as np


def noll_to_nm(j: int) -> tuple[int, int]:
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = int((-1.0 + sqrt(8 * (j - 1) + 1)) / 2.0)
    p = j - n * (n + 1) // 2
    k = n % 2
    m = int((p + k) / 2) * 2 - k
    if m != 0:
        m = m if j % 2 == 0 else -m
    return n, m


def nm_to_noll(n: int, m: int) -> int:
    for j in range(1, (n + 1) * (n + 2) // 2 + 1 + n + 2):
        if noll_to_nm(j) == (n, m):
            return j
    raise ValueError(f"no Noll index for (n, m) = ({n}, {m})")


def ansi_to_noll(j_ansi: int) -> int:
    """ANSI/OSA index (0 = piston), as used by the 2025 Zernike.py, to Noll."""
    n = int(np.ceil((-3 + np.sqrt(9 + 8 * j_ansi)) / 2))
    m = 2 * j_ansi - n * (n + 2)
    return nm_to_noll(n, m)


@lru_cache(maxsize=None)
def _radial_coeffs(n: int, m: int) -> tuple:
    m = abs(m)
    return tuple(
        ((-1) ** s * factorial(n - s) / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s)),
         n - 2 * s)
        for s in range((n - m) // 2 + 1)
    )


def zernike_xy(j: int, x, y) -> np.ndarray:
    """Noll mode j at pupil coordinates (x, y) in units of the pupil radius."""
    n, m = noll_to_nm(j)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rho = np.hypot(x, y)
    theta = np.arctan2(y, x)
    radial = np.zeros_like(rho)
    for c, p in _radial_coeffs(n, m):
        radial = radial + c * rho ** p
    if m == 0:
        return sqrt(n + 1) * radial
    norm = sqrt(2 * (n + 1))
    return norm * radial * (np.cos(m * theta) if m > 0 else np.sin(-m * theta))


def zernike_gradient_xy(j: int, x, y, h: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """d/dx and d/dy of Noll mode j, per unit pupil radius."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    gx = (zernike_xy(j, x + h, y) - zernike_xy(j, x - h, y)) / (2 * h)
    gy = (zernike_xy(j, x, y + h) - zernike_xy(j, x, y - h)) / (2 * h)
    return gx, gy


_NAMES = {
    1: "piston", 2: "tip (x)", 3: "tilt (y)", 4: "defocus", 5: "astigmatism 45", 6: "astigmatism 0",
    7: "coma (y)", 8: "coma (x)", 9: "trefoil (y)", 10: "trefoil (x)", 11: "spherical",
    12: "secondary astigmatism 0", 13: "secondary astigmatism 45", 14: "quadrafoil 0", 15: "quadrafoil 45",
    16: "secondary coma (x)", 17: "secondary coma (y)", 22: "secondary spherical",
}


def mode_name(j: int) -> str:
    n, m = noll_to_nm(j)
    return _NAMES.get(j, f"Z(n={n}, m={m})")
