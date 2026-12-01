import numpy as np
import pytest

from lfast_shwfs.zernike import ansi_to_noll, nm_to_noll, noll_to_nm, zernike_gradient_xy, zernike_xy

NOLL = {1: (0, 0), 2: (1, 1), 3: (1, -1), 4: (2, 0), 5: (2, -2), 6: (2, 2), 7: (3, -1), 8: (3, 1),
        9: (3, -3), 10: (3, 3), 11: (4, 0), 12: (4, 2), 13: (4, -2), 14: (4, 4), 15: (4, -4), 22: (6, 0)}


def test_noll_indices():
    for j, nm in NOLL.items():
        assert noll_to_nm(j) == nm
        assert nm_to_noll(*nm) == j


def test_ansi_used_by_legacy_code():
    # 2025 Zernike.py: ANSI from 0; it removed [0, 1, 2, 4] = piston, tilt, tip, defocus
    assert [ansi_to_noll(i) for i in (0, 1, 2, 4)] == [1, 3, 2, 4]


def test_orthonormal_on_unit_disk():
    g = (np.arange(600) + 0.5) / 600 * 2 - 1
    x, y = np.meshgrid(g, g)
    inside = np.hypot(x, y) <= 1
    Z = np.stack([zernike_xy(j, x[inside], y[inside]) for j in range(1, 16)])
    gram = Z @ Z.T / inside.sum()
    assert np.allclose(gram, np.eye(15), atol=0.01)


@pytest.mark.parametrize("x,y", [(0.3, -0.2), (0.0, 0.0), (-0.7, 0.5)])
def test_gradients_match_analytic(x, y):
    gx, gy = zernike_gradient_xy(4, x, y)               # sqrt(3)(2 r^2 - 1)
    assert gx == pytest.approx(4 * np.sqrt(3) * x, abs=1e-6)
    assert gy == pytest.approx(4 * np.sqrt(3) * y, abs=1e-6)
    gx, gy = zernike_gradient_xy(8, x, y)               # sqrt(8)(3 r^2 - 2) x
    assert gx == pytest.approx(np.sqrt(8) * (9 * x * x + 3 * y * y - 2), abs=1e-6)
    assert gy == pytest.approx(np.sqrt(8) * 6 * x * y, abs=1e-6)
