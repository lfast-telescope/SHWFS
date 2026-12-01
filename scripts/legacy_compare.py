#!/usr/bin/env python3
"""Run the 2025 SHWFS pipeline and lfast_shwfs on the same synthetic frames.

The legacy code is imported from the repo root *unmodified*. The harness only:
  1. puts an empty stand-in for the missing primary_mirror/LFAST_wavefront_utils
     on the path (the sensing path never calls it; it is only star-imported);
  2. translates the ``maxiter=500`` keyword that SH_utils.define_pupil_from_extended_object
     passes to scipy.optimize.minimize (a TypeError since that commit) into
     ``options={'maxiter': 500}``, which is what was evidently intended;
  3. selects matplotlib's non-interactive backend so plt.show() returns.

Legacy is run as test.py runs it: full_SHWFS_reconstruction(sh_path, folder,
redefine_pupil=True) on each series folder. Its pre-removal surface map is then
fitted with the same Noll basis lfast_shwfs uses (map taken to span the unit
disk, rows = +y), so the two are compared mode by mode. Legacy reports mirror
*surface*; truth here is *wavefront*, so the legacy coefficients are compared
with truth / 2 and the measured gain is reported as is.

    python scripts/legacy_compare.py --out docs/legacy_compare.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CASES = {
    "flat": {},
    "defocus 300": {4: 300.0},
    "astig0 300": {6: 300.0},
    "coma x 300": {8: 300.0},
    "coma y 300": {7: 300.0},
    "spherical 200": {11: 200.0},
    "mixed": {4: 150.0, 5: -80.0, 6: 120.0, 7: 250.0, 8: -180.0, 11: 60.0},
}
FIT_MODES = list(range(1, 16))


def legacy_modules(stub_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "LFAST_wavefront_utils.py").write_text("# empty stand-in (see legacy_compare.py)\n")
    sys.path[:0] = [str(REPO), str(stub_dir)]
    import scipy.optimize as so

    import SH_utils

    def _minimize(*a, maxiter=None, **k):
        if maxiter is not None:
            k.setdefault("options", {})["maxiter"] = maxiter
        return so.minimize(*a, **k)

    SH_utils.minimize = _minimize
    import high_level_SH_utils
    return high_level_SH_utils


def fit_noll(surface, modes=FIT_MODES):
    from lfast_shwfs.zernike import zernike_xy
    n = surface.shape[0]
    g = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(g, g)
    ok = np.isfinite(surface)
    B = np.stack([zernike_xy(j, x[ok], y[ok]) for j in modes], axis=1)
    c, *_ = np.linalg.lstsq(B, surface[ok], rcond=None)
    return dict(zip(modes, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs" / "legacy_compare.json"))
    ap.add_argument("--frames", type=int, default=3)
    a = ap.parse_args()
    import io as _io
    import contextlib

    from lfast_shwfs import Calibration, Processor, sim

    work = Path(tempfile.mkdtemp(prefix="legacy_compare_"))
    H = legacy_modules(work / "stub")
    sensor = sim.SimSensor()
    rng = np.random.default_rng(2025)
    cal = Calibration.from_frames(sim.series(sensor, {}, 4, rng))
    proc = Processor(cal)
    sh = str(work / "run") + "/"
    out = {"frames_per_series": a.frames, "cases": {}}
    for name, truth in CASES.items():
        folder = Path(sh) / name.replace(" ", "_")
        frames = sim.series(sensor, truth, a.frames, rng)
        sim.write_series(folder, frames)
        for f in ("xyr.pkl", "references.pkl"):
            (Path(sh) / f).unlink(missing_ok=True)
        t = time.perf_counter()
        err = None
        try:
            with contextlib.redirect_stdout(_io.StringIO()):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    surface = H.full_SHWFS_reconstruction(sh, str(folder) + "/", redefine_pupil=True)
            legacy = {int(k): float(v) for k, v in fit_noll(np.asarray(surface, float)).items()}
        except Exception as e:  # noqa: BLE001
            legacy, err = None, repr(e)
        t_legacy = time.perf_counter() - t
        t = time.perf_counter()
        res, _ = proc.process_series(frames)
        t_new = time.perf_counter() - t
        out["cases"][name] = {
            "truth_wavefront_nm": {int(k): v for k, v in truth.items()},
            "legacy_surface_fit": legacy, "legacy_error": err, "legacy_s": t_legacy,
            "new_wavefront_nm": {j: res.coeff(j) for j in FIT_MODES if j in res.noll},
            "new_s": t_new,
        }
        print(f"{name:14s} legacy {t_legacy:5.1f} s, new {t_new:5.2f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
