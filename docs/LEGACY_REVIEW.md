# Review of the 2025 SHWFS code

**Scope:** the 2025 scripts at the repo root (`SH_utils.py`, `high_level_SH_utils.py`, `Zernike.py`, `aperture_utils.py`, `test.py`; last commit 92dd69f, 2025-05-30). The sensing path is `full_SHWFS_reconstruction`, as `test.py` runs it. The TEC correction code is out of scope (sensing only) and is left as it is.

**Evidence:**
- Reading the code.
- Running it unmodified on synthetic frames with known wavefronts: `scripts/legacy_compare.py`; the numbers are in [STRESS_TEST.md](STRESS_TEST.md) §8.
- One night on sky with the new package ([ONSKY_FIRST_LIGHT.md](ONSKY_FIRST_LIGHT.md)).

## Summary

The overall approach is sound and is kept: lenslet grid → spot displacements → slopes → least-squares integration → Zernike fit. But the code as committed does not run, and when it is made to run its amplitudes are about 3× too small. It also cannot measure tip, tilt or defocus, and needs 8-18 s per frame.

`lfast_shwfs` keeps the method and fixes each stage. On the same frames it recovers every mode to within ~1% and takes ~15 ms per frame.

| | 2025 pipeline | `lfast_shwfs` |
|---|---|---|
| Runs as committed | **No**: TypeError (see 1 below) | Yes |
| Gain on astig/coma/spherical (synthetic truth) | 0.25-0.37 (reported surface × 2 vs truth) | 1.00 ± 0.01 |
| Tip/tilt/defocus on a flat wavefront | 525 nm of spurious defocus, 280 nm tilt (×2 for wavefront) | < 3 nm |
| Odd modes (coma, tilt) | sign flipped (map rotated 180°) | detector frame, stated in every result |
| Time, 3-frame series | 24-55 s | 0.05 s |
| Bad data | silently processed | flagged (`ok: false`), never a silent error in the stress tests |

## Bugs found

1. **The pipeline cannot run.** `define_pupil_from_extended_object` calls `scipy.optimize.minimize(..., maxiter=500)`. `minimize` has no `maxiter` keyword, so this raises a TypeError (the 2025-05-30 commit). The comparison harness translates it to `options={'maxiter': 500}`.
2. **Every height is 3× too small.** `quiver2regular_slope` multiplies the slopes by the 3 mm integration step in its `griddata` branch but not in its `RBF` branch, and `compute_wavefront` uses `RBF`. This is the measured gain of ~0.3. The rest of the shortfall (~10%) is consistent with the lateral-scale assumption in item 9.
3. **Units are scaled twice.** `process_folder_of_images` multiplies by 1e3 (mm → µm), `full_SHWFS_reconstruction` multiplies again and names the result `surface_um` (it is nm), and the plot title multiplies the RMS by 1000 again.
4. **Missing slopes are integrated as zero slopes.** `SouthwellIntegration`, the version used, sets NaN slopes (outside the pupil, and in the obscuration) to 0 and fits them as data. This pins the map edges flat. The masked version, `SlopeIntegration`, exists but is not used.
5. **Spot positions are whole pixels.** `get_quiver` takes the single brightest pixel in each cell, after CLAHE contrast equalisation. That quantises slopes to 1 px (about 1″).
6. **The reference is refitted to every folder.** With `redefine_pupil=True`, as in `test.py`, the grid (pitch, reference spot) comes from the frames being measured. Tip, tilt and defocus are absorbed and cannot be measured.
7. **The pitch estimate is biased.** "Magnification" is the *maximum* of the trimmed nearest-neighbour distances, so it is biased high by the spot-displacement spread.
8. **The image is resampled to straighten the grid.** Rotation is found by an optimiser on each image and applied with `scipy.ndimage.rotate`, which interpolates the image (biasing spot positions) and is slow. The grid is then assumed axis-aligned.
9. **Fixed geometry.** The lateral scale comes from the optics (0.3 mm × 2534.3 / 25 = 30.4 mm per lenslet, 25 lenslets across), and the obscuration is fixed at 6/30. Real frames show a pupil of about 25 lattice cells across with obscuration 0.22 (2026-11-19). camera-control's simulator, matched to the 2026-11-09 frames, uses 23 lenslets and 0.30. Both should come from the data.
10. **Orientation is undocumented.** The map is rotated 180° (`flipud(fliplr(...))`), and the Zernike grid flips y. Odd modes therefore change sign relative to the detector, and nothing records which way round the result is.
11. **Slow.** `General_zernike_matrix` sets NaN pixels one by one in a Python loop, for 44 modes, on every call (marked "fix this … so that you don't need to recompute"). RBF interpolation onto a 3 mm grid and a ~60,000-unknown sparse solve follow.
12. **Smaller issues:**
    - `plt.show()` is called inside the pipeline.
    - Calibration is cached as pickles beside the data.
    - Windows paths in `test.py`.
    - A `sys.path` hack to load `primary_mirror`.
    - `from LFAST_wavefront_utils import *` comes *after* `from Zernike import *` in `high_level_SH_utils.py`, so any same-named function there silently replaces the local one. That file is not on this machine; its function list is still needed to rule this out.

## Stage by stage

| Stage | 2025 method | Verdict | `lfast_shwfs` |
|---|---|---|---|
| Pupil | Threshold, then Nelder-Mead circle fit ("Jupiter" merit function) | Replace | Annulus fitted to each lenslet's lit fraction (centre, radius, obscuration); robust to spiders and clipped edges; ≤0.15% radius bias in tests |
| Grid | Otsu binarisation, local maxima, max nearest-neighbour distance, axis-aligned grid after rotating the image | Replace | Least-squares lattice fit (origin + two vectors), as camera-control's `pupil_analysis.py`; no resampling |
| Zero point | Regular grid anchored on the central spot, refitted per folder | Replace, and make explicit | `similarity` / `rigid` / `affine` / `reference`, recorded in each result; the absorbed modes read exactly zero on the calibration frames |
| Spot position | Brightest pixel after CLAHE | Replace | Centre of gravity of (signal − cut) with a per-cell plane background, despiking and SNR ≥ 5; pixel-phase bias ~0.005 px |
| Slope scale | Double-star calibration, 5.5″ ↔ 5.63116 px | **Keep for now, verify** | Same value, marked UNVERIFIED in the config and every calibration file |
| Slopes to wavefront | RBF onto a 3 mm grid, Southwell with zero-filled slopes | Replace | Modal least squares (Zernike gradients averaged over each lenslet's lit area) and zonal Southwell on the native lattice; both precomputed per set of lenslets |
| Zernikes | ANSI index, Noll normalisation, rebuilt per call | Keep the basis, fix the bookkeeping | Noll index (`zernike.ansi_to_noll` maps the old indices; old `[0,1,2,4]` = Noll 1, 3, 2, 4), cached |
| Frames | Each frame reconstructed, then surfaces averaged | Keep the idea | Slopes averaged (linear, so equivalent), with per-frame scatter reported |
| Robustness | None | Add | Spot tracking for strong aberrations, pupil-shift compensation, flags; see STRESS_TEST.md |

## Recommendation for camera-control (not changed here)

`pupil_analysis.cell_photometry` centroids with `where(sig > cut, sig, 0)`. For a σ = 1.8 px spot, that has a pixel-phase bias of up to ~0.04 px. Using `clip(sig − cut, 0)` cuts it to ~0.005 px. It doesn't matter for lit counts, but it would for slopes. If the camera-control owners agree, the lattice and photometry code could also move into this package so there is only one implementation.
