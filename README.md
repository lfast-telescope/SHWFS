# SHWFS: LFAST Shack-Hartmann wavefront sensing

`lfast_shwfs` turns lenslet images from the t00 Shack-Hartmann wavefront sensor (SHWFS) into slopes, Zernike coefficients and wavefront maps. It reconstructs each captured series in well under the 10 s budget, writes the results beside the frames, and keeps a live page up to date.

- **Status:** `0.1.0.dev0`, on the local branch `lfast-shwfs-package`; not yet released or merged. Sensing only (no correction).
- **Tested on:** synthetic frames (41 tests, plus a stress-test report) and on sky on 2026-11-19 UTC: first light, mirror-poke calibration, and a deployed watcher (see [docs/ONSKY_FIRST_LIGHT.md](docs/ONSKY_FIRST_LIGHT.md)).
- **The 2025 scripts** (`SH_utils.py`, `high_level_SH_utils.py`, `Zernike.py`, `aperture_utils.py`, `test.py`) are still at the repo root, unchanged, as the regression baseline. [docs/LEGACY_REVIEW.md](docs/LEGACY_REVIEW.md) explains why the package replaces them.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[display]"        # numpy, scipy, astropy; matplotlib for quick-looks
.venv/bin/pip install -e ".[dev]"            # + pytest, to run the tests
```

To record the mirror position with each result (`--mirror t00`), also install lfast-client **from its tag**, never editable:

```bash
.venv/bin/pip install "lfast-client @ git+file://$HOME/lfast/lfast-client@v0.2.1"
```

Since the TCS update of 2026-11-30, the capture PC's environments use lfast-client 1.0.0 (its new mirror-move protocol); `--mirror` has not been tested with it.

## Use on the telescope

Frames come from camera-control's `wfs_capture.py`, which opens the IDS camera directly; see its `IDS_WFS_SETUP.md`. The package itself never touches hardware.

```bash
# 1. Capture a series to calibrate from (good seeing, pupil fully lit, no vignetting)
cd ~/lfast/camera-control
export GENICAM_GENTL64_PATH=/usr/local/lib/x86_64-linux-gnu/ids-peak/cti
~/lfast/.venv/bin/python wfs_capture.py --object star --auto-expose --nimages 10

# 2. Calibrate once from that series
lfast-shwfs calibrate ~/lfast/wfs_data/20261118/235614 \
    -o ~/lfast/wfs_data/calibrations/t00_N10_SN1_20261119.shwfs-cal.npz --notes "why, conditions"

# 3. Reconstruct every new series as it is captured, with a live page
lfast-shwfs watch ~/lfast/wfs_data --cal ~/lfast/wfs_data/calibrations/t00_N10_SN1_20261119.shwfs-cal.npz --mirror t00
#    open ~/lfast/wfs_data/shwfs_live/index.html in a browser (it refreshes itself)

# One series now, instead of watching:
lfast-shwfs reconstruct ~/lfast/wfs_data/20261118/235906 --cal <cal.npz> --print
```

For each series, the watcher writes `<series>/shwfs/result.json` (the result record), `wavefront.fits` and `quicklook.png`. It also updates `shwfs_live/` and appends a line to `shwfs_results.jsonl` in the watched directory. Use `--outdir` to write all of this elsewhere.

From Python:

```python
from lfast_shwfs import Calibration, Processor
cal = Calibration.load("t00_N10_SN1_20261119.shwfs-cal.npz")
result, arrays = Processor(cal).process_series(frames)       # frames: list of 2-D arrays
result.coeff(8), result.rms_nm, result.flags
```

Dry runs without the telescope:

```bash
lfast-shwfs simulate /tmp/wfs/20261119/010000 --coeff 7=300 --coeff 6=-120 -n 10 --seeing-tilt 0.5
lfast-shwfs bench
```

## Conventions (also in every result record)

| | |
|---|---|
| Units | nm of **wavefront** (optical path). The 2025 code reported mirror *surface* (= wavefront / 2) |
| Zernikes | Noll ordering from 1 (piston), RMS-normalised over the unit disk, fitted over the annular pupil, up to Noll 36. 2 = tip (x), 3 = tilt (y), 4 = defocus, 5-6 astigmatism, 7-8 coma, 11 spherical |
| Pupil frame | the lenslet-lattice axes: axis 1 ≈ detector +x (column), axis 2 ≈ detector +y (row); plots use origin = lower. **Not yet registered to the mirror or the sky** |
| Sign | spot displacement = +gradient of the wavefront. The sign relative to the mirror surface is to be confirmed (TEC push/pull or a mirror poke) |
| Pixels | raw SDK pixels, 0-based, x = column, y = row, no flip (as camera-control's pupil analysis) |

**Zero point** (`--zero-point`, recorded in the calibration and the result):

| Zero point | Behaviour | Use |
|---|---|---|
| `similarity` (default) | The calibration frames read exactly zero tip, tilt and defocus. Every other mode is absolute, up to lenslet-array and non-common-path errors | Default |
| `rigid` | Defocus is absolute as well, using the nominal pitch (lenslet pitch / pixel size). A 0.1% pitch error reads as ~160 nm of defocus | Only once the pitch has been calibrated |
| `affine` | Also zeroes astigmatism | Matches what the 2025 code effectively did |
| `reference` | Everything is relative to the calibration frames | Drift monitoring, push/pull differences, a lab reference source |

## The demonstration metric (`lfast_shwfs.metric`)

The 2026-12-14 closed-loop demonstration is judged by the SHWFS: the RMS over the TEC-controlled modes (Noll 5, 6, 9, 10, 14, 15, 20, 21) must fall by more than its A/A repeatability, and return when the correction is removed. `lfast-shwfs metric` reports that RMS on **neneCWFS E1's basis**: annular Zernikes (Mahajan, ε = 0.20), nm of wavefront.

- **Conversion:** exact up to Noll 36 (`circular_to_annular_matrix`); checked against neneCWFS `basis.py` in `tests/test_metric.py`.
- **Orientation:** the controlled RMS does not depend on the pupil frame's rotation, flip or sign, so it needs no registration to the mirror. Single coefficients do.
- **Use:** one calibration per night (PI, 2026-12-01), from a frame at best focus, never changed within an A/B/A block. Each input FITS file (or series directory) is one measurement.

```bash
lfast-shwfs metric <sweep>/*_wfs.fits --calibrate-from <sweep>/06_+00000um_wfs.fits \
    --config optics_t00_N10_SN1_20261119.json -o metric.json
```

`scripts/sweep_metric_report.py` adds the A/A groups, the trend of each mode with the focus offset, and the change between two sweeps.

## Flags and notes

A result with any **flag** has `ok: false` and a red banner on the live page. Its numbers should not be trusted. **Notes** are informational.

| Flag | Meaning |
|---|---|
| `few_lenslets`, `few_lenslets_in_series` | Fewer than 80% of the calibrated lenslets were usable: cloud, vignetting, or the pupil moved |
| `too_few_lenslets` | Not enough lenslets to fit. Coefficients are NaN |
| `spots_out_of_range` | Spots too far from their cells to follow: the aberration exceeds the dynamic range |
| `poor_fit` | The slopes disagree with the modal fit by more than 0.5 px rms. Usually lost or mis-assigned spots |
| `saturated` | More than 5% of spots have a saturated pixel. Reduce the exposure |
| `pupil_shifted` | The pupil moved more than 2 lenslets since calibration. Recalibrate |
| `background_structure` | More than 20% of cells have a step in their background (scattered light, a ghost) |

| Note | Meaning |
|---|---|
| `spots_tracked` | Large aberration: cells were re-centred on predicted spot positions |
| `pupil_shift_detected` | The flux pattern moved since calibration (fitted shift in `pupil_shift_lenslets`): usually pointing drift. Not compensated by default |
| `pupil_shift_compensated` | Only with `--compensate-pupil`: the reconstruction used the shifted pupil |
| `low_flux` | Frames much fainter than the calibration (cloud or a shorter exposure). Still measured |
| `background_structure: N cells dropped` | A few cells were skipped because of structured background |

## When to recalibrate

Recalibrate after anything that moves the lenslet array or camera, or changes the SHWFS optics. Also recalibrate when `pupil_shifted` appears, or when the telescope focus changes a lot: the default zero point makes defocus relative to the calibration. The calibration file records its source frames, the optical constants and their provenance, the pupil fit and the zero point. Keep calibrations with the data (e.g. `~/lfast/wfs_data/calibrations/`), not in git.

## Performance (capture PC)

| Measurement | Time |
|---|---|
| Calibration | ~1.3 s |
| 10-frame series | ~0.15 s to measure and reconstruct |
| Watcher, on sky | ≈ 3 s from the end of the last exposure to the live page, including the 1 s wait for the series to finish writing |

The 2025 pipeline took 24-55 s for 3 frames ([docs/STRESS_TEST.md](docs/STRESS_TEST.md)).

## Calibration status (2026-11-19)

- **Slope scale: checked on sky** with ±5″ mirror pokes. The measured 0.945″/px agrees with the 2025 value (0.977″/px) to 3%, inside a ~5-8% uncertainty. The measured value is in `~/lfast/wfs_data/calibrations/optics_t00_N10_SN1_20261119.json`; pass it to `calibrate` with `--config`.
- **Orientation:** mirror tip moves the spots along −axis 2, tilt along +axis 1 (about 5° rotation, no flip).
- **Still unverified:** the absolute sign relative to the mirror surface, which needs the TEC push/pull test.
- **Pointing:** the SHWFS result depends on where the star sits. A 10″ drift changed astigmatism by about 400 nm. Keep the star at the nominal sensing position, or recalibrate. See [docs/ONSKY_FIRST_LIGHT.md](docs/ONSKY_FIRST_LIGHT.md).

## Layout

```
src/lfast_shwfs/   config, zernike, lattice, centroid, calibration, reconstruct, pipeline, result, metric,
                   io, sim, display, watch, cli
tests/             pytest (synthetic): python -m pytest
scripts/           stress_test.py -> docs/STRESS_TEST.md;  legacy_compare.py -> docs/legacy_compare.json;
                   sweep_metric_report.py (the demonstration metric and its A/A)
docs/              LEGACY_REVIEW.md, DECISIONS.md, STRESS_TEST.md, ONSKY_FIRST_LIGHT.md, figures/
*.py (root)        the 2025 scripts, unchanged
```
