# On-sky first light, 2026-11-19 (UTC)

The first real SHWFS frames through `lfast_shwfs`, taken on t00 (mirror N10, PFC SN1) while another session was running the coma alignment on the same telescope. The SHWFS camera was used only for reading frames; the mirror was never commanded from here.

## Data

| Series (local 2026-11-18) | UTC | Frames | State | Result |
|---|---|---|---|---|
| `wfs_data/20261118/235614` | 06:56:14 | 10 × 232 ms, auto-exposed (peak ~160 counts) | Pupil fully lit, round | Calibration source and the measurement below |
| `.../235906`, `235913`, `235919` | 06:59:06-06:59:21 | 10 × 232 ms each | Mirror moved by the other session: pupil vignetted to ~half, shifted | Correctly flagged `few_lenslets` / `too_few_lenslets` |

All were captured with camera-control's `wfs_capture.py` (IDS UI-337xCP-M, USB 3.0). The calibration is `~/lfast/wfs_data/calibrations/t00_N10_SN1_onsky_20261118b.shwfs-cal.npz`, made from series 235614 with the `similarity` zero point.

Calibration found:

| | Measured | Expected |
|---|---|---|
| Lattice pitch | **51.48 px** | 54.55 px (300 µm lenslets on 5.5 µm pixels) |
| Lattice rotation | 0.08° | — |
| Spot scatter about the lattice | 1.68 px rms | — |
| Pupil radius | 12.79 lattice cells | — |
| Obscuration ratio | 0.22 | — |
| Lenslets used | 463 | — |

The 5.6% pitch difference and the 1.7 px scatter mean a strongly aberrated, defocused beam at the SHWFS. With the `similarity` zero point the defocus is absorbed and every other mode is absolute.

![full vs vignetted pupil](figures/onsky_20261119_pupil_full_vs_vignetted.png)

*Mean frames: 06:56 (full pupil), 06:59:06 and 06:59:19 (the mirror had moved; when read at 07:01 it was at tip +100″, tilt +400″, focus −4600 → −3400 µm, against the collimated position 0″, +300″, −6100 µm).*

## Wavefront at 06:56 UTC (10 frames, full pupil)

![quick-look](figures/onsky_20261119T0656_quicklook.png)

| Noll | Mode | nm (wavefront) | Frame-to-frame std | Std error of mean |
|---|---|---|---|---|
| 5 | astigmatism 45 | +327 | 97 | 31 |
| 6 | astigmatism 0 | **−803** | 100 | 32 |
| 7 | coma (y) | −159 | 35 | 11 |
| 8 | coma (x) | +354 | 40 | 13 |
| 10 | trefoil (x) | +77 | 51 | 16 |
| 11 | spherical | +176 | 11 | 4 |
| 13 | secondary astigmatism 45 | +32 | 17 | 5 |
| 22 | secondary spherical | −33 | 6 | 2 |

| Result | Value |
|---|---|
| RMS without piston/tip/tilt | 993 nm (zonal reconstruction: 955 nm) |
| Fit residual | 0.41 px rms (seeing and orders above Noll 36) |
| Tip/tilt frame-to-frame | ~1 µm (≈1.1″ rms image motion at 232 ms: seeing and tracking) |
| Tip, tilt, defocus | zero by construction (zero point) |
| Flags | none |

All amplitudes scale with the unverified spot-shift calibration (see DECISIONS.md, open item 1).

## Compared with the raytrace guess

The raytrace (`~/lfast/figures/raytrace/rt_08_model_vs_onsky.png`) matched the ZWO focus ladder with two models:

- **Model A:** Seidel coma W131 ≈ 4.2 µm and W040 ≈ −2.4 µm.
- **Model B:** W131 ≈ 4.5 µm and W040 ≈ +3.3 µm, with the camera despaced.

Projected onto Noll terms (a8 = W131 / (3√8), a11 = W040 / (6√5)):

| | Raytrace guess (ZWO path) | SHWFS 06:56 | Comment |
|---|---|---|---|
| Coma, sqrt(a7² + a8²) | 495-540 nm | **388 nm** | Same order; ~75% of the guess. Possible reasons: the unverified slope scale, mirror moves between the two measurements, or a different path |
| Spherical, a11 | −179 nm (A) or +246 nm (B) | **+176 nm** | Sign agrees with model B; the absolute sign convention is not yet verified |
| Astigmatism, sqrt(a5² + a6²) | not in either model | **867 nm** | The largest term. The raytrace's beamsplitter study (`rt_07`) shows a tilted plate adds mostly astigmatism; whether it is in the SHWFS path, or the ZWO path, or neither, is open (DECISIONS item 9) |

## Latency, live, on this PC

The watcher was running on `~/lfast/wfs_data` (1 s settle) while the three later series were captured:

| Series | Newest file → result files | → quick-look | → live page | End of last exposure → reconstruction done |
|---|---|---|---|---|
| 235913 | 2.19 s | 2.66 s | 2.75 s | 2.79 s |
| 235919 | 1.91 s | 2.23 s | 2.32 s | 2.50 s |

So it takes about 3 s from the end of the last exposure to the live page, against a 10 s budget. Most of that is the 1 s settle wait and wfs_capture writing the series. 235906 is missing because of the NaN bug below.

## What the real data changed in the code

1. **Zero-point semantics.** On the calibration frames themselves, the first version read tip −478, tilt +287 and defocus −193 nm. A lattice fit absorbs pixel-space shift and scale, while coma has a mean gradient and spherical a radial-linear one. The zero point is now corrected by a pure Noll 2-4 gradient field, so those modes read zero (23, −9, 3 nm after the fix) and the other modes are unchanged.
2. **NaN in a FITS header.** A series with no usable lenslets (235906, the moment the mirror moved) produced a NaN RMS, which astropy refuses to write. The watcher logged `error.json` and carried on, as designed; it now writes the outputs with `OK = F`.
3. **Mirror stamping.** SHWFS frames carry no telescope state, so a vignetted series could only be explained after the fact. `--mirror t00` now records the mirror position, read only, when each series is processed.
4. **Watcher log** flushes, so it can be followed live.

## Next on sky

1. **Verify the slope scale** with a small mirror tip/tilt poke (±10″, ±20″; 2.05 px per arcsec expected). This also registers the pupil orientation. It needs the mirror, so coordinate with whoever is commanding t00.
2. **Recalibrate** once the telescope is back in a clean, unvignetted state. The calibration used here is tied to the 06:56 focus.
3. **Run the watcher with `--mirror t00`** for the rest of the session, so every result carries the mirror state.
4. **TEC push/pull**, once its logistics are settled.

# Shakedown with control of t00, 2026-11-19 07:19-07:25 UTC

The user gave this session control of t00 until 07:33 UTC. The mirror was steady at its newly saved collimated position (tip −80.95″, tilt +390.00″, focus −5720 µm), and that is where it was left.

## Mirror pokes: slope scale and orientation

`scripts/onsky_poke.py --delta 5` ran nine steps (base, tip ±5″, tilt ±5″, back to base between pokes), each a 10-frame SHWFS series stamped with the mirror position (`wfs_data/20261119/poke_001958/`, analysis in `poke_analysis.json` there). It took 40 s, and the mirror returned to its start.

**Spot shift per arcsec of mirror tilt.** In lattice axes, each poke was referenced to the mean of its neighbouring base series to remove drift:

| Poke | Shift (px per arcsec) | Magnitude | Direction |
|---|---|---|---|
| Tip | (+0.16, −2.07) | 2.08 px/″ | −85.6° (≈ −axis 2) |
| Tilt | (+2.31, −0.22) | 2.33 px/″ | −5.5° (≈ +axis 1) |

The determinant is positive: the SHWFS frame is not mirror-flipped relative to (tip, tilt).

**Slope scale.** The mean is 2.20 px per mirror arcsec. With 2.081″ of beam tilt per arcsec of mirror tilt (from the prescription: R / EFL), that is **0.945″ per px**, against the legacy 0.977″/px. **The 2025 calibration holds to 3%**, inside the ~5-8% uncertainty set by 4-5 px of tracking drift during the sequence. The measured value, with its provenance, is now in `~/lfast/wfs_data/calibrations/optics_t00_N10_SN1_20261119.json`; amplitudes computed with it are 3.3% larger than with the legacy value.

**Orientation.** Mirror tip moves the spots along −axis 2 (≈ −detector y), and tilt along +axis 1 (≈ +detector x), rotated by about 5°. The 80° angle between the two, rather than 90°, is within the drift noise; repeat with ±10″ pokes to tighten it.

## Wavefront at the new collimated position (five base series, 07:20 UTC)

| Mode | 07:20 (collimated) | 06:56 (before alignment) |
|---|---|---|
| Coma (Z7, Z8) | −29 to −61, −15 to +59 nm, i.e. **≈ 50-70 nm** | 388 nm |
| Astigmatism (Z5, Z6) | +122 to +235, −290 to −388 nm, i.e. **≈ 360 nm** | 867 nm |
| Spherical (Z11) | **+237 to +248 nm** | +176 nm |

The coma alignment done on the ZWO camera reduced the coma seen by the SHWFS about sixfold. The spread over the five series (5-40 nm per mode) is the series-to-series repeatability, including seeing and drift.

## Deployed

The calibration is `~/lfast/wfs_data/calibrations/t00_N10_SN1_20261119T0720.shwfs-cal.npz` (cal_id `26a1032e19eb`). It is built from the three base series at the collimated position, with the measured slope scale, the `similarity` zero point, 434 lenslets, pupil radius 12.22 lattice cells and obscuration 0.226.

The watcher runs detached (PID 95837 at 07:24 UTC):

```bash
~/lfast/SHWFS/.venv/bin/lfast-shwfs watch ~/lfast/wfs_data \
    --cal ~/lfast/wfs_data/calibrations/t00_N10_SN1_20261119T0720.shwfs-cal.npz --mirror t00
# log:   ~/lfast/wfs_data/shwfs_watch.log
# live:  ~/lfast/wfs_data/shwfs_live/index.html
# stop:  kill <pid>   (find it with: ps -eo pid,args | grep "[l]fast-shwfs watch")
```

Any series that `wfs_capture.py` writes under `~/lfast/wfs_data` is processed automatically. Two real captures (07:21, 07:24 UTC) reached the live page **2.2-2.3 s** after their files were written.

## Pointing drift changes the SHWFS result (new finding)

Between 07:20 and 07:25 the star drifted about 10″ on the sky (Z3 0 → −7.2 → −8.8 µm) while the mirror stayed put. That is mount tracking. Over that drift:

- The fitted pupil shift reached 1.4 lenslets, and 33 edge lenslets were lost.
- The fit residual rose from 0.45 to 0.55-0.83 px.
- **Astigmatism 45 changed sign** (+226 → −146 to −227 nm). Coma and spherical stayed within ~30 nm.

Both captures were flagged `poor_fit`, which is the intended behaviour.

No assumed pupil shift (0, ±0.7, ±1.36 lenslets) restores the base astigmatism, so it is not a reconstruction artefact. It looks like a **field-dependent non-common-path aberration in the SHWFS arm**, plausibly the beamsplitter (DECISIONS item 9). Using the fitted shift in the reconstruction made coma slightly worse, because the flux change was mostly one-sided vignetting rather than a translated pupil. So pupil compensation is now **opt-in** (`--compensate-pupil`), and by default the shift is only reported (`notes: pupil_shift_detected`).

**Operationally:** keep the star at the SHWFS nominal sensing position (guide on it), or recalibrate after the pointing moves by more than a few arcseconds. The result record's `mean_shift_arcsec` already gives that offset, so it could feed a guider later.
