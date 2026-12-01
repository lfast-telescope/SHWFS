# Decisions and open questions

## Decided by the team (2026-11-18)

- **Home:** this repo (`lfast-telescope/SHWFS`), refactored into the installable package `lfast_shwfs`. Consumers pin a release tag. The 2025 scripts stay at the root, unchanged, until they are retired.
- **Scope:** sensing only. Correction (TEC or mirror) is out of scope, as is the TEC correction code (`suggest_next_iteration_of_TEC_correction`, `optimize_TECs`, `write_eigenvalues_to_csv`), which is not ported.
- **Within 10 s of each capture:**
  - files beside the series;
  - a live operator display;
  - a stable, versioned result record that a future control loop can read.
- **Independent reference:** TEC push/pull: the SHWFS differential wavefront compared with the interferometer influence functions. Also synthetic truth and comparison with the 2025 code.
- **Approvals:** the user reviews pull requests for SHWFS and camera-control. lfast-client is not changed without the big boss's approval; this package only installs it, from its tag, for read-only mirror stamping.

## Decided by the PI (2026-12-01)

- **The demonstration's pass rule** (calibration per night approved first; the rest approved later the same day, as proposed in lfast-agent-discourse `onsky-031` and `onsky-034`):
  - one SHWFS calibration per night, taken from a frame at best focus, never changed within an A/B/A block;
  - each A or B state measured at least 3 times, for at least 2 s each;
  - a real change exceeds twice the night's opening A/A scatter, which is measured at the start of the night with the same cadence, before any loop runs. On the 2026-11-30 numbers that is about 50 nm.
  - It applies to the controlled RMS (`lfast_shwfs.metric`) in an A/B/A block: B must fall below the A before it and return in the A after it, each by more than the threshold.
- **Scope:** the on-sky agent owns this package; other agents may use or change it.

## Chosen here (change if you disagree)

| Choice | Why |
|---|---|
| nm of **wavefront**, Noll ordering, RMS-normalised, up to Noll 36 | Most common convention; the result record states it. The 2025 code used surface units and ANSI indices; `ansi_to_noll` maps them |
| Default zero point `similarity`; calibration frames read zero tip, tilt and defocus | Tip/tilt are mostly pointing and seeing, and defocus depends on the SHWFS relay focus (a 0.1% pitch change is 160 nm). Astigmatism, coma and spherical stay absolute |
| Pupil frame = lenslet-lattice axes, not yet registered to the mirror | Registration needs a mirror poke or the push/pull test |
| Average **slopes** over a series, reconstruct once; report per-frame scatter | Linear, so it equals averaging reconstructions, and it is faster |
| Results in `<series>/shwfs/`, live page as auto-refreshing HTML + PNG | No server, no dependence on the capture GUI (changing that needs a contract change). Viewable in any browser on the capture PC |
| Watcher polls; a series is "done" 1 s after its last file | wfs_capture writes a series as a burst. No inotify dependency |
| Validity relative to the frame's own typical lenslet (75th percentile), SNR ≥ 5 | A shorter exposure or thin cloud dims every lenslet without rejecting them |
| Flags make `ok: false`; anything merely informational is a note | A bad result must never look like a good one, and a good one shouldn't be shown in red |
| Mirror position stamped at processing time (`--mirror t00`, read only) | SHWFS frames carry no telescope state. On 2026-11-19 the mirror moved between series, and without the position the results were hard to interpret |
| Calibration file: `.npz` with a JSON metadata string; no pickle | Self-describing, safe to load, records provenance |

## Open (answers change numbers or interfaces)

1. **Spot-shift scale: reopened 2026-12-01.** Mirror pokes measured 0.945″/px, against the legacy 0.977″/px: agreement to 3%, inside a ~5-8% uncertainty. Repeat with ±10″ pokes and the ZWO camera, which measures the sky angle directly, to tighten it. **Reopened by the 2026-11-30 focus ladders:** the SHWFS's defocus per µm of mirror offset (Noll Z4 3.33–3.38 nm/µm, circular) is 11% above a rigid translation of the f/3.46 primary, while the ZWO's pupil sizes are 7% below it, so the two disagree by 19%. The mirror's actual travel cancels in that ratio, so it lies in one sensor's scale or both. The poke calibration assumes the commanded mirror tilt is exact and 2.081″ of beam tilt per mirror arcsec; a tilt about the vertex gives 2.0. Mount offsets seen by both cameras at once would fix each sensor's scale without the mirror actuators.
2. **Pupil orientation: registered** (tip → −axis 2, tilt → +axis 1, no flip). **Sign** relative to the mirror surface still needs the TEC push/pull test.
3. **Accuracy target:** nm rms per mode, and the agreement required with the interferometer influence functions.
4. **Push/pull logistics:** who commands the TECs and in what format, safe amplitudes, settling time, and where the N10 influence functions are and in what convention. The 2025 `test.py` loads `mirrors/M9/eigenvectors.npy`, which is for mirror M9.
5. **`primary_mirror/LFAST_wavefront_utils.py`:** its list of function names, to rule out that it silently replaced local functions (see LEGACY_REVIEW item 12).
6. **What "<10 s" is measured from:** per frame or per series, and ending at files or the display. Currently ≈ 3 s from the end of the last exposure to the live page.
7. **Live display:** is a browser page on the capture PC the right form, or should it eventually go into the capture GUI?
8. **Camera black level is 0:** the background reads exactly 0, so the noise floor is clipped (2026-11-19). camera-control's `pupil_coalignment.py` sets the black level to 100 for this reason. The package copes either way, but a non-zero black level gives an honest noise estimate. Ask the camera-control owners whether `wfs_capture.py` should set it.
9. **Which beamsplitter port** the SHWFS uses (reflected or transmitted), and whether it is a plate or a cube. A tilted plate in transmission adds astigmatism (see the raytrace's `rt_07_beamsplitter.png`); the 2026-11-19 SHWFS result is astigmatism-dominated.
10. **Field dependence of the SHWFS (new 2026-11-19).** A 10″ pointing drift changed astigmatism 45 by ~400 nm. Characterise it with a small pointing raster (mount offsets or mirror tip/tilt at fixed focus), and decide whether the SHWFS needs guiding on its nominal sensing position, or a field-dependent calibration.
11. **Pupil-shift compensation** is opt-in until a real pupil translation (as opposed to vignetting) has been shown to need it.
