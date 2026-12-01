"""Frames to slopes to a result record.

``Processor`` holds everything precomputed for one calibration (cell windows,
reconstruction matrices). ``process_series`` averages slopes over the frames of
a series (seeing averages in slope space, which is linear, so this equals the
mean of the per-frame reconstructions on the common lenslets) and reconstructs
once; per-frame modal coefficients are also kept for their scatter.

Two corrections keep strong aberrations and pupil motion from becoming silent
errors:

- **Spot tracking.** If more than 2% of spots sit too far from their cell
  centres (strong coma), a modal fit to the in-range spots predicts where every
  spot is, the cells are re-centred there, and the frame is measured again (up
  to 3 times). This extends the dynamic range about 2x; spots that still cannot
  be followed are dropped and the series is flagged.
- **Pupil shift.** The pupil can move across the lenslets (the field angle
  changes, see camera-control's pupil coalignment). The shift is fitted from
  the lenslet fluxes each series and reported; beyond two lenslets the series is
  flagged (recalibrate). Using the shifted pupil in the reconstruction
  (``compensate_pupil=True``) is opt-in: in simulation it removes the error of a
  translated pupil, but on sky (2026-11-19) a pointing drift showed up mostly
  as one-sided vignetting, and compensating made coma slightly worse.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration, _annulus_fraction
from .centroid import Windows, measure_cells
from .result import Result
from .zernike import mode_name, noll_to_nm

RAD_TO_ARCSEC = 180.0 * 3600.0 / np.pi
TRACK_MODES = 10               # Noll 2..11 predict spot positions for tracking (higher orders extrapolate badly)
TRACK_MIN_SEPARATION = 0.75    # x pitch: spots predicted closer than this to a neighbour are ambiguous
MAX_FIT_RESIDUAL_PX = 0.5      # series flagged poor_fit if slopes disagree with the modal fit by more (rms)
MIN_SNR = 5.0                  # a spot is used if its peak is at least this x its cell's background noise
LOW_FLUX = 0.3                 # note low_flux when the frames are this much fainter than the calibration
PUPIL_SHIFT_STEP = 0.05        # lenslets: reconstructors are cached per shift on this grid
PUPIL_SHIFT_APPLY = 0.15       # compensate shifts at least this big (smaller ones are within the fit noise)
PUPIL_SHIFT_FLAG = 2.0         # flag (recalibrate) above this: compensation was checked to 2 lenslets


@dataclass
class FrameSlopes:
    d1: np.ndarray          # (K,) spot shift along lattice axis 1, px
    d2: np.ndarray          # (K,) along lattice axis 2, px
    flux_ratio: np.ndarray  # (K,) flux / calibration flux
    valid: np.ndarray       # (K,) usable
    saturated: np.ndarray   # (K,) a pixel at or above saturation
    out_of_range: np.ndarray  # (K,) spot could not be followed (dynamic range)
    structured: np.ndarray  # (K,) background in the cell is not smooth
    tracked: bool = False
    flags: list = field(default_factory=list)


class Processor:
    def __init__(self, cal: Calibration):
        self.cal = cal
        self.cfg = cal.config
        self.win = cal.windows()
        self.recon = cal.reconstructor()
        self._recons = {(0, 0): self.recon}
        # px of spot shift -> wavefront gradient per unit pupil radius, metres
        self.px_to_grad = self.cfg.spot_shift_rad_per_px * self.cfg.pupil_radius_m
        self.min_lenslets = 2 * len(self.recon.modes)           # ~4 slopes per fitted mode

    # ── one frame ────────────────────────────────────────────────────────────────
    def _cells_at(self, frame, centres):
        k = len(centres)
        win, on = Windows.around(centres, self.cal.window, self.cfg.ring_px, frame.shape)
        m = measure_cells(frame, win.subset(on), self.cfg.centroid_threshold)
        out = {name: np.full(k, np.nan) for name in ("flux", "x", "y", "peak", "snr")}
        out["structured"] = np.ones(k, bool)
        for name in ("flux", "x", "y", "peak", "structured", "snr"):
            out[name][on] = getattr(m, name)
        return out

    def measure(self, frame, saturation=None, track: bool = True) -> FrameSlopes:
        cal, cfg = self.cal, self.cfg
        frame = np.asarray(frame)
        if frame.shape != tuple(cal.frame_shape):
            raise ValueError(f"frame shape {frame.shape} does not match the calibration {tuple(cal.frame_shape)}")
        ref, ax = cal.reference, cal.axes
        m = measure_cells(frame, self.win, cfg.centroid_threshold)
        c = {"flux": m.flux, "x": m.x, "y": m.y, "peak": m.peak, "structured": m.structured, "snr": m.snr}
        centre = ref
        pitch = cal.lattice.pitch
        limit = cfg.max_shift_fraction * pitch
        ratio_den = np.where(cal.ref_flux > 0, cal.ref_flux, np.nan)
        ambiguous = np.zeros(len(ref), bool)
        tracked = False
        for it in range(4):
            ratio = c["flux"] / ratio_den
            out = ~(np.hypot(c["x"] - centre[:, 0], c["y"] - centre[:, 1]) <= limit) | ambiguous
            dx, dy = c["x"] - ref[:, 0], c["y"] - ref[:, 1]
            d1 = dx * ax[0, 0] + dy * ax[0, 1]
            d2 = dx * ax[1, 0] + dy * ax[1, 1]
            # A lenslet is lit relative to this frame's typical lenslet (75th percentile), so a shorter
            # exposure or thin cloud dims every lenslet without rejecting them; faint spots need enough SNR
            fin = np.isfinite(ratio) & (ratio > 0)
            typical = np.percentile(ratio[fin], 75) if fin.sum() >= 3 else np.nan
            lit = ((ratio >= cfg.min_frame_flux_fraction * typical) & (c["snr"] >= MIN_SNR)
                   if np.isfinite(typical) else np.zeros(len(ratio), bool))
            valid = np.isfinite(d1) & np.isfinite(d2) & lit & ~out & ~c["structured"]
            lost = (out & lit).mean()
            if not track or it == 3 or lost <= 0.02 or valid.sum() < self.min_lenslets:
                break
            p1, p2 = self._predict_low_order(d1, d2, valid)
            new = ref + p1[:, None] * ax[0] + p2[:, None] * ax[1]
            ambiguous = self._crowded(new, pitch)
            if np.allclose(new, centre, atol=0.5):
                break
            centre = new
            c = self._cells_at(frame, centre)
            tracked = True
        sat = np.zeros(len(d1), bool) if saturation is None else c["peak"] >= saturation
        flags = []
        if valid.mean() < cfg.min_valid_fraction:
            flags.append("few_lenslets")
        if (out & lit).mean() > 0.02:
            flags.append("spots_out_of_range")
        if sat.mean() > 0.05:
            flags.append("saturated")
        if c["structured"].mean() > 0.2:                    # a few such cells are just dropped (see notes)
            flags.append("background_structure")
        return FrameSlopes(d1, d2, ratio, valid, sat, out & lit, c["structured"], tracked, flags)

    def _predict_low_order(self, d1, d2, valid):
        """Spot shifts (px, lattice axes) predicted for every lenslet from a low-order fit."""
        r = self.recon
        n = min(TRACK_MODES, len(r.modes))
        key = ("track", valid.tobytes())
        P = r._modal.get_or(key, lambda: np.linalg.pinv(np.vstack([r.Gx[valid, :n], r.Gy[valid, :n]]), rcond=1e-6))
        coef = P @ np.concatenate([d1[valid], d2[valid]])
        return r.Gx[:, :n] @ coef, r.Gy[:, :n] @ coef

    def _crowded(self, centres, pitch):
        """Lenslets whose predicted spot is closer than TRACK_MIN_SEPARATION x pitch to a lattice neighbour's."""
        pos = {tuple(ix): k for k, ix in enumerate(self.cal.indices)}
        bad = np.zeros(len(centres), bool)
        for k, (m, n) in enumerate(self.cal.indices):
            for dm, dn in ((1, 0), (0, 1), (1, 1), (1, -1)):
                q = pos.get((m + dm, n + dn))
                if q is not None and np.hypot(*(centres[k] - centres[q])) < TRACK_MIN_SEPARATION * pitch:
                    bad[k] = bad[q] = True
        return bad

    # ── pupil shift ──────────────────────────────────────────────────────────────
    def estimate_pupil_shift(self, flux_ratio) -> tuple[np.ndarray, float]:
        """(shift in lenslets (m, n), transparency) from each lenslet's flux relative to calibration."""
        from scipy.optimize import least_squares
        cal = self.cal
        r = np.asarray(flux_ratio, float)
        ok = np.isfinite(r)
        if ok.sum() < self.min_lenslets:
            return np.zeros(2), float("nan")
        transparency = float(np.percentile(r[ok], 75))
        if not transparency > 0:
            return np.zeros(2), transparency
        frac_cal = np.clip(cal.ref_flux / cal.full_flux, 0, 1)
        obs = np.clip(r[ok] / transparency * frac_cal[ok], 0, 1.2)
        idx = cal.indices[ok].astype(float)

        def model(s):
            # Smooth lit fraction: a lenslet whose centre is t lenslets inside an edge is ~(t + 0.5) lit.
            # (The sampled model is piecewise constant, which gives the solver no gradient.)
            r = np.hypot(*(idx - (cal.pupil_centre + s)).T)
            return (np.clip(cal.pupil_radius - r + 0.5, 0, 1)
                    * np.clip(r - cal.obscuration * cal.pupil_radius + 0.5, 0, 1))

        base = model(np.zeros(2)) - _annulus_fraction(idx, cal.pupil_centre, cal.pupil_radius, cal.obscuration)
        sol = least_squares(lambda s: model(s) - base - obs, np.zeros(2), loss="soft_l1", f_scale=0.1, max_nfev=100)
        return sol.x, transparency

    def reconstructor_for(self, shift):
        key = tuple(int(round(s / PUPIL_SHIFT_STEP)) for s in shift)
        if key not in self._recons:
            from .reconstruct import Reconstructor
            cal = self.cal
            centre = cal.pupil_centre + np.array(key) * PUPIL_SHIFT_STEP
            self._recons[key] = Reconstructor((cal.indices - centre) / cal.pupil_radius, 0.5 / cal.pupil_radius,
                                              cal.obscuration, self.cfg.n_modes, cal.indices,
                                              map_grid=self.cfg.map_grid)
        return self._recons[key]

    # ── a series ─────────────────────────────────────────────────────────────────
    def process_series(self, frames, source=None, saturation=None, frame_times=None,
                       compensate_pupil: bool = False) -> tuple[Result, dict]:
        """Result for a series, plus arrays (maps, slopes) for writing and display."""
        t0 = time.perf_counter()
        frames = list(frames)
        if not frames:
            raise ValueError("no frames")
        per = [self.measure(f, saturation) for f in frames]
        t_measure = time.perf_counter() - t0
        V = np.array([p.valid for p in per])                       # (F, K)
        D1 = np.where(V, np.array([p.d1 for p in per]), np.nan)
        D2 = np.where(V, np.array([p.d2 for p in per]), np.nan)
        n_ok = V.sum(axis=0)
        valid = n_ok >= max(1, int(np.ceil(0.5 * len(per))))
        cnt = np.maximum(n_ok, 1)
        d1 = np.where(valid, np.nansum(D1, axis=0) / cnt, 0.0)
        d2 = np.where(valid, np.nansum(D2, axis=0) / cnt, 0.0)
        gx, gy = d1 * self.px_to_grad, d2 * self.px_to_grad
        R = np.array([p.flux_ratio for p in per])
        ratio = np.nanmean(np.where(np.isfinite(R), R, np.nan), axis=0) if np.isfinite(R).any() else R[0]
        pshift, transparency = self.estimate_pupil_shift(ratio)
        notes = []
        recon = self.recon
        if np.hypot(*pshift) >= PUPIL_SHIFT_APPLY:
            if compensate_pupil:
                recon = self.reconstructor_for(pshift)
                notes.append("pupil_shift_compensated")
            else:
                notes.append("pupil_shift_detected")
        if np.isfinite(transparency) and transparency < LOW_FLUX:
            notes.append(f"low_flux: {transparency:.2f} of the calibration")
        if any(p.tracked for p in per):
            notes.append("spots_tracked")
        n_struct = int(np.max([p.structured.sum() for p in per]))
        if n_struct:
            notes.append(f"background_structure: {n_struct} cells dropped")
        enough = valid.sum() >= self.min_lenslets
        if enough:
            coeffs = recon.modal(gx, gy, valid)
            phase = recon.zonal(gx, gy, valid)
            per_coeffs = np.array([recon.modal(p.d1 * self.px_to_grad, p.d2 * self.px_to_grad, p.valid)
                                   if p.valid.sum() >= self.min_lenslets else np.full(len(coeffs), np.nan)
                                   for p in per])
        else:
            coeffs = np.full(len(recon.modes), np.nan)
            phase = np.full(len(valid), np.nan)
            per_coeffs = coeffs[None, :]
        t_recon = time.perf_counter() - t0 - t_measure
        mx, my = recon.modal_slopes(np.nan_to_num(coeffs))
        resid = np.hypot((gx - mx)[valid], (gy - my)[valid]) / self.px_to_grad
        flags = sorted({f for p in per for f in p.flags})
        if valid.mean() < self.cfg.min_valid_fraction:
            flags.append("few_lenslets_in_series")
        if not enough:
            flags.append("too_few_lenslets")
        if np.hypot(*pshift) > PUPIL_SHIFT_FLAG:
            flags.append("pupil_shifted")
        if len(resid) and np.sqrt(np.mean(resid ** 2)) > MAX_FIT_RESIDUAL_PX:
            flags.append("poor_fit")
        flags = sorted(set(flags))
        nm = 1e9
        modes = recon.modes
        mshift = (float(np.mean(d1[valid])), float(np.mean(d2[valid]))) if valid.any() else (np.nan, np.nan)
        rms = (lambda r: recon.rms_after_removing(coeffs, r) * nm) if enough else (lambda r: float("nan"))
        result = Result(
            cal_id=self.cal.cal_id,
            zero_point=self.cal.zero_point,
            source=[str(s) for s in (source or [])],
            n_frames=len(per),
            n_lenslets_calibrated=int(len(valid)),
            n_lenslets_used=int(valid.sum()),
            frame_times=list(frame_times or []),
            noll=[int(j) for j in modes],
            mode_names=[mode_name(j) for j in modes],
            mode_nm=[list(noll_to_nm(j)) for j in modes],
            coeffs_nm=[float(c * nm) for c in coeffs],
            coeffs_frame_std_nm=[float(s * nm) for s in np.nanstd(per_coeffs, axis=0)]
            if np.isfinite(per_coeffs).any() else [float("nan")] * len(modes),
            rms_nm={
                "total_minus_piston": rms((1,)),
                "minus_piston_tip_tilt": rms((1, 2, 3)),
                "minus_piston_tip_tilt_defocus": rms((1, 2, 3, 4)),
                "zonal_minus_piston_tip_tilt": _zonal_rms(phase, recon.pupil_xy, valid) * nm,
            },
            mean_shift_px=list(mshift),
            mean_shift_arcsec=[s * self.cfg.spot_shift_rad_per_px * RAD_TO_ARCSEC for s in mshift],
            fit_residual_px_rms=float(np.sqrt(np.mean(resid ** 2))) if len(resid) else float("nan"),
            flags=flags,
            ok=not flags,
            timing_s={"measure": t_measure, "reconstruct": t_recon},
            pupil_shift_lenslets=[float(s) for s in pshift],
            transparency=transparency,
            notes=notes,
        )
        no_tt = np.array(coeffs, float)
        no_tt[[recon.modes.index(2), recon.modes.index(3)]] = 0.0     # tip/tilt are mostly pointing and seeing
        arrays = {"modal_map_nm": recon.modal_map(coeffs) * nm, "modal_map_no_tt_nm": recon.modal_map(no_tt) * nm,
                  "zonal_phase_nm": phase * nm,
                  "valid": valid, "d1": d1, "d2": d2, "indices": self.cal.indices,
                  "pupil_xy": recon.pupil_xy}
        return result, arrays


def _zonal_rms(phase, xy, valid) -> float:
    """RMS of the zonal phase over usable lenslets after removing piston and tilt."""
    ok = valid & np.isfinite(phase)
    if ok.sum() < 4:
        return float("nan")
    A = np.column_stack([np.ones(ok.sum()), xy[ok, 0], xy[ok, 1]])
    sol, *_ = np.linalg.lstsq(A, phase[ok], rcond=None)
    r = phase[ok] - A @ sol
    return float(np.sqrt(np.mean(r ** 2)))
