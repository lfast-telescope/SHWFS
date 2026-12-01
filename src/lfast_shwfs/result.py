"""The result record: what a reconstruction hands to files, the live display and,
later, a control loop. Versioned (``schema``); fields are only ever added.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

SCHEMA = 1

CONVENTIONS = {
    "units": "nm of wavefront (optical path), not mirror surface; surface = wavefront / 2 for a "
             "reflection at normal incidence",
    "zernike": "Noll ordering from 1 (piston), RMS-normalised over the full unit disk; fitted over the "
               "annular pupil. Piston is not measured",
    "pupil_frame": "SHWFS lenslet-lattice axes (axis 1 ~ detector +x/column, axis 2 ~ detector +y/row); "
                   "angles from +x toward +y. NOT yet registered to the primary mirror or the sky",
    "sign": "spot displacement = +gradient of the wavefront. The sign relative to the mirror surface "
            "is to be confirmed by the TEC push/pull test",
}


@dataclass
class Result:
    cal_id: str
    zero_point: str
    source: list
    n_frames: int
    n_lenslets_calibrated: int
    n_lenslets_used: int
    noll: list
    mode_names: list
    mode_nm: list
    coeffs_nm: list
    coeffs_frame_std_nm: list
    rms_nm: dict
    mean_shift_px: list
    mean_shift_arcsec: list
    fit_residual_px_rms: float
    flags: list
    ok: bool
    timing_s: dict
    frame_times: list = field(default_factory=list)
    pupil_shift_lenslets: list = field(default_factory=lambda: [0.0, 0.0])  # fitted pupil motion since calibration
    transparency: float = float("nan")                                      # flux relative to calibration
    notes: list = field(default_factory=list)          # informational, not failures (e.g. spots_tracked)
    telescope_state: dict = field(default_factory=dict)  # e.g. mirror position, if the watcher could read it
    created_utc: str = ""
    schema: int = SCHEMA
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))

    def coeff(self, j: int) -> float:
        return self.coeffs_nm[self.noll.index(j)]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_dict(cls, d: dict) -> "Result":
        return cls(**d)
