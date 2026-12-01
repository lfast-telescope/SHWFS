"""Optical and processing constants, each with where its value came from.

Every number that turns pixels into wavefront lives here, so a reviewer can see
which ones are measured, which come from a datasheet, and which are inherited
from the 2025 code and still unverified. Values can be overridden from a JSON
file (``OpticsConfig.load``) without touching code.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

ARCSEC = math.pi / 180.0 / 3600.0


@dataclass
class OpticsConfig:
    # ── Sensor geometry ─────────────────────────────────────────────────────────
    lenslet_pitch_um: float = 300.0
    pixel_um: float = 5.5
    # Spot shift on the SHWFS camera per radian of wavefront tilt (sky-equivalent
    # angle). 2025 calibration: a 5.5" double star gave spots 5.63116 px apart.
    spot_shift_rad_per_px: float = 5.5 * ARCSEC / 5.63116

    # ── Telescope pupil ─────────────────────────────────────────────────────────
    pupil_diameter_m: float = 0.762
    # None: estimated from the lit lenslets at calibration time
    obscuration_ratio: Optional[float] = None
    pupil_radius_lenslets: Optional[float] = None

    # ── Processing ──────────────────────────────────────────────────────────────
    n_modes: int = 36                    # Noll 1..n_modes are fitted (piston is never measurable)
    min_lit_fraction: float = 0.5        # lenslet used if its calibration flux >= this x a full lenslet's
    min_frame_flux_fraction: float = 0.3  # in a frame, a lenslet is dropped below this x its calibration flux
    max_shift_fraction: float = 0.35     # spot further than this x pitch from its zero point: dropped and flagged
    centroid_threshold: float = 0.1      # pixels below this x the cell's peak (or 3 sigma) don't weight the centroid
    ring_px: int = 3                     # width of the border used for each cell's background
    saturation: Optional[float] = 255.0  # per-frame saturation level (Mono8); None to skip the check
    map_grid: int = 128                  # size of the modal wavefront map written out
    min_valid_fraction: float = 0.8      # frame flagged if fewer than this x the calibrated lenslets are usable

    provenance: dict = field(default_factory=lambda: dict(PROVENANCE))

    @property
    def nominal_pitch_px(self) -> float:
        return self.lenslet_pitch_um / self.pixel_um

    @property
    def pupil_radius_m(self) -> float:
        return self.pupil_diameter_m / 2.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "OpticsConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown OpticsConfig keys: {sorted(unknown)}")
        cfg = cls(**{k: v for k, v in d.items() if k != "provenance"})
        default = cls()
        given = d.get("provenance", {})
        prov = dict(PROVENANCE)
        prov.update(given)
        # A value changed from the default without its own provenance note is marked as such
        for k, v in d.items():
            if k != "provenance" and v != getattr(default, k) and k not in given:
                prov[k] = "overridden in config file (no source given)"
        cfg.provenance = prov
        return cfg

    @classmethod
    def load(cls, path) -> "OpticsConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


PROVENANCE = {
    "lenslet_pitch_um": "legacy code (lensletDiameter = 0.3 mm); consistent with the ~54 px lattice "
                        "measured in camera-control/pupil_analysis.py at 5.5 um pixels",
    "pixel_um": "IDS UI-3370CP (CMOSIS CMV4000) datasheet; the capture code writes it as FITS XSIZE",
    "spot_shift_rad_per_px": "UNVERIFIED for mirror N10 / PFC SN1: legacy double-star calibration "
                             "(5.5\" -> 5.63116 px), 2025. Check with a mirror tip/tilt poke: 1\" of mirror "
                             "tilt is 2\" on sky, about 2.05 px of spot shift",
    "pupil_diameter_m": "Berkson et al. 2024, Table 2 (30 inch clear aperture)",
    "obscuration_ratio": "estimated from the lit lenslets at calibration unless set",
    "pupil_radius_lenslets": "estimated from the lit lenslets at calibration unless set",
}
