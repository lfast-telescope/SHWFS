"""Reading captured series and writing results.

A series is a directory of FITS frames, as camera-control's wfs_capture.py
writes them (<savedir>/YYYYMMDD/HHMMSS/<time>_<object>.fits). Results go in a
``shwfs/`` subdirectory of the series (or a mirrored tree under --outdir):

- result.json      the result record (lfast_shwfs.result.Result)
- wavefront.fits   primary: modal wavefront map, nm; ext ZONAL: zonal phase per lenslet (m, n), nm
- quicklook.png    written by lfast_shwfs.display
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FITS_SUFFIXES = (".fits", ".fit", ".fts")
RESULT_DIR = "shwfs"


def series_files(directory) -> list[Path]:
    d = Path(directory)
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in FITS_SUFFIXES)


def read_frame(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        hdu = next(x for x in h if x.data is not None)
        return np.asarray(hdu.data), dict(hdu.header)


def read_series(directory, limit: int | None = None):
    files = series_files(directory)[:limit]
    frames, headers = [], []
    for p in files:
        d, h = read_frame(p)
        frames.append(d)
        headers.append(h)
    return frames, headers, files


def saturation_for(frame, header) -> float | None:
    """Saturation of the stored frame: the SATURATE card if present; else, for a sum of NCOMBINE 8-bit
    frames (the focus sweeps' ``*_wfs.fits``, COMBINE = sum), 255 x NCOMBINE; else 255 for 8-bit data;
    else unknown."""
    if header and "SATURATE" in header:
        return float(header["SATURATE"])
    if header and "NCOMBINE" in header and str(header.get("COMBINE", "sum")).strip() == "sum":
        return 255.0 * int(header["NCOMBINE"])
    if np.asarray(frame).dtype == np.uint8:
        return 255.0
    return None


def output_dir(series_dir, outdir=None, root=None) -> Path:
    series_dir = Path(series_dir)
    if outdir is None:
        return series_dir / RESULT_DIR
    rel = series_dir.relative_to(root) if root else Path(series_dir.name)
    return Path(outdir) / rel / RESULT_DIR


def write_outputs(result, arrays, out: Path, cal) -> dict:
    from astropy.io import fits
    out.mkdir(parents=True, exist_ok=True)
    paths = {"result": out / "result.json", "wavefront": out / "wavefront.fits"}
    tmp = paths["result"].with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result.to_dict(), indent=1))
    tmp.replace(paths["result"])                 # readers never see a half-written record
    prim = fits.PrimaryHDU(np.asarray(arrays["modal_map_nm"], np.float32))
    h = prim.header
    h["BUNIT"] = "nm"
    h["CONTENT"] = "modal wavefront (Noll 2..N), unit disk sampled on this grid"
    h["CALID"] = result.cal_id
    h["ZEROPT"] = result.zero_point
    h["NFRAMES"] = result.n_frames
    h["NLENS"] = result.n_lenslets_used
    rms = result.rms_nm["minus_piston_tip_tilt"]
    if np.isfinite(rms):                         # FITS headers cannot hold NaN (a flagged, empty series)
        h["RMSPTT"] = (rms, "nm, piston/tip/tilt removed")
    h["OK"] = (bool(result.ok), "no flags; see result.json")
    idx = np.asarray(arrays["indices"])
    lo = idx.min(axis=0)
    grid = np.full(tuple(idx.max(axis=0) - lo + 1), np.nan, np.float32)
    grid[idx[:, 0] - lo[0], idx[:, 1] - lo[1]] = arrays["zonal_phase_nm"]
    z = fits.ImageHDU(grid.T, name="ZONAL")       # rows = lattice n, columns = lattice m
    z.header["BUNIT"] = "nm"
    z.header["MOFFSET"] = int(lo[0])
    z.header["NOFFSET"] = int(lo[1])
    tmpf = paths["wavefront"].with_suffix(".fits.tmp")
    fits.HDUList([prim, z]).writeto(tmpf, overwrite=True)
    tmpf.replace(paths["wavefront"])
    return paths
