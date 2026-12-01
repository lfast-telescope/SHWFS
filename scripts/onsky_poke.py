#!/usr/bin/env python3
"""On-sky shakedown: mirror tip/tilt pokes with SHWFS series at each step.

Measures the SHWFS spot shift per arcsec of mirror tip and tilt (checks the
spot-shift scale and registers the mirror axes in the SHWFS frame). Each step
is saved as its own series directory, with the commanded and reported mirror
position in every FITS header, so `lfast-shwfs reconstruct` can process them.

Needs the IDS venv (ids_peak) and camera-control on the path; commands mirror
t00 through lfast-client, so only run it when you have control of t00. The
mirror always returns to where it started, also on errors or Ctrl-C.

    GENICAM_GENTL64_PATH=/usr/local/lib/x86_64-linux-gnu/ids-peak/cti \
    ~/lfast/.venv/bin/python scripts/onsky_poke.py --delta 5
"""

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path.home() / "lfast" / "camera-control"))
from wfs_capture import auto_expose, close_wfs, open_wfs  # noqa: E402
from lfast_client import MirrorClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", default="t00")
    ap.add_argument("--delta", type=float, default=5.0, help="poke size, arcsec of mirror tilt")
    ap.add_argument("--nimages", type=int, default=10)
    ap.add_argument("--exptime", type=float, default=232.0, help="ms, starting guess for auto-exposure")
    ap.add_argument("--savedir", default=str(Path.home() / "lfast" / "wfs_data"))
    a = ap.parse_args()
    now = dt.datetime.now()
    root = Path(a.savedir) / now.strftime("%Y%m%d") / f"poke_{now.strftime('%H%M%S')}"
    d = a.delta
    steps = [("base0", 0, 0), ("tip+", d, 0), ("base1", 0, 0), ("tip-", -d, 0), ("base2", 0, 0),
             ("tilt+", 0, d), ("base3", 0, 0), ("tilt-", 0, -d), ("base4", 0, 0)]
    with MirrorClient() as pmc:
        start = pmc.position(a.mirror)
        print(f"start {start}; saving to {root}", flush=True)
        cam, exp, fit_fps = open_wfs(a.exptime)
        try:
            exp = auto_expose(cam, exp, target=150, fit_fps=fit_fps)
            ndisc = cam.buffer_count_max
            for k, (name, dtip, dtilt) in enumerate(steps):
                pmc.move_mirror_absolute(a.mirror, tip_arcsec=start.tip_arcsec + dtip,
                                         tilt_arcsec=start.tilt_arcsec + dtilt)
                time.sleep(0.5)
                cam.capture_imgs(exptime=exp, nimages=ndisc)          # drop frames exposed during the move
                imgs = cam.capture_imgs(exptime=exp, nimages=a.nimages)[0]
                pos = pmc.position(a.mirror)
                out = root / f"{k:02d}_{name}"
                out.mkdir(parents=True, exist_ok=True)
                for i, im in enumerate(imgs):
                    h = fits.Header()
                    h["XSIZE"] = (cam.xvalue, "pixel width in microns")
                    h["EXPTIME"] = (exp, "ms")
                    h["OBJECT"] = "poke"
                    h["DATE-OBS"] = dt.datetime.now(dt.timezone.utc).isoformat()
                    h["STEP"] = name
                    h["DTIPAS"] = (dtip, "commanded tip offset from start, arcsec of mirror tilt")
                    h["DTILTAS"] = (dtilt, "commanded tilt offset from start, arcsec")
                    h["TIPAS"] = (pos.tip_arcsec, "reported mirror tip, arcsec")
                    h["TILTAS"] = (pos.tilt_arcsec, "reported mirror tilt, arcsec")
                    h["FOCUSUM"] = (pos.focus_um, "reported mirror focus, um")
                    fits.PrimaryHDU(np.asarray(im), header=h).writeto(out / f"{i:03d}_poke.fits")
                print(f"{k:02d} {name:6s} {pos}  peak {max(int(np.max(im)) for im in imgs)}", flush=True)
        finally:
            close_wfs(cam)
            back = pmc.move_mirror_absolute(a.mirror, tip_arcsec=start.tip_arcsec, tilt_arcsec=start.tilt_arcsec,
                                            focus_um=start.focus_um)
            print(f"returned to {back}", flush=True)
    print(root)


if __name__ == "__main__":
    main()
