"""lfast-shwfs: calibrate, reconstruct, watch, simulate, bench."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _config(args):
    from .config import OpticsConfig
    cfg = OpticsConfig.load(args.config) if getattr(args, "config", None) else OpticsConfig()
    if getattr(args, "obscuration", None) is not None:
        cfg.obscuration_ratio = args.obscuration
    if getattr(args, "pupil_radius", None) is not None:
        cfg.pupil_radius_lenslets = args.pupil_radius
    return cfg


def cmd_calibrate(args):
    from .calibration import Calibration
    from .io import read_series
    frames, _, files = [], [], []
    for d in args.series:
        f, _, p = read_series(d, args.max_frames)
        frames += f
        files += p
    cal = Calibration.from_frames(frames, _config(args), zero_point=args.zero_point, source=files,
                                  notes=args.notes or "")
    path = cal.save(args.output)
    m = cal.metadata()
    print(json.dumps({k: m[k] for k in ("cal_id", "zero_point", "n_lenslets", "pupil_radius_lenslets",
                                         "obscuration_ratio", "window")}, indent=1))
    print(f"lattice pitch {cal.lattice.pitch:.3f} px, rotation {cal.lattice.rotation_deg:.3f} deg, "
          f"fit rms {cal.lattice.rms:.3f} px -> {path}")


def cmd_reconstruct(args):
    from .calibration import Calibration
    from .watch import Watcher
    cal = Calibration.load(args.cal)
    w = Watcher(Path(args.series[0]).parent, cal, outdir=args.outdir, live_dir=args.live, backfill=True,
                display=not args.no_display, live=bool(args.live), mirror=args.mirror,
                compensate_pupil=args.compensate_pupil)
    for d in args.series:
        r = w.process(Path(d))
        if r is not None and args.print:
            print(r.to_json(indent=1))


def cmd_watch(args):
    from .calibration import Calibration
    from .watch import Watcher
    cal = Calibration.load(args.cal)
    w = Watcher(args.root, cal, outdir=args.outdir, live_dir=args.live, settle_s=args.settle,
                poll_s=args.poll, backfill=args.backfill, display=not args.no_display, mirror=args.mirror,
                compensate_pupil=args.compensate_pupil)
    try:
        w.run(args.stop_after)
    except KeyboardInterrupt:
        print("stopped")


def cmd_simulate(args):
    from . import sim
    coeffs = {}
    for c in args.coeff:
        j, v = c.split("=")
        coeffs[int(j)] = float(v)
    s = sim.SimSensor(peak=args.peak)
    rng = np.random.default_rng(args.seed)
    frames = sim.series(s, coeffs, args.n_frames, rng, seeing_tilt_arcsec=args.seeing_tilt,
                        seeing_nm=args.seeing_nm)
    paths = sim.write_series(args.outdir, frames, args.object, truth=coeffs)
    print(f"{len(paths)} frames -> {args.outdir}")


def cmd_bench(args):
    from . import sim
    from .calibration import Calibration
    from .pipeline import Processor
    rng = np.random.default_rng(1)
    s = sim.SimSensor()
    t = time.perf_counter()
    cal = Calibration.from_frames(sim.series(s, {}, 3, rng))
    t_cal = time.perf_counter() - t
    proc = Processor(cal)
    frames = sim.series(s, {4: 200, 7: 300}, args.n_frames, rng, seeing_tilt_arcsec=0.5)
    proc.process_series(frames[:1])          # warm the caches, as a running watcher would be
    t = time.perf_counter()
    res, _ = proc.process_series(frames)
    dt = time.perf_counter() - t
    print(json.dumps({"calibration_s": t_cal, "series_frames": args.n_frames, "series_s": dt,
                      "per_frame_s": dt / args.n_frames, "lenslets": res.n_lenslets_used,
                      "timing": res.timing_s}, indent=1))


def cmd_metric(args):
    from .calibration import Calibration
    from .io import read_frame, read_series
    from .metric import CONTROLLED_MODES, aa_summary, measure
    from .pipeline import Processor
    if bool(args.cal) == bool(args.calibrate_from):
        raise SystemExit("give exactly one of --cal and --calibrate-from")
    if args.cal:
        cal = Calibration.load(args.cal)
    else:
        f, _ = read_frame(args.calibrate_from)
        cal = Calibration.from_frames([f], _config(args), zero_point=args.zero_point,
                                      source=[Path(args.calibrate_from).name], notes=args.notes or "")
        if args.save_cal:
            cal.save(args.save_cal)
    proc = Processor(cal)
    records = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            frames, headers, _ = read_series(p)
        else:
            frame, header = read_frame(p)
            frames, headers = [frame], [header]
        records.append(measure(proc, frames, headers, label=f"{p.parent.name}/{p.name}", eps=args.eps))
    ok = [r for r in records if r["ok"]]
    out = {"cal": cal.metadata(), "eps": args.eps, "controlled_modes": list(CONTROLLED_MODES),
           "measurements": records,
           "aa_all": aa_summary([list(r["annular_nm"].values()) for r in records]) if len(records) > 1 else None,
           "aa_ok": aa_summary([list(r["annular_nm"].values()) for r in ok]) if len(ok) > 1 else None}
    text = json.dumps(out, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text + "\n")
    for r in records:
        print(f"{r['label']:48s} ok={str(r['ok']):5s} controlled {r['controlled_rms_nm']:7.1f} nm  "
              f"coma ({r['coma_nm'][0]:6.1f}, {r['coma_nm'][1]:6.1f})  flags {','.join(r['flags']) or '-'}")
    for k in ("aa_all", "aa_ok"):
        if out[k]:
            print(f"{k}: n {out[k]['n']}, controlled RMS {out[k]['rms_mean_nm']:.1f} +- {out[k]['rms_std_nm']:.1f} nm")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lfast-shwfs", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="build a calibration from one or more series directories")
    c.add_argument("series", nargs="+")
    c.add_argument("-o", "--output", required=True, help="calibration file (.npz)")
    c.add_argument("--zero-point", default="similarity", choices=["similarity", "rigid", "affine", "reference"])
    c.add_argument("--config", help="OpticsConfig JSON overriding the defaults")
    c.add_argument("--obscuration", type=float, help="central obscuration ratio (default: estimated)")
    c.add_argument("--pupil-radius", type=float, help="pupil radius in lenslets (default: estimated)")
    c.add_argument("--max-frames", type=int)
    c.add_argument("--notes")
    c.set_defaults(func=cmd_calibrate)

    r = sub.add_parser("reconstruct", help="reconstruct one or more series directories now")
    r.add_argument("series", nargs="+")
    r.add_argument("--cal", required=True)
    r.add_argument("--outdir", help="write results under here instead of <series>/shwfs/")
    r.add_argument("--live", help="also update the live page in this directory")
    r.add_argument("--no-display", action="store_true")
    r.add_argument("--mirror", help="record this mirror's position (read only, needs lfast-client), e.g. t00")
    r.add_argument("--compensate-pupil", action="store_true", help="reconstruct on the fitted shifted pupil (see README)")
    r.add_argument("--print", action="store_true", help="print the result record")
    r.set_defaults(func=cmd_reconstruct)

    w = sub.add_parser("watch", help="reconstruct each new series under ROOT as it is captured")
    w.add_argument("root")
    w.add_argument("--cal", required=True)
    w.add_argument("--outdir")
    w.add_argument("--live", help="live page directory (default: <root or outdir>/shwfs_live)")
    w.add_argument("--settle", type=float, default=1.0, help="seconds without new files before a series is done")
    w.add_argument("--poll", type=float, default=0.5)
    w.add_argument("--backfill", action="store_true", help="also process series that already exist")
    w.add_argument("--no-display", action="store_true")
    w.add_argument("--mirror", help="record this mirror's position (read only, needs lfast-client), e.g. t00")
    w.add_argument("--compensate-pupil", action="store_true", help="reconstruct on the fitted shifted pupil (see README)")
    w.add_argument("--stop-after", type=float, help="stop after this many seconds (testing)")
    w.set_defaults(func=cmd_watch)

    s = sub.add_parser("simulate", help="write a synthetic series (for dry runs)")
    s.add_argument("outdir")
    s.add_argument("--coeff", action="append", default=[], help="NOLL=NM, e.g. --coeff 7=300 (repeatable)")
    s.add_argument("-n", "--n-frames", type=int, default=10)
    s.add_argument("--seeing-tilt", type=float, default=0.0, help="arcsec rms per axis, per frame")
    s.add_argument("--seeing-nm", type=float, default=0.0, help="nm rms per low-order mode, per frame")
    s.add_argument("--peak", type=float, default=120.0)
    s.add_argument("--object", default="sim")
    s.add_argument("--seed", type=int)
    s.set_defaults(func=cmd_simulate)

    m = sub.add_parser("metric", help="the demonstration metric: RMS over the controlled modes on E1's annular "
                                      "basis, per input, with the A/A scatter across inputs")
    m.add_argument("inputs", nargs="+", help="FITS files (one measurement each, e.g. a sweep plane's sum) or "
                                             "series directories (their frames reconstructed together)")
    m.add_argument("--cal", help="calibration file (.npz)")
    m.add_argument("--calibrate-from", help="or calibrate from this one FITS file (e.g. the sweep's 0 um plane)")
    m.add_argument("--save-cal", help="with --calibrate-from: also save that calibration here")
    m.add_argument("--zero-point", default="similarity", choices=["similarity", "rigid", "affine", "reference"])
    m.add_argument("--config", help="OpticsConfig JSON overriding the defaults")
    m.add_argument("--obscuration", type=float)
    m.add_argument("--pupil-radius", type=float)
    m.add_argument("--notes")
    m.add_argument("--eps", type=float, default=0.20, help="annular basis obscuration (E1: 0.20)")
    m.add_argument("-o", "--output", help="write every record and the A/A summaries as JSON")
    m.set_defaults(func=cmd_metric)

    b = sub.add_parser("bench", help="time calibration and a series on synthetic frames")
    b.add_argument("-n", "--n-frames", type=int, default=10)
    b.set_defaults(func=cmd_bench)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
