"""The demonstration metric and its A/A repeatability from focus sweeps and fixed-state series.

For the 2026-12-14 closed-loop demonstration (neneCWFS ``docs/provisional/P3/onsky_demo_sequence_2026-11-30.md``,
step 6): the SHWFS RMS over the controlled modes (``lfast_shwfs.metric.CONTROLLED_MODES``) on E1's annular
basis, and how much it scatters between measurements of one state. That scatter is the threshold a real
change must exceed.

Inputs (directories; labels are given on the command line):
- ``--sweep LABEL=DIR``: a focus sweep's ``*_wfs.fits`` (one 1 s sum per plane; FOCOFFUM in the header).
  Planes with |offset| <= ``--max-offset`` are measured.
- ``--cal-from LABEL:OFFSET``: the calibration is built from that sweep's plane (similarity zero point:
  tip, tilt and defocus read zero there, every other mode is absolute). ``--alt-cal-from`` repeats the
  measurement with a second calibration, to show how much the choice moves the controlled modes.
- ``--series LABEL=DIR[,DIR...]`` with ``--series-cal``: fixed-state series (several frames each), measured
  frame by frame and as series means.

Outputs in ``--out``: ``metric_records.json`` (every measurement), ``metric_summary.json`` and
``metric_summary.csv`` (the A/A groups), and the input files' SHA-256 (``inputs.sha256``). Labels and file
names only; no paths.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from lfast_shwfs import Calibration, OpticsConfig, Processor
from lfast_shwfs.io import read_frame, read_series, series_files
from lfast_shwfs.metric import CONTROLLED_MODES, aa_summary, measure


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sweep_files(d: Path, max_offset: float) -> list[tuple[float, Path]]:
    out = []
    for p in sorted(d.glob("*_wfs.fits")):
        _, h = read_frame(p)
        if abs(float(h["FOCOFFUM"])) <= max_offset:
            out.append((float(h["FOCOFFUM"]), p))
    return out


def vec(r) -> list[float]:
    return list(r["annular_nm"].values())


def group(name: str, recs: list[dict], what: str) -> dict:
    s = aa_summary([vec(r) for r in recs])
    s.update(group=name, what=what, labels=[r["label"] for r in recs], n_ok=sum(r["ok"] for r in recs))
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", action="append", default=[], help="LABEL=DIR")
    ap.add_argument("--cal-from", required=True, help="LABEL:OFFSET_UM, the sweep plane to calibrate from")
    ap.add_argument("--alt-cal-from", help="LABEL:OFFSET_UM, a second calibration for comparison")
    ap.add_argument("--config", help="OpticsConfig JSON (the measured slope scale)")
    ap.add_argument("--max-offset", type=float, default=1200.0)
    ap.add_argument("--near", type=float, default=400.0, help="|offset| <= this counts as near focus")
    ap.add_argument("--series", action="append", default=[], help="LABEL=DIR[,DIR...]")
    ap.add_argument("--series-cal", help="calibration for --series")
    ap.add_argument("--eps", type=float, default=0.20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = OpticsConfig.load(args.config) if args.config else OpticsConfig()
    sweeps = {k: Path(v) for k, v in (s.split("=", 1) for s in args.sweep)}
    files = {k: sweep_files(d, args.max_offset) for k, d in sweeps.items()}
    inputs: dict[str, str] = {}

    def cal_from(spec: str) -> Calibration:
        lab, off = spec.split(":")
        p = next(p for o, p in files[lab] if o == float(off))
        f, _ = read_frame(p)
        inputs[f"{p.parent.name}/{p.name}"] = sha256(p)
        return Calibration.from_frames([f], cfg, zero_point="similarity", source=[p.name],
                                       notes=f"sweep {lab} plane {off} um")

    records, summary = {}, {"eps": args.eps, "controlled_modes": list(CONTROLLED_MODES), "groups": [],
                            "calibrations": {}, "trends": {}, "deltas": {}}
    for key, spec in (("main", args.cal_from), ("alt", args.alt_cal_from)):
        if not spec:
            continue
        cal = cal_from(spec)
        summary["calibrations"][key] = {"from": spec, **{k: cal.metadata()[k] for k in
                                        ("cal_id", "zero_point", "n_lenslets", "pupil_radius_lenslets",
                                         "obscuration_ratio")}}
        proc = Processor(cal)
        for lab, fl in files.items():
            for off, p in fl:
                f, h = read_frame(p)
                inputs[f"{p.parent.name}/{p.name}"] = sha256(p)
                r = measure(proc, [f], [h], label=f"{lab} {off:+.0f}", eps=args.eps)
                r.update(sweep=lab, offset_um=off, cal=key)
                records.setdefault(key, []).append(r)

    main_recs = records["main"]
    for lab in files:
        recs = [r for r in main_recs if r["sweep"] == lab]
        near = [r for r in recs if abs(r["offset_um"]) <= args.near]
        summary["groups"].append(group(f"{lab}_near", near, f"sweep {lab}, |offset| <= {args.near:g} um, 1 s sums"))
        summary["groups"].append(group(f"{lab}_all", recs, f"sweep {lab}, |offset| <= {args.max_offset:g} um"))
        # per-mode linear trend against the focus offset (a systematic, not seeing), and defocus scale
        off = np.array([r["offset_um"] for r in recs])
        A = np.array([vec(r) for r in recs])
        tr = {}
        for j in list(CONTROLLED_MODES) + [4, 7, 8, 11]:
            k, b = np.polyfit(off, A[:, j - 1], 1)
            tr[j] = {"nm_per_um": float(k), "at_0_nm": float(b),
                     "resid_std_nm": float(np.std(A[:, j - 1] - (k * off + b), ddof=2))}
        summary["trends"][lab] = tr
    # change between sweeps (the first two given), with the near-focus scatter as the uncertainty
    labs = list(files)
    if len(labs) >= 2:
        g = {x["group"]: x for x in summary["groups"]}
        a, b = g[f"{labs[0]}_near"], g[f"{labs[1]}_near"]
        mean = lambda lab: np.mean([vec(r) for r in main_recs if r["sweep"] == lab and abs(r["offset_um"]) <= args.near], axis=0)
        d = mean(labs[1]) - mean(labs[0])
        summary["deltas"] = {"from": labs[0], "to": labs[1],
                             "coma_nm": [float(d[6]), float(d[7])], "coma_abs_nm": float(np.hypot(d[6], d[7])),
                             "controlled_nm": {j: float(d[j - 1]) for j in CONTROLLED_MODES},
                             "controlled_rms_change_nm": b["rms_mean_nm"] - a["rms_mean_nm"],
                             "controlled_rms_change_sigma_nm": float(np.hypot(a["rms_std_nm"] / np.sqrt(a["n"]),
                                                                              b["rms_std_nm"] / np.sqrt(b["n"])))}
    if "alt" in records:
        diff = [np.array(vec(x)) - np.array(vec(y)) for x, y in zip(records["main"], records["alt"])]
        dc = np.array([[d[j - 1] for j in CONTROLLED_MODES] for d in diff])
        summary["calibration_choice"] = {"controlled_mode_rms_diff_nm": float(np.sqrt(np.mean(dc**2))),
                                         "controlled_rms_diff_nm": [x["controlled_rms_nm"] - y["controlled_rms_nm"]
                                                                    for x, y in zip(records["main"], records["alt"])]}
    if args.series:
        scal = Calibration.load(args.series_cal)
        proc = Processor(scal)
        summary["calibrations"]["series"] = {k: scal.metadata()[k] for k in ("cal_id", "zero_point", "n_lenslets")}
        for spec in args.series:
            lab, dirs = spec.split("=", 1)
            means, frames_all = [], []
            for d in dirs.split(","):
                d = Path(d)
                fr, hd, fp = read_series(d)
                for p in fp:
                    inputs[f"{d.name}/{p.name}"] = sha256(p)
                m = measure(proc, fr, hd, label=f"{lab} {d.name} mean", eps=args.eps)
                m.update(series=lab)
                means.append(m)
                for i, (f, h) in enumerate(zip(fr, hd)):
                    r = measure(proc, [f], [h], label=f"{lab} {d.name} frame {i}", eps=args.eps)
                    r.update(series=lab)
                    frames_all.append(r)
                summary["groups"].append(group(f"{lab}_{d.name}_frames", frames_all[-len(fr):],
                                               f"series {d.name}: single frames"))
            records.setdefault("series", []).extend(means + frames_all)
            if len(means) > 1:
                summary["groups"].append(group(f"{lab}_series_means", means, f"{lab}: series means"))
    (out / "metric_records.json").write_text(json.dumps(records, indent=1, default=float) + "\n")
    (out / "metric_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    with open(out / "metric_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n", "n_ok", "rms_mean_nm", "rms_std_nm", "rms_of_mean_nm", "rss_mode_std_nm"]
                   + [f"std_Z{j}" for j in CONTROLLED_MODES])
        for g in summary["groups"]:
            w.writerow([g["group"], g["n"], g["n_ok"], f"{g['rms_mean_nm']:.1f}", f"{g['rms_std_nm']:.1f}",
                        f"{g['rms_of_mean_nm']:.1f}", f"{g['rss_mode_std_nm']:.1f}"]
                       + [f"{s:.1f}" for s in g["mode_std_nm"]])
    (out / "inputs.sha256").write_text("".join(f"{h}  {k}\n" for k, h in sorted(inputs.items())))
    for g in summary["groups"]:
        print(f"{g['group']:28s} n {g['n']:2d} (ok {g['n_ok']:2d})  controlled RMS {g['rms_mean_nm']:6.1f} "
              f"+- {g['rms_std_nm']:5.1f}  of mean {g['rms_of_mean_nm']:6.1f}  RSS mode std {g['rss_mode_std_nm']:5.1f}")
    print(json.dumps({k: summary[k] for k in ("deltas", "calibration_choice") if k in summary}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
