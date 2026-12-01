"""Watch a capture directory and reconstruct each new SHWFS series as it lands.

camera-control's wfs_capture.py writes each series as a burst of FITS files in
its own directory. A series is processed once no new file has appeared in it
for ``settle_s`` seconds. For each series the watcher writes, in this order:
result.json + wavefront.fits (the record a loop would read), quicklook.png, the
live page, and one line in results.jsonl. Timings, including the latency from
the last frame's file time, go into the result record.

A failure on one series is logged and written as error.json beside it; the
watcher never stops on bad data and never touches the frames.
"""

from __future__ import annotations

import datetime as _dt
import json
import time
import traceback
from pathlib import Path

from .calibration import Calibration
from .io import FITS_SUFFIXES, RESULT_DIR, output_dir, read_series, saturation_for, write_outputs
from .pipeline import Processor


def _fits_in(d: Path):
    try:
        return [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in FITS_SUFFIXES]
    except FileNotFoundError:
        return []


class Watcher:
    def __init__(self, root, cal: Calibration, outdir=None, live_dir=None, settle_s: float = 1.0,
                 poll_s: float = 0.5, backfill: bool = False, display: bool = True, live: bool = True,
                 mirror: str | None = None, compensate_pupil: bool = False, log=None):
        self.root = Path(root).expanduser()
        self.cal = cal
        self.proc = Processor(cal)
        self.outdir = Path(outdir).expanduser() if outdir else None
        base = self.outdir or self.root
        self.live_dir = Path(live_dir).expanduser() if live_dir else base / "shwfs_live"
        self.jsonl = base / "shwfs_results.jsonl"
        self.settle_s, self.poll_s = settle_s, poll_s
        self.display = display
        self.live = live                        # update the live page and results.jsonl
        self.log = log or (lambda *a: print(*a, flush=True))
        self.mirror = mirror                    # read (never command) this mirror's position per series
        self.compensate_pupil = compensate_pupil
        self._mirror_client = None
        self.done: dict[Path, float] = {}       # series -> newest frame mtime when processed
        self._seen: dict[Path, tuple] = {}
        if not backfill:
            for d, files in self._series():
                self.done[d] = max(p.stat().st_mtime for p in files)

    def _series(self):
        for d in [self.root, *self.root.rglob("*")]:
            if d.is_dir() and d.name != RESULT_DIR and RESULT_DIR not in d.parts[len(self.root.parts):] \
                    and d != self.live_dir:
                files = _fits_in(d)
                if files:
                    yield d, files

    def poll(self) -> list:
        """Process every series that is new or has new frames and has settled."""
        now = time.time()
        results = []
        for d, files in self._series():
            newest = max(p.stat().st_mtime for p in files)
            if self.done.get(d, -1) >= newest:
                continue
            state = (len(files), newest)
            if self._seen.get(d) != state:
                self._seen[d] = state               # still growing: look again next poll
                continue
            if now - newest < self.settle_s:
                continue
            results.append(self.process(d, newest))
            self.done[d] = newest
        return results

    def process(self, d: Path, newest: float | None = None):
        t0 = time.time()
        out = output_dir(d, self.outdir, self.root if self.outdir else None)
        try:
            frames, headers, files = read_series(d)
            sat = saturation_for(frames[0], headers[0])
            t_read = time.time() - t0
            times = [h.get("DATE-OBS", "") for h in headers]
            result, arrays = self.proc.process_series(frames, source=files, saturation=sat, frame_times=times,
                                                      compensate_pupil=self.compensate_pupil)
            result.created_utc = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")
            if self.mirror:
                result.telescope_state = self._mirror_state()
            result.timing_s["read"] = t_read
            newest = newest or max(p.stat().st_mtime for p in files)
            result.timing_s["latency_files_s"] = time.time() - newest
            paths = write_outputs(result, arrays, out, self.cal)
            if self.display:
                from .display import live_page, quicklook, read_rows
                png = quicklook(result, arrays, frames[-1], self.cal, out / "quicklook.png", title=str(d))
                result.timing_s["latency_display_s"] = time.time() - newest
                if self.live:
                    rows = read_rows(self.jsonl) + [result.to_dict()]
                    live_page(self.live_dir, png, result, rows)
                    result.timing_s["latency_live_s"] = time.time() - newest
                paths = write_outputs(result, arrays, out, self.cal)   # record the display timings too
            if self.live:
                with open(self.jsonl, "a") as f:
                    f.write(json.dumps(result.to_dict()) + "\n")
            self.log(f"{d}: {'OK' if result.ok else 'FLAGGED ' + ','.join(result.flags)}  "
                     f"rms(-ptt) {result.rms_nm['minus_piston_tip_tilt']:.0f} nm  "
                     f"latency {result.timing_s.get('latency_live_s', result.timing_s['latency_files_s']):.2f} s")
            return result
        except Exception as e:                   # noqa: BLE001  never stop the watcher on one bad series
            out.mkdir(parents=True, exist_ok=True)
            (out / "error.json").write_text(json.dumps({
                "series": str(d), "error": repr(e), "traceback": traceback.format_exc(),
                "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()}, indent=1))
            self.log(f"{d}: ERROR {e!r} (see {out / 'error.json'})")
            return None

    def _mirror_state(self) -> dict:
        """The mirror's position when the series is processed (read only, through lfast-client).

        SHWFS frames carry no telescope state, so without this a result can't be tied to the mirror
        position. It is read after the exposures, so a move during the series is not caught.
        """
        t = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")
        try:
            if self._mirror_client is None:
                from lfast_client import MirrorClient
                self._mirror_client = MirrorClient()
            p = self._mirror_client.position(self.mirror)
            return {"mirror": self.mirror, "tip_arcsec": p.tip_arcsec, "tilt_arcsec": p.tilt_arcsec,
                    "focus_um": p.focus_um, "read_utc": t, "when": "read when the series was processed"}
        except Exception as e:                   # noqa: BLE001  telescope state is optional
            self._mirror_client = None
            return {"mirror": self.mirror, "error": repr(e), "read_utc": t}

    def run(self, stop_after_s: float | None = None):
        self.log(f"watching {self.root} (calibration {self.cal.cal_id}, {self.cal.zero_point}); "
                 f"live page {self.live_dir / 'index.html'}")
        t_end = None if stop_after_s is None else time.time() + stop_after_s
        while t_end is None or time.time() < t_end:
            self.poll()
            time.sleep(self.poll_s)
