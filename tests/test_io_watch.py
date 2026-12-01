import json
import time

import numpy as np
import pytest

from lfast_shwfs import Calibration, Processor, sim
from lfast_shwfs.watch import Watcher


def test_calibration_round_trip(tmp_path, cal, sensor):
    path = cal.save(tmp_path / "t00.shwfs-cal")
    back = Calibration.load(path)
    assert back.cal_id == cal.cal_id
    assert np.array_equal(back.reference, cal.reference)
    rng = np.random.default_rng(20)
    frames = sim.series(sensor, {7: 200.0}, 3, rng)
    a, _ = Processor(cal).process_series(frames)
    b, _ = Processor(back).process_series(frames)
    assert np.allclose(a.coeffs_nm, b.coeffs_nm)


def test_calibration_file_has_no_pickle(tmp_path, cal):
    path = cal.save(tmp_path / "c.npz")
    with np.load(path, allow_pickle=False) as z:          # would raise if anything needed pickle
        meta = json.loads(str(z["meta"]))
    assert meta["kind"] == "lfast_shwfs.Calibration" and meta["schema"] == 1
    assert "UNVERIFIED" in meta["config"]["provenance"]["spot_shift_rad_per_px"]


def test_watcher_processes_new_series_within_budget(tmp_path, cal, sensor):
    root = tmp_path / "wfs_data"
    root.mkdir()
    w = Watcher(root, cal, settle_s=0.2, poll_s=0.05, log=lambda *a: None)
    rng = np.random.default_rng(21)
    series = root / "20261118" / "220102"
    sim.write_series(series, sim.series(sensor, {7: 250.0, 6: 100.0}, 10, rng), truth={7: 250.0, 6: 100.0})
    t0 = time.time()
    results = []
    while not results and time.time() - t0 < 10:
        results = [r for r in w.poll() if r is not None]
        time.sleep(0.05)
    assert results, "series was not processed"
    r = results[0]
    out = series / "shwfs"
    for name in ("result.json", "wavefront.fits", "quicklook.png"):
        assert (out / name).exists(), name
    assert (root / "shwfs_live" / "index.html").exists()
    assert (root / "shwfs_results.jsonl").read_text().count("\n") == 1
    rec = json.loads((out / "result.json").read_text())
    assert rec["coeffs_nm"][rec["noll"].index(7)] == pytest.approx(250.0, abs=15)
    assert r.timing_s["latency_live_s"] < 10.0
    assert w.poll() == []                                   # not processed twice


def test_watcher_survives_a_bad_series(tmp_path, cal):
    root = tmp_path / "wfs_data"
    bad = root / "20261118" / "230000"
    bad.mkdir(parents=True)
    (bad / "000000.000000_junk.fits").write_bytes(b"not a fits file")
    w = Watcher(root, cal, settle_s=0.0, poll_s=0.01, backfill=True, log=lambda *a: None)
    w.poll()                                                # first poll only notes the series
    assert w.poll() == [None]
    assert (bad / "shwfs" / "error.json").exists()


def test_existing_series_are_left_alone_without_backfill(tmp_path, cal, sensor):
    root = tmp_path / "wfs_data"
    old = root / "20261117" / "010101"
    sim.write_series(old, sim.series(sensor, {}, 2, np.random.default_rng(22)))
    w = Watcher(root, cal, settle_s=0.0, poll_s=0.01, log=lambda *a: None)
    assert w.poll() == [] and w.poll() == []
    assert not (old / "shwfs").exists()
