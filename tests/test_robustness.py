"""Bad data is flagged, never silently wrong, and never crashes."""

import numpy as np
import pytest

from lfast_shwfs import sim

TRUTH = {6: 120.0, 7: 250.0, 11: 60.0}


def test_hot_pixels_and_background_and_scattered_light(sensor, proc):
    rng = np.random.default_rng(10)
    frames = [sim.render(sensor, TRUTH, rng, hot_pixels=300, gradient=8.0, patch=50.0) for _ in range(6)]
    res, _ = proc.process_series(frames)
    for j, a in TRUTH.items():
        assert res.coeff(j) == pytest.approx(a, abs=12), j


def test_saturation_is_flagged(sensor, proc):
    rng = np.random.default_rng(11)
    bright = sim.SimSensor(peak=600.0)
    res, _ = proc.process_series([sim.render(bright, TRUTH, rng) for _ in range(3)], saturation=255)
    assert "saturated" in res.flags and not res.ok


def test_faint_frames_are_measured_and_noted(sensor, proc):
    """Thin cloud or a shorter exposure than the calibration's: still measured, with a low_flux note."""
    rng = np.random.default_rng(12)
    res, _ = proc.process_series([sim.render(sensor, TRUTH, rng, transparency=0.15) for _ in range(5)])
    assert res.transparency == pytest.approx(0.15, abs=0.03)
    assert any(n.startswith("low_flux") for n in res.notes)
    for j, a in TRUTH.items():
        assert res.coeff(j) == pytest.approx(a, abs=15), j


def test_partly_clouded_pupil_drops_the_dim_lenslets(sensor, proc):
    rng = np.random.default_rng(18)
    frames = []
    for _ in range(3):
        f = sim.render(sensor, TRUTH, rng).astype(np.float32)
        f[:, : sensor.size // 2] = np.rint(f[:, : sensor.size // 2] * 0.1)     # half the pupil 10x dimmer
        frames.append(f)
    res, _ = proc.process_series(frames)
    assert res.n_lenslets_used < 0.7 * res.n_lenslets_calibrated
    assert "few_lenslets" in res.flags


def test_spots_beyond_dynamic_range_are_flagged(sensor, proc):
    rng = np.random.default_rng(13)
    res, _ = proc.process_series([sim.render(sensor, {7: 6000.0}, rng)])
    assert "spots_out_of_range" in res.flags


def test_partial_vignetting_degrades_gracefully(sensor, proc):
    rng = np.random.default_rng(14)
    res, _ = proc.process_series([sim.render(sensor, TRUTH, rng, pupil_shift=(1.0, 0.0)) for _ in range(6)])
    # A one-lenslet pupil shift loses edge lenslets; the low orders stay within ~10%
    assert res.n_lenslets_used < res.n_lenslets_calibrated
    assert res.coeff(7) == pytest.approx(250.0, rel=0.15)


def test_wrong_frame_size_raises(proc):
    with pytest.raises(ValueError):
        proc.process_series([np.zeros((100, 100), np.uint8)])


def test_no_light_gives_nan_and_a_flag_not_a_crash(sensor, proc, tmp_path, cal):
    from lfast_shwfs.display import quicklook
    rng = np.random.default_rng(15)
    frames = [sim.render(sensor, TRUTH, rng, transparency=0.0) for _ in range(2)]
    res, arr = proc.process_series(frames)
    assert "too_few_lenslets" in res.flags and not res.ok
    assert all(np.isnan(res.coeffs_nm))
    assert quicklook(res, arr, frames[-1], cal, tmp_path / "q.png").exists()


@pytest.mark.parametrize("j,amp", [(8, 1000.0), (8, 3000.0), (8, 4000.0), (8, 8000.0), (4, 8000.0), (11, 4000.0),
                                   (7, 20000.0)])
def test_large_aberrations_are_accurate_or_flagged_never_silently_wrong(sensor, proc, j, amp):
    rng = np.random.default_rng(16)
    res, _ = proc.process_series([sim.render(sensor, {j: amp}, rng) for _ in range(2)])
    accurate = abs(res.coeff(j) - amp) < 0.05 * amp
    assert accurate or not res.ok, (res.coeff(j), res.flags)


def test_pupil_shift_is_measured_and_compensated(sensor, proc):
    rng = np.random.default_rng(17)
    frames = [sim.render(sensor, TRUTH, rng, pupil_shift=(0.6, -0.4)) for _ in range(5)]
    res, _ = proc.process_series(frames, compensate_pupil=True)
    assert res.pupil_shift_lenslets == pytest.approx([0.6, -0.4], abs=0.1)
    assert "pupil_shift_compensated" in res.notes
    for j, a in TRUTH.items():
        assert res.coeff(j) == pytest.approx(a, abs=8), j


def test_pupil_shift_is_only_reported_by_default(sensor, proc):
    rng = np.random.default_rng(19)
    res, _ = proc.process_series([sim.render(sensor, TRUTH, rng, pupil_shift=(0.6, -0.4)) for _ in range(3)])
    assert "pupil_shift_detected" in res.notes and "pupil_shift_compensated" not in res.notes
    assert res.pupil_shift_lenslets == pytest.approx([0.6, -0.4], abs=0.1)
