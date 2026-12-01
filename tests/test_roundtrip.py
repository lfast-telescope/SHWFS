"""Synthetic truth in, coefficients out."""

import numpy as np
import pytest

from lfast_shwfs import Calibration, Processor, sim

TRUTH = {4: 150.0, 5: -80.0, 6: 120.0, 7: 250.0, 8: -180.0, 9: 40.0, 11: 60.0, 12: -30.0}


def tol(a):
    return max(6.0, 0.05 * abs(a))


def test_recovers_low_order_modes(sensor, proc):
    rng = np.random.default_rng(1)
    res, _ = proc.process_series(sim.series(sensor, TRUTH, 10, rng))
    assert res.ok, res.flags
    for j in range(4, 16):
        assert res.coeff(j) == pytest.approx(TRUTH.get(j, 0.0), abs=tol(TRUTH.get(j, 0.0))), j


def test_seeing_averages_out(sensor, proc):
    rng = np.random.default_rng(2)
    res, _ = proc.process_series(sim.series(sensor, TRUTH, 20, rng, seeing_tilt_arcsec=0.5, seeing_nm=30))
    for j in (4, 5, 6, 7, 8, 11):
        # 20 frames of 30 nm rms seeing per mode: ~7 nm standard error, plus sensor noise
        assert res.coeff(j) == pytest.approx(TRUTH[j], abs=25.0), j
    assert res.coeffs_frame_std_nm[res.noll.index(7)] > 15          # per-frame scatter is reported


def test_similarity_zero_point_keeps_coma_absolute_but_defocus_relative(sensor):
    rng = np.random.default_rng(3)
    aberrated = {4: 200.0, 7: 300.0, 6: 150.0}
    cal = Calibration.from_frames(sim.series(sensor, aberrated, 4, rng), zero_point="similarity")
    res, _ = Processor(cal).process_series(sim.series(sensor, aberrated, 6, rng))
    assert res.coeff(4) == pytest.approx(0.0, abs=8)                 # defocus absorbed by the zero point
    assert res.coeff(7) == pytest.approx(300.0, abs=15)               # coma still measured
    assert res.coeff(6) == pytest.approx(150.0, abs=10)               # and astigmatism


def test_reference_zero_point_is_fully_relative(sensor):
    rng = np.random.default_rng(4)
    base = {7: 300.0, 11: 80.0}
    cal = Calibration.from_frames(sim.series(sensor, base, 4, rng), zero_point="reference")
    res, _ = Processor(cal).process_series(sim.series(sensor, {7: 340.0, 11: 80.0, 5: 50.0}, 6, rng))
    assert res.coeff(7) == pytest.approx(40.0, abs=8)
    assert res.coeff(5) == pytest.approx(50.0, abs=8)
    assert res.coeff(11) == pytest.approx(0.0, abs=8)


def test_push_pull_difference_cancels_static_errors(sensor):
    """(push - pull)/2 recovers a mode even when the calibration and the static wavefront are wrong."""
    rng = np.random.default_rng(5)
    static = {4: 120.0, 6: -90.0, 7: 200.0, 11: 70.0}
    cal = Calibration.from_frames(sim.series(sensor, {5: 60.0}, 4, rng), zero_point="reference")
    p = Processor(cal)
    poke = {12: 50.0, 7: 25.0}
    push, _ = p.process_series(sim.series(sensor, {k: static.get(k, 0) + poke.get(k, 0) for k in {*static, *poke}}, 8, rng))
    pull, _ = p.process_series(sim.series(sensor, {k: static.get(k, 0) - poke.get(k, 0) for k in {*static, *poke}}, 8, rng))
    diff = {j: (push.coeff(j) - pull.coeff(j)) / 2 for j in push.noll}
    assert diff[12] == pytest.approx(50.0, abs=5)
    assert diff[7] == pytest.approx(25.0, abs=5)
    assert abs(diff[4]) < 5 and abs(diff[6]) < 5 and abs(diff[11]) < 5


def test_zonal_and_modal_agree(sensor, proc):
    rng = np.random.default_rng(6)
    res, arr = proc.process_series(sim.series(sensor, TRUTH, 6, rng))
    assert res.rms_nm["zonal_minus_piston_tip_tilt"] == pytest.approx(res.rms_nm["minus_piston_tip_tilt"], rel=0.1)


def test_similarity_zero_point_reads_zero_tip_tilt_defocus_on_calibration_frames(sensor):
    """A lattice fit alone would leave coma's mean gradient in tip and spherical's in defocus."""
    rng = np.random.default_rng(7)
    aberrated = {7: 400.0, 8: -300.0, 11: 200.0, 6: -250.0}
    frames = sim.series(sensor, aberrated, 4, rng)
    cal = Calibration.from_frames(frames, zero_point="similarity")
    res, _ = Processor(cal).process_series(frames)
    for j in (2, 3, 4):
        assert abs(res.coeff(j)) < 3, (j, res.coeff(j))
    for j, a in aberrated.items():
        assert res.coeff(j) == pytest.approx(a, abs=8), j
