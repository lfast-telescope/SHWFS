import numpy as np
import pytest

from lfast_shwfs import Calibration, Processor, sim


@pytest.fixture(scope="session")
def sensor():
    return sim.SimSensor()


@pytest.fixture(scope="session")
def cal(sensor):
    rng = np.random.default_rng(100)
    return Calibration.from_frames(sim.series(sensor, {}, 4, rng))


@pytest.fixture(scope="session")
def proc(cal):
    return Processor(cal)
