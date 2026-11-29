import numpy as np

from neuro_py.behavior.kinematics import get_speed


def test_get_speed_returns_magnitude_for_1d_position() -> None:
    time = np.array([0.0, 1.0, 3.0, 6.0])
    position = -(time**2)

    speed = get_speed(position, time)

    np.testing.assert_allclose(speed, [1.0, 2.0, 6.0, 9.0])
