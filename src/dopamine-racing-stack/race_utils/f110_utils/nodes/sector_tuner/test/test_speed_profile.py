import numpy as np

from sector_tuner.speed_profile import gradual_s_curve


def test_gradual_s_curve_is_symmetric_monotonic_and_flatter_than_cosine():
    progress = np.linspace(0.0, 1.0, 10001)
    weights = gradual_s_curve(progress)
    cosine = 0.5 - 0.5 * np.cos(np.pi * progress)

    assert weights[0] == 0.0
    assert weights[-1] == 1.0
    assert np.all(np.diff(weights) >= -1e-12)
    assert np.max(np.abs(weights + weights[::-1] - 1.0)) < 1e-12
    assert np.max(np.diff(weights)) < np.max(np.diff(cosine))


