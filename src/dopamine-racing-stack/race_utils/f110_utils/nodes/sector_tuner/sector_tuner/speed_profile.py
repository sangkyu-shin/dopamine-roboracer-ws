"""Pure distance-domain helpers for sector speed-profile generation."""

import numpy as np


def gradual_s_curve(progress):
    """Return a low-peak-slope S-curve for a normalized transition.

    The slope is ramped with quintic smootherstep over the first and last
    quarter and held constant in the middle. Compared with a raised cosine,
    this makes the change less concentrated at the midpoint, while the first
    and second derivatives still join a constant sector continuously.
    """
    progress = np.asarray(np.clip(progress, 0.0, 1.0), dtype=float)
    ramp_fraction = 0.25
    peak_slope = 1.0 / (1.0 - ramp_fraction)

    def integrated_smootherstep(value):
        # Integral of 6u^5 - 15u^4 + 10u^3; H(0)=0 and H(1)=1/2.
        return value**6 - 3.0 * value**5 + 2.5 * value**4

    weight = np.empty_like(progress)
    entering = progress < ramp_fraction
    leaving = progress > 1.0 - ramp_fraction
    middle = ~(entering | leaving)

    entering_progress = progress[entering] / ramp_fraction
    weight[entering] = (
        peak_slope
        * ramp_fraction
        * integrated_smootherstep(entering_progress)
    )
    weight[middle] = peak_slope * (
        progress[middle] - 0.5 * ramp_fraction
    )
    leaving_progress = (1.0 - progress[leaving]) / ramp_fraction
    weight[leaving] = 1.0 - (
        peak_slope
        * ramp_fraction
        * integrated_smootherstep(leaving_progress)
    )
    return weight


