"""Short local routes must not poison the controller's curvature/state with NaN."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from controller.combined.src.Controller import Controller
from frenet_conversion.frenet_converter import FrenetConverter


@pytest.fixture
def recorded():
    return json.loads((Path(__file__).parent / 'data' /
                       'local_raceline_short_path.json').read_text())


def assert_finite_output(output):
    # Commands, lookahead point/distance, curvature and predicted pose all feed
    # either the simulator or the next control cycle.
    for value in output:
        assert np.all(np.isfinite(value))


@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_recorded_partial_route_keeps_commands_and_next_cycles_finite(recorded):
    reference = np.asarray(recorded['reference_xy'])
    controller = Controller(
        **recorded['parameters'],
        converter=FrenetConverter(reference[:, 0], reference[:, 1]))
    waypoints = np.asarray(recorded['waypoints'])
    position = np.asarray(recorded['position'])
    assert len(waypoints) == 11
    assert controller.nearest_waypoint(position[0, :2], waypoints[:, :2]) == 1

    for _ in range(3):
        output = controller.main_loop(
            recorded['state'], position, waypoints, recorded['speed'], None,
            np.asarray(recorded['frenet']), np.zeros(5), recorded['track_length'])
        assert_finite_output(output)
        assert 0.0 < output[0] <= max(waypoints[:, 2])


def straight_route_controller(recorded):
    converter = SimpleNamespace(get_frenet=lambda x, y: (np.asarray(x), np.asarray(y)))
    return Controller(**recorded['parameters'], converter=converter)


def route(count, speed):
    waypoints = np.zeros((count, 9))
    waypoints[:, 0] = np.arange(count) * .15
    waypoints[:, 2] = speed
    waypoints[:, 3:5] = 1.
    waypoints[:, 5] = np.linspace(-.2, .4, count)
    return waypoints


def run_straight(controller, waypoints, nearest):
    return controller.main_loop(
        'GB_TRACK', np.array([[waypoints[nearest, 0], 0., 0.]]), waypoints,
        1., None, np.array([waypoints[nearest, 0], 0., 1., 0.]), np.zeros(5), 100.)


@pytest.mark.parametrize('remaining', [1, 2, 3, 9, 10])
@pytest.mark.parametrize('target_speed', [0., 2.])
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_short_tail_updates_curvature_and_preserves_stop(
        recorded, remaining, target_speed):
    controller = straight_route_controller(recorded)
    controller.curvature_waypoints = 99.  # Must not retain the previous path's curvature.
    waypoints = route(remaining + 1, target_speed)
    output = run_straight(controller, waypoints, nearest=1)
    assert_finite_output(output)
    assert output[7] == pytest.approx(np.mean(np.abs(waypoints[1:, 5])))
    if target_speed == 0.:
        assert output[0] == 0.
    else:
        assert output[0] > 0.


@pytest.mark.parametrize('remaining', [11, 15, 20, 30])
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_existing_nonempty_preview_is_preserved(recorded, remaining):
    controller = straight_route_controller(recorded)
    waypoints = route(remaining + 1, 2.)
    output = run_straight(controller, waypoints, nearest=1)
    assert_finite_output(output)
    # The legacy preview begins 10 points ahead, even when only part of that
    # window exists. Keep its value for ordinary race paths.
    expected = np.mean(np.abs(waypoints[11:21, 5]))
    assert output[7] == pytest.approx(expected)
