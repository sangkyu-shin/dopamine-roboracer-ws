"""Continuous local-route pursuit; the standard race default remains legacy."""

import numpy as np
import pytest

from controller.combined.src.Controller import Controller


def controller_at(x, y=0., enabled=True):
    c = Controller.__new__(Controller)
    c.interpolate_lookahead_enabled = enabled
    c.future_position = np.array([[x, y, 0.]])
    c.t_clip_min = .6
    return c


def test_target_moves_continuously_across_nearest_waypoint_change():
    points = np.column_stack([np.arange(20) * .15, np.zeros(20)])
    targets = []
    for x in (.0749, .0751, .1499, .1501, .2249, .2251):
        c = controller_at(x, .02)
        index = int(np.argmin(np.linalg.norm(points - c.future_position[0, :2], axis=1)))
        point = c.waypoint_at_distance_before_car(.6, points, index)
        np.testing.assert_allclose(point, [x + .6, 0.], atol=1e-10)
        targets.append(point[0])
    assert max(np.diff(targets)) < .075


def test_turn_target_uses_polyline_length_and_clamps_to_finite_tail():
    c = controller_at(.8)
    points = np.array([[0., 0.], [1., 0.], [1., 1.]])
    np.testing.assert_allclose(c.waypoint_at_distance_before_car(.6, points, 1), [1., .4])
    np.testing.assert_allclose(c.waypoint_at_distance_before_car(20., points, 1), [1., 1.])
    np.testing.assert_allclose(c.waypoint_at_distance_before_car(.6, points[-1:], 0), [1., 1.])


def test_duplicate_points_and_legacy_default_remain_finite_and_unchanged():
    c = controller_at(.1)
    duplicate = np.array([[0., 0.], [0., 0.], [1., 0.]])
    assert np.all(np.isfinite(c.waypoint_at_distance_before_car(.6, duplicate, 0)))
    c.interpolate_lookahead_enabled = False
    points = np.column_stack([np.arange(20) * .15, np.zeros(20)])
    # Preserve the pre-existing discrete selector when the opt-in is disabled.
    np.testing.assert_array_equal(c.waypoint_at_distance_before_car(.61, points, 0), points[4])
