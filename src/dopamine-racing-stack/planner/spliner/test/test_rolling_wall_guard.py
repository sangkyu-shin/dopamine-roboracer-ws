import math
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from nav_msgs.msg import OccupancyGrid

from spliner.dynamic_rolling_avoidance_node import DynamicRollingAvoidancePlanner
from spliner.scored_static_avoidance_node import ScoredStaticAvoidancePlanner
from spliner.rolling_wall_guard import RollingWallGuard


def grid(data=None, yaw=0.0):
    msg = OccupancyGrid()
    data = np.zeros((120, 240), dtype=np.int8) if data is None else data
    msg.header.frame_id = 'map'
    msg.info.resolution = 0.05
    msg.info.width, msg.info.height = data.shape[1], data.shape[0]
    msg.info.origin.position.x = -1.0
    msg.info.origin.position.y = -3.0
    msg.info.origin.orientation.z = math.sin(yaw / 2)
    msg.info.origin.orientation.w = math.cos(yaw / 2)
    msg.data = data.flatten().tolist()
    return msg


def guard_with_map(data=None):
    guard = RollingWallGuard()
    guard.update_map(grid(data))
    return guard


def path(points):
    return dict(points=np.asarray(points), d=np.zeros(len(points)),
                indices=np.zeros(len(points), dtype=int))


def reason(guard, candidate):
    return guard.rejection_reason(candidate, [NS(d_left=2., d_right=2.)], .3, 0.)


def test_free_path_accepted_but_missing_map_fails_closed():
    candidate = path([[1., 0.], [2., 0.]])
    assert reason(guard_with_map(), candidate) is None
    assert 'map unavailable' in reason(RollingWallGuard(), candidate)


@pytest.mark.parametrize('occupancy', [100, -1, 50])
def test_wall_unknown_and_partial_occupancy_between_waypoints_are_rejected(occupancy):
    data = np.zeros((120, 240), dtype=np.int8)
    data[:, 50] = occupancy  # x=1.50, between two individually free endpoints
    assert 'wall/unknown' in reason(guard_with_map(data), path([[1., 0.], [2., 0.]]))


def test_car_width_is_checked_even_when_centerline_is_free():
    data = np.zeros((120, 240), dtype=np.int8)
    data[62, :] = 100  # wall y=0.10 crosses the car's half-width, not its center
    assert reason(guard_with_map(data), path([[1., 0.], [2., 0.]])) is not None


def test_map_edge_and_map_updates_are_checked():
    guard = guard_with_map()
    assert reason(guard, path([[-1.01, 0.], [1., 0.]])) == 'path outside map'
    candidate = path([[1., 0.], [2., 0.]])
    assert reason(guard, candidate) is None
    guard.update_map(grid(np.full((120, 240), 100, dtype=np.int8)))
    assert reason(guard, candidate) is not None


def test_rotated_map_origin_is_respected():
    guard = RollingWallGuard()
    guard.update_map(grid(yaw=math.pi / 2))
    # Local (2, 2) -> world (-3, -1), comfortably inside the rotated map.
    assert reason(guard, path([[-3., -1.], [-3., 0.]])) is None


class PlannerHarness(DynamicRollingAvoidancePlanner):
    """Exercise the real inherited rolling and single-target geometry."""

    def __init__(self, enabled, half_track=2.0):
        self._wall_guard = guard_with_map() if enabled else None
        self.cur_s = self.cur_d = 0.0
        self.gb_max_s = 20.0
        self.width_car = .3
        self.last_ot_side = self._rolling_last_side = ''
        self._active_candidate = None
        self._active_path_state = lambda: (0., 0.)
        self._approach_distance = lambda: 4.
        self._return_distance = lambda: 4.
        self._planning_horizon = lambda: 9.
        self._score_clearances = lambda *_: [.2, .3, .4]
        self.converter = NS(get_cartesian=lambda s, d: np.vstack((s, d)))
        self.map_filter = NS(is_point_inside=lambda *_: True)
        self.params = dict(
            score_return_distance=1.5, static_hold_l1_enabled=False,
            score_obstacle_weight=10., score_boundary_weight=4.,
            score_curvature_weight=2., score_deviation_weight=.35,
            score_outside_weight=30., score_switch_penalty=.75,
            rolling_boundary_margin_m=0., rolling_longitudinal_margin_m=.2,
            rolling_hold_buffer_m=.7, rolling_max_path_curvature=0.,
        )
        self.gb_scaled_wpnts = NS(wpnts=[
            NS(s_m=float(s), d_left=half_track, d_right=half_track)
            for s in np.arange(0., 20., .05)])

    def get_parameter(self, name):
        return NS(value=self.params[name])

    def get_logger(self):
        return Mock()


def obstacle():
    return NS(s_center=3., d_center=0., size=.3)


def test_original_six_out_of_bounds_fallbacks_rejected_only_with_guard():
    legacy = PlannerHarness(False, half_track=.25)
    guarded = PlannerHarness(True, half_track=.25)
    old = legacy._make_static_score_fallback_candidates(obstacle(), legacy.gb_scaled_wpnts.wpnts)
    assert len(old) == 6
    assert all(c['boundary_clearance'] < 0 for c in old)
    assert guarded._make_static_score_fallback_candidates(
        obstacle(), guarded.gb_scaled_wpnts.wpnts) == []


def test_disabled_guard_returns_exact_legacy_single_target_geometry():
    planner = PlannerHarness(False)
    args = (obstacle(), 'left', .3, planner.gb_scaled_wpnts.wpnts)
    original = ScoredStaticAvoidancePlanner._make_candidate(planner, *args)
    current = planner._make_candidate(*args)
    for key in original:
        np.testing.assert_equal(current[key], original[key])


@pytest.mark.parametrize('kind', ['rolling', 'fallback'])
def test_wall_rejected_in_both_geometry_paths_without_changing_valid_paths(kind):
    planner = PlannerHarness(False)
    waypoints = planner.gb_scaled_wpnts.wpnts

    def make():
        if kind == 'rolling':
            return planner._build_geometry([obstacle()], 'left', .3, waypoints)
        return planner._make_candidate(obstacle(), 'left', .3, waypoints)

    original = make()
    assert original is not None
    planner._wall_guard = guard_with_map()
    guarded = make()
    assert guarded is not None
    for key in ('points', 'd', 's', 'kappa', 'score'):
        np.testing.assert_equal(guarded[key], original[key])
    data = np.zeros((120, 240), dtype=np.int8)
    data[:, 50] = 100
    planner._wall_guard.update_map(grid(data))
    assert make() is None


def test_cached_rolling_suffix_rechecked_after_map_update():
    planner = PlannerHarness(True)
    candidate = planner._build_geometry([obstacle()], 'left', .3, planner.gb_scaled_wpnts.wpnts)
    assert candidate is not None
    assert planner._remaining_candidate(candidate)[0] is not None
    data = np.zeros((120, 240), dtype=np.int8)
    data[:, 50] = 100
    planner._wall_guard.update_map(grid(data))
    assert planner._remaining_candidate(candidate)[0] is None
