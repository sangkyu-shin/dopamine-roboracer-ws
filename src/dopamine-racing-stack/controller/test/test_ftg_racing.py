import math
from types import SimpleNamespace

import numpy as np

from controller.controller_manager import ControllerManager
from controller.ftg.ftg import FTG


ANGLE_MIN = math.radians(-50.0)
ANGLE_INCREMENT = math.radians(1.0)


def racing_ftg(**kwargs):
    defaults = dict(
        profile="racing",
        max_lidar_dist=6.0,
        max_speed=3.0,
        track_width=0.6,
        front_fov_deg=100.0,
        disp_thresh=0.5,
        bubble_m=0.30,
        racing_min_gap_width_m=0.45,
    )
    defaults.update(kwargs)
    return FTG(**defaults)


def process(ftg, ranges):
    return ftg.process_lidar(ranges, ANGLE_MIN, ANGLE_INCREMENT)


def test_racing_ftg_stops_when_no_gap_is_free():
    speed, steer = process(racing_ftg(), np.full(101, 0.20))

    assert speed == 0.0
    assert steer == 0.0


def test_racing_gap_waits_stopped_until_return_path_is_consumed():
    logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    manager = SimpleNamespace(
        name="controller_manager",
        _racing_gap_stop_required=True,
        get_logger=lambda: logger,
    )

    assert ControllerManager.racing_ftg_cycle(manager) == (0.0, 0.0)


def test_rolling_search_speed_is_capped_and_stops_near_obstacle():
    limit = ControllerManager._rolling_search_speed_limit
    assert math.isclose(limit(3.0, 3.0, 0.8, 1.5, 0.55), 0.8)
    assert 0.0 < limit(3.0, 1.0, 0.8, 1.5, 0.55) < 0.8
    assert limit(3.0, 0.55, 0.8, 1.5, 0.55) == 0.0
    assert limit(3.0, float('nan'), 0.8, 1.5, 0.55) == 0.0


def test_faster_search_preserves_near_obstacle_stop():
    limit = ControllerManager._rolling_search_speed_limit
    assert limit(4.0, 2.5, 1.5, 1.5, 0.55) == 1.5
    assert 0.0 < limit(4.0, 1.0, 1.5, 1.5, 0.55) < 1.5
    assert limit(4.0, 0.5, 1.5, 1.5, 0.55) == 0.0
    assert limit(0.0, 2.5, 1.5, 1.5, 0.55) == 0.0


def test_racing_ftg_uses_max_speed_in_open_forward_space():
    ftg = racing_ftg()
    speed, steer = process(ftg, np.full(101, 6.0))

    assert math.isclose(speed, 3.0)
    assert abs(steer) < math.radians(1.0)
    assert ftg.last_gap_valid


def test_racing_ftg_clearance_continuously_limits_speed():
    open_speed, _ = process(racing_ftg(), np.full(101, 6.0))
    close_speed, _ = process(racing_ftg(), np.full(101, 2.0))

    assert 0.0 < close_speed < open_speed


def test_racing_ftg_converts_gap_bearing_to_pure_pursuit_steering():
    ftg = racing_ftg(disp_thresh=10.0, bubble_m=0.01)
    ranges = np.full(101, 0.20)
    # A valid gap centred around +20 degrees.
    ranges[60:81] = 4.0
    _, steer = process(ftg, ranges)

    assert 0.0 < steer < math.radians(15.0)


def test_racing_ftg_gap_center_weight_avoids_chasing_deep_edge():
    ranges = np.full(101, 0.20)
    ranges[35:66] = np.linspace(2.0, 6.0, 31)

    edge_ftg = racing_ftg(disp_thresh=10.0, bubble_m=0.01)
    _, edge_steer = process(edge_ftg, ranges)

    centered_ftg = racing_ftg(
        disp_thresh=10.0,
        bubble_m=0.01,
        racing_clearance_weight=0.10,
        racing_forward_weight=0.0,
        racing_width_weight=0.0,
        racing_continuity_weight=0.0,
        racing_gap_center_weight=0.90,
    )
    _, centered_steer = process(centered_ftg, ranges)

    assert abs(centered_steer) < abs(edge_steer)
    assert abs(centered_steer) < math.radians(2.0)


def test_racing_ftg_goal_bias_turns_within_a_free_gap():
    ftg = racing_ftg(
        disp_thresh=10.0,
        bubble_m=0.01,
        racing_clearance_weight=0.0,
        racing_forward_weight=0.0,
        racing_width_weight=0.0,
        racing_continuity_weight=0.0,
        racing_gap_center_weight=0.20,
        racing_goal_weight=0.80,
    )
    ranges = np.full(101, 6.0)

    _, steer = ftg.process_lidar(
        ranges, ANGLE_MIN, ANGLE_INCREMENT,
        preferred_angle=math.radians(30.0),
    )

    assert steer > math.radians(5.0)


def test_racing_ftg_goal_bias_never_selects_a_blocked_ray():
    ftg = racing_ftg(
        disp_thresh=10.0,
        bubble_m=0.01,
        racing_clearance_weight=0.0,
        racing_forward_weight=0.0,
        racing_width_weight=0.0,
        racing_continuity_weight=0.0,
        racing_gap_center_weight=0.10,
        racing_goal_weight=0.90,
    )
    ranges = np.full(101, 0.20)
    ranges[10:41] = 4.0

    _, steer = ftg.process_lidar(
        ranges, ANGLE_MIN, ANGLE_INCREMENT,
        preferred_angle=math.radians(30.0),
    )

    assert steer < 0.0


def test_racing_ftg_can_attenuate_an_occluded_rejoin_goal():
    ftg = racing_ftg(
        disp_thresh=10.0,
        bubble_m=0.01,
        racing_clearance_weight=0.0,
        racing_forward_weight=0.0,
        racing_width_weight=0.0,
        racing_continuity_weight=0.0,
        racing_gap_center_weight=0.20,
        racing_goal_weight=0.80,
    )
    ranges = np.full(101, 6.0)

    _, steer = ftg.process_lidar(
        ranges, ANGLE_MIN, ANGLE_INCREMENT,
        preferred_angle=math.radians(30.0),
        preferred_weight_scale=0.0,
    )

    assert abs(steer) < math.radians(1.0)


def test_racing_ftg_mirrors_vehicle_frame_gaps_without_map_assumptions():
    left_ranges = np.full(101, 0.20)
    left_ranges[56:91] = np.linspace(3.0, 5.0, 35)
    right_ranges = left_ranges[::-1].copy()

    left_speed, left_steer = process(
        racing_ftg(disp_thresh=10.0, bubble_m=0.01), left_ranges)
    right_speed, right_steer = process(
        racing_ftg(disp_thresh=10.0, bubble_m=0.01), right_ranges)

    assert left_speed > 0.0
    assert math.isclose(left_speed, right_speed, rel_tol=1e-9)
    assert left_steer > 0.0
    assert math.isclose(left_steer, -right_steer, rel_tol=1e-9, abs_tol=1e-9)
