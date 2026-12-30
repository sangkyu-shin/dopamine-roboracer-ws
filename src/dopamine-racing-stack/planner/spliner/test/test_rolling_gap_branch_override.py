import math
import time
from types import SimpleNamespace

import numpy as np

from spliner.rolling_static_avoidance_node import RollingStaticAvoidancePlanner


PARAMS = {
    "rolling_gap_branch_override_enabled": True,
    "rolling_gap_scan_timeout_sec": 0.25,
    "rolling_gap_probe_min_m": 0.8,
    "rolling_gap_probe_max_m": 4.0,
    "rolling_gap_corridor_width_m": 0.55,
    "rolling_gap_block_margin_m": 0.20,
    "rolling_gap_front_fov_deg": 140.0,
    "rolling_gap_min_alternative_width_m": 0.55,
    "rolling_gap_min_alternative_clearance_m": 1.2,
    "rolling_gap_min_direction_separation_deg": 12.0,
    "rolling_gap_trigger_frames": 2,
}


def fake_planner(ranges):
    scan = SimpleNamespace(
        ranges=list(ranges),
        range_max=8.0,
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 180.0,
    )
    planner = SimpleNamespace(
        _latest_scan=scan,
        _latest_scan_monotonic=time.monotonic(),
        _gap_branch_blocked_frames=0,
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw=0.0,
        get_parameter=lambda name: SimpleNamespace(value=PARAMS[name]),
        _scan_ranges=RollingStaticAvoidancePlanner._scan_ranges,
        _free_scan_runs=RollingStaticAvoidancePlanner._free_scan_runs,
    )
    return planner


def check(planner):
    candidate = {"points": np.asarray([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])}
    return RollingStaticAvoidancePlanner._candidate_scan_blocked(planner, candidate)


def test_branch_override_requires_consecutive_blocked_frames_and_an_alternative_gap():
    ranges = np.full(181, 0.5)
    ranges[84:97] = 1.5       # rolling candidate direction is blocked before 3 m
    ranges[120:151] = 4.0     # vehicle-width alternative gap on the left
    planner = fake_planner(ranges)

    assert not check(planner)
    assert check(planner)


def test_branch_override_does_not_trigger_without_an_alternative_gap():
    ranges = np.full(181, 0.5)
    ranges[84:97] = 1.5
    planner = fake_planner(ranges)

    assert not check(planner)
    assert not check(planner)
    assert planner._gap_branch_blocked_frames == 0
