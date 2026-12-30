from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import pytest
import numpy as np
from nav_msgs.msg import OccupancyGrid

from spliner.dynamic_rolling_avoidance_node import DynamicRollingAvoidancePlanner
from spliner.rolling_static_avoidance_node import RollingStaticAvoidancePlanner
from spliner.rolling_wall_guard import RollingWallGuard


class PlannerHarness:
    """Run the real planning loop with controlled geometry and captured output."""

    def __init__(self, fallback, search=False):
        self.params = {
            'rolling_static_score_fallback_on_empty': fallback,
            'rolling_empty_path_search_enabled': search,
            'rolling_gap_return_spline_enabled': False,
            'rolling_relaxed_margin_fallback': False,
            'score_collision_margin_m': 0.1,
        }
        self.measuring = False
        self.cur_s = self.cur_d = 0.0
        self.gb_max_s = 100.0
        self.gb_scaled_wpnts = SimpleNamespace(wpnts=[object()])
        self.obs_in_interest = SimpleNamespace(s_center=1.0, size=0.3)
        self._active_candidate = None
        self._gap_escape_active = False
        self._rolling_last_side = ''
        self._path_search_active = False
        self._speed = lambda: 0.0
        self._rolling_front_static_obstacles = lambda *_, **__: []
        self._initial_seed = lambda *_: self.obs_in_interest
        self._score_clearances = lambda *_: [0.3]
        self._make_rolling_candidate = Mock(return_value=None)
        self._make_static_score_fallback_candidates = Mock(return_value=[])
        self._candidate_scan_blocked = Mock(return_value=False)
        self._publish_candidate = Mock()
        self._delete_markers = Mock()
        self._log_replan = Mock()
        for name in ('gap_fallback_pub', 'gap_rejoin_pub', 'gap_stop_pub',
                     'path_search_pub', 'evasion_pub', 'mrks_pub'):
            setattr(self, name, Mock())

    def get_parameter(self, name):
        return SimpleNamespace(value=self.params[name])

    def get_logger(self):
        return Mock()


class DynamicPlannerHarness(PlannerHarness, DynamicRollingAvoidancePlanner):
    pass


class StaticPlannerHarness(PlannerHarness, RollingStaticAvoidancePlanner):
    pass


@pytest.fixture(params=[StaticPlannerHarness, DynamicPlannerHarness])
def planner_type(request):
    return request.param


@pytest.mark.parametrize('search', [False, True])
def test_empty_score_fallback_never_requests_gap_or_search(planner_type, search):
    planner = planner_type(fallback=True, search=search)
    planner.loop()
    planner._make_static_score_fallback_candidates.assert_called_once()
    assert not planner.gap_fallback_pub.publish.call_args.args[0].data
    assert not planner.path_search_pub.publish.call_args.args[0].data
    assert not planner.evasion_pub.publish.call_args.args[0].wpnts


def test_score_fallback_path_is_still_published(planner_type):
    planner = planner_type(fallback=True)
    candidate = {'side': 'left', 'score': 1.0}
    planner._make_static_score_fallback_candidates.return_value = [candidate]
    planner.loop()
    planner._publish_candidate.assert_called_once_with(
        candidate, planner.gb_scaled_wpnts.wpnts, remember=False)
    assert not planner.gap_fallback_pub.publish.call_args.args[0].data
    assert not planner.path_search_pub.publish.call_args.args[0].data


@pytest.mark.parametrize('branch', ['selected', 'active', 'raceline'])
def test_scan_blocked_path_does_not_request_gap(planner_type, branch):
    planner = planner_type(fallback=True)
    planner._make_static_score_fallback_candidates.return_value = [
        {'side': 'left', 'score': 1.0}]
    if branch == 'active':
        planner._active_candidate = {'return_end_s': 10.0}
        planner._remaining_candidate = lambda *_: (object(), 0.0)
        planner._first_conflict = lambda *_: (None, 0.0)
        planner._candidate_tracking_error = lambda *_: 0.0
        planner.params['rolling_path_tracking_tolerance_m'] = 0.2
    elif branch == 'raceline':
        planner.obs_in_interest = None
        planner._rolling_vehicle_has_moved = True
        planner._raceline_scan_candidate = lambda *_: object()
    planner._candidate_scan_blocked.return_value = True
    planner.loop()
    planner._publish_candidate.assert_not_called()
    assert not planner.gap_fallback_pub.publish.call_args.args[0].data
    assert not planner.path_search_pub.publish.call_args.args[0].data
    assert not planner.gap_stop_pub.publish.call_args.args[0].data
    assert not planner.evasion_pub.publish.call_args.args[0].wpnts


def test_false_mode_preserves_existing_empty_path_gap_request(planner_type):
    planner = planner_type(fallback=False)
    planner.loop()
    planner._make_static_score_fallback_candidates.assert_not_called()
    assert planner.gap_fallback_pub.publish.call_args.args[0].data
    assert not planner.path_search_pub.publish.call_args.args[0].data


@pytest.mark.parametrize('fallback', [False, True])
def test_publishers_gate_requests_and_clear_search_latch(planner_type, fallback):
    planner = planner_type(fallback=fallback)
    planner._path_search_active = True
    planner._publish_gap_fallback(True)
    planner._publish_path_search(True)
    assert planner.gap_fallback_pub.publish.call_args.args[0].data == (not fallback)
    assert planner.path_search_pub.publish.call_args.args[0].data == (not fallback)
    assert planner._path_search_active == (not fallback)


@pytest.mark.parametrize('guard_enabled', [False, True])
def test_wall_filter_changes_only_path_output_in_score_mode(planner_type, guard_enabled):
    planner = planner_type(fallback=True, search=True)
    planner.width_car = 0.3
    planner.params['rolling_boundary_margin_m'] = 0.0
    planner.gb_scaled_wpnts.wpnts = [SimpleNamespace(d_left=2.0, d_right=2.0)]
    candidate = dict(points=np.array([[0.0, 0.0], [1.0, 0.0]]),
                     d=np.zeros(2), indices=np.zeros(2, dtype=int),
                     side='left', score=1.0)
    planner._wall_guard = None
    if guard_enabled:
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.info.resolution = 0.1
        msg.info.width = msg.info.height = 100
        msg.info.origin.position.x = msg.info.origin.position.y = -5.0
        msg.info.origin.orientation.w = 1.0
        data = np.zeros((100, 100), dtype=np.int8)
        data[:, 55] = 100  # Wall at x=0.5, between free path endpoints.
        msg.data = data.ravel().tolist()
        planner._wall_guard = RollingWallGuard()
        planner._wall_guard.update_map(msg)
    planner._make_candidate = lambda *_: planner._guard_wall_candidate(
        candidate, planner.gb_scaled_wpnts.wpnts)
    planner._make_static_score_fallback_candidates.side_effect = lambda *args: (
        RollingStaticAvoidancePlanner._make_static_score_fallback_candidates(planner, *args))

    planner.loop()

    if guard_enabled:
        planner._publish_candidate.assert_not_called()
        assert not planner.evasion_pub.publish.call_args.args[0].wpnts
    else:
        planner._publish_candidate.assert_called_once_with(
            candidate, planner.gb_scaled_wpnts.wpnts, remember=False)
        planner.evasion_pub.publish.assert_not_called()
    for publisher in (planner.gap_fallback_pub, planner.path_search_pub,
                      planner.gap_stop_pub, planner.gap_rejoin_pub):
        assert not publisher.publish.call_args.args[0].data


def test_rolling_wrapper_forwards_shared_mode_to_dynamic_node_after_yaml():
    repo = Path(__file__).resolve().parents[3]
    launch_dir = repo / 'stack_master' / 'launch'
    wrapper = ET.parse(launch_dir / 'race_static_rolling_replan.launch.xml').getroot()
    forwarding = wrapper.find(
        "./group/include/arg[@name='dynamic_static_score_fallback_on_empty']")
    assert forwarding.attrib['value'] == '$(var rolling_static_score_fallback_on_empty)'
    race = ET.parse(launch_dir / 'race_runtime.launch.xml').getroot()
    assert race.find("./arg[@name='dynamic_static_score_fallback_on_empty']").attrib['default'] == 'false'
    node = race.find("./group/node[@name='dynamic_avoidance_planner']")
    params = list(node.findall('param'))
    override = node.find("./param[@name='rolling_static_score_fallback_on_empty']")
    assert override.attrib['value'] == '$(var dynamic_static_score_fallback_on_empty)'
    assert params.index(override) > max(i for i, param in enumerate(params) if 'from' in param.attrib)
