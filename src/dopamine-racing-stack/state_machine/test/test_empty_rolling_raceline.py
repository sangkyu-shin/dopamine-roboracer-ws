from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from builtin_interfaces.msg import Time
from f110_msgs.msg import Wpnt
from std_msgs.msg import Header

from state_machine.state_machine_node import StateMachine
from state_machine.state_transitions import ObstacleTransition
from state_machine.states_types import StateType
from state_machine.states import GlobalTracking


def machine(enabled=True, state=StateType.TRAILING):
    points = [Wpnt(s_m=i * 0.1, vx_mps=3.0 + i) for i in range(4)]
    sm = NS(
        name='state_machine', measuring=False,
        rolling_empty_path_raceline_enabled=enabled,
        static_avoidance_wpnts=NS(wpnts=[]),
        cur_gb_wpnts=NS(is_init=True, list=points),
        cur_recovery_wpnts=NS(), cur_avoidance_wpnts=NS(),
        cur_static_avoidance_wpnts=NS(), cur_start_wpnts=NS(),
        num_glb_wpnts=4, cur_s=0.0, waypoints_dist=0.1, n_loc_wpnts=4,
        params=NS(recovery_static_obstacle_priority=True),
        cur_obstacles_in_interest=[NS(is_static=True)],
        dynamic_path_valid=False, static_overtaking_mode=True,
        cur_state=state, local_wpnts_src=state, force_gbtrack_state=False,
        cur_volt=12.0, volt_threshold=10.0, ftg_counter=60,
        behavior_strategy=NS(header=Header(), trailing_targets=[object()]),
        get_logger=Mock(), now_sec=lambda: 10.0,
        get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: Time())),
        _handle_momentary_params=Mock(), update_waypoints=Mock(),
        _expire_unused_ot_cache=Mock(), _check_only_ftg_zone=lambda: False,
        _check_racing_gap_request=lambda: False,
        _check_rolling_path_search_request=lambda: False,
        _check_racing_gap_rejoin_path=lambda: False,
        _update_racing_gap_latch=lambda _: False,
        _clear_racing_gap_latch=Mock(), get_overtaking_target=lambda: [],
        _check_free_frenet=lambda _: False,
        check_ot_cloest_target=Mock(),
        get_farthest_target=lambda src: ([NS(x_m=0.0, y_m=0.0)], src),
        visualize_state=Mock(), _pub_local_wpnts=Mock(),
    )
    sm._check_empty_rolling_raceline = lambda: StateMachine._check_empty_rolling_raceline(sm)
    sm._check_overtaking_mode = lambda: sm.dynamic_path_valid
    sm._check_static_overtaking_mode = lambda: bool(sm.static_avoidance_wpnts.wpnts)
    sm.state_transitions = {state: lambda _: ObstacleTransition(sm, True) for state in StateType}
    sm.states = {StateType.GB_TRACK: GlobalTracking,
                 StateType.OVERTAKE: lambda _: [Wpnt(vx_mps=1.5)]}
    for name in ('behavior_strategy_pub', 'static_avoidance_active_pub',
                 'state_pub', 'overtaking_marker_pub', 'trailing_marker_pub'):
        setattr(sm, name, Mock())
    return sm


@pytest.mark.parametrize('previous', [StateType.TRAILING, StateType.FTGONLY,
                                    StateType.RACING_GAP, StateType.ROLLING_SEARCH,
                                    StateType.OVERTAKE, StateType.GB_TRACK])
def test_empty_output_uses_raceline_without_trailing_or_speed_rewrite(previous):
    sm = machine(state=previous)
    StateMachine.loop(sm)
    assert sm.cur_state == sm.local_wpnts_src == StateType.GB_TRACK
    assert sm.behavior_strategy.state == StateType.GB_TRACK.value
    assert not sm.behavior_strategy.trailing_targets
    assert not sm.static_overtaking_mode
    assert sm.ftg_counter == 0
    sm._clear_racing_gap_latch.assert_called_once()
    sm.check_ot_cloest_target.assert_not_called()
    assert sm.behavior_strategy.local_wpnts == sm.cur_gb_wpnts.list
    assert [w.vx_mps for w in sm.behavior_strategy.local_wpnts] == [3., 4., 5., 6.]


def test_disabled_mode_preserves_obstacle_trailing():
    sm = machine(enabled=False)
    StateMachine.loop(sm)
    assert sm.cur_state == StateType.TRAILING
    assert sm.behavior_strategy.trailing_targets


@pytest.mark.parametrize('source', ['static', 'dynamic'])
def test_new_avoidance_path_releases_raceline_fallback(source):
    sm = machine()
    StateMachine.loop(sm)
    if source == 'static':
        sm.static_avoidance_wpnts.wpnts = [Wpnt()]
    else:
        sm.dynamic_path_valid = True
    StateMachine.loop(sm)
    assert sm.cur_state == StateType.OVERTAKE


def test_startup_and_missing_global_path_are_not_explicit_empty_results():
    sm = machine()
    sm.static_avoidance_wpnts = None
    assert not sm._check_empty_rolling_raceline()
    sm.static_avoidance_wpnts = NS(wpnts=[])
    sm.cur_gb_wpnts.is_init = False
    assert not sm._check_empty_rolling_raceline()
    sm.cur_gb_wpnts.is_init = True
    sm.num_glb_wpnts = 0
    assert not sm._check_empty_rolling_raceline()
