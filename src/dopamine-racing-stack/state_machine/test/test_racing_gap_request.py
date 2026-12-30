from types import SimpleNamespace

from state_machine.state_machine_node import StateMachine
from state_machine.states_types import StateType


def fake_machine(*, enabled=True, requested=True, age=0.0, static=True):
    now = 10.0
    obstacle = SimpleNamespace(is_static=static)
    return SimpleNamespace(
        racing_gap_fallback_enabled=enabled,
        rolling_gap_requested=requested,
        rolling_gap_request_stamp=now - age,
        rolling_gap_request_timeout_sec=0.20,
        cur_obstacles_in_interest=[obstacle],
        now_sec=lambda: now,
    )


def check(machine):
    return StateMachine._check_racing_gap_request(machine)


def test_requires_fresh_lidar_validated_request_without_tracker_delay():
    assert check(fake_machine())
    assert check(fake_machine(static=False))
    assert not check(fake_machine(age=0.21))
    assert not check(fake_machine(requested=False))
    assert not check(fake_machine(enabled=False))


def latch_machine(*, now=10.0, active=False, entered=0.0, clear_since=float("-inf"),
                  rejoin_ready=False):
    return SimpleNamespace(
        racing_gap_latch_enabled=True,
        racing_gap_latch_active=active,
        racing_gap_latch_entered_sec=entered,
        racing_gap_rejoin_clear_since=clear_since,
        racing_gap_min_hold_sec=1.0,
        racing_gap_release_clear_sec=0.75,
        now_sec=lambda: now,
        _check_racing_gap_rejoin_ready=lambda: rejoin_ready,
    )


def update_latch(machine, request):
    return StateMachine._update_racing_gap_latch(machine, request)


def test_gap_latch_survives_transient_false_request_until_safe_rejoin():
    machine = latch_machine(active=True, entered=9.5, rejoin_ready=True)
    assert update_latch(machine, False)  # minimum hold time has not elapsed

    machine = latch_machine(active=True, entered=8.0, rejoin_ready=False)
    assert update_latch(machine, False)  # off-raceline or raceline still blocked

    machine = latch_machine(active=True, entered=8.0, rejoin_ready=True)
    assert update_latch(machine, False)  # starts the continuous-clear timer
    assert machine.racing_gap_rejoin_clear_since == 10.0


def test_gap_latch_releases_only_after_continuous_safe_rejoin_window():
    machine = latch_machine(
        active=True, entered=8.0, clear_since=9.0, rejoin_ready=True,
    )
    assert not update_latch(machine, False)
    assert not machine.racing_gap_latch_active


def test_gap_latch_entry_resets_rejoin_timer():
    machine = latch_machine(active=False, clear_since=9.0, rejoin_ready=True)
    assert update_latch(machine, True)
    assert machine.racing_gap_latch_active
    assert machine.racing_gap_latch_entered_sec == 10.0
    assert machine.racing_gap_rejoin_clear_since == float("-inf")


def rejoin_machine(*, active=True, age=0.0, entered=8.0, path_valid=True):
    now = 10.0
    return SimpleNamespace(
        rolling_gap_rejoin_active=active,
        rolling_gap_rejoin_stamp=now - age,
        rolling_gap_request_timeout_sec=0.20,
        racing_gap_latch_entered_sec=entered,
        static_avoidance_wpnts=object(),
        cur_static_avoidance_wpnts=object(),
        static_overtaking_mode=False,
        now_sec=lambda: now,
        _check_latest_wpnts=lambda source, current: path_valid,
        _check_free_frenet=lambda current: path_valid,
    )


def test_gap_rejoin_requires_fresh_signal_and_fresh_nonempty_path():
    machine = rejoin_machine()
    assert StateMachine._check_racing_gap_rejoin_path(machine)
    assert machine.static_overtaking_mode

    assert not StateMachine._check_racing_gap_rejoin_path(
        rejoin_machine(active=False))
    assert not StateMachine._check_racing_gap_rejoin_path(
        rejoin_machine(age=0.21))
    assert not StateMachine._check_racing_gap_rejoin_path(
        rejoin_machine(path_valid=False))


def test_gap_rejoin_rejects_signal_older_than_current_gap_episode():
    assert not StateMachine._check_racing_gap_rejoin_path(
        rejoin_machine(age=0.10, entered=9.95))


def rolling_priority_machine(*, enabled=True, fresh=False, committed=False,
                             on_spline=True, collision_free=True):
    current = SimpleNamespace(is_init=committed)
    return SimpleNamespace(
        rolling_path_priority_over_gap=enabled,
        static_avoidance_wpnts=object(),
        cur_static_avoidance_wpnts=current,
        cur_state=StateType.OVERTAKE if committed else StateType.GB_TRACK,
        static_overtaking_mode=committed,
        _check_latest_wpnts=lambda source, cached: fresh,
        _check_on_spline=lambda cached: on_spline,
        _check_free_frenet=lambda cached: collision_free,
    )


def test_fresh_rolling_path_has_priority_over_gap_request():
    machine = rolling_priority_machine(fresh=True)
    assert StateMachine._check_rolling_path_priority(machine)
    assert machine.static_overtaking_mode


def test_committed_rolling_path_survives_empty_update_while_still_valid():
    machine = rolling_priority_machine(committed=True)
    assert StateMachine._check_rolling_path_priority(machine)


def test_committed_rolling_path_releases_when_ended_or_blocked():
    assert not StateMachine._check_rolling_path_priority(
        rolling_priority_machine(committed=True, on_spline=False)
    )
    assert not StateMachine._check_rolling_path_priority(
        rolling_priority_machine(committed=True, collision_free=False)
    )
    assert not StateMachine._check_rolling_path_priority(
        rolling_priority_machine(enabled=False, fresh=True)
    )


def test_rolling_search_request_requires_opt_in_true_and_fresh_message():
    now = 10.0
    machine = SimpleNamespace(
        rolling_empty_path_search_enabled=True,
        rolling_path_search_requested=True,
        rolling_path_search_stamp=9.9,
        rolling_gap_request_timeout_sec=0.20,
        now_sec=lambda: now,
    )
    assert StateMachine._check_rolling_path_search_request(machine)
    machine.rolling_path_search_stamp = 9.7
    assert not StateMachine._check_rolling_path_search_request(machine)
    machine.rolling_path_search_stamp = 10.0
    machine.rolling_empty_path_search_enabled = False
    assert not StateMachine._check_rolling_path_search_request(machine)
