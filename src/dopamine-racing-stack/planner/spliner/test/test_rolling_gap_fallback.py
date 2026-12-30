from spliner.rolling_static_avoidance_node import RollingStaticAvoidancePlanner
from types import SimpleNamespace


def required(seed, candidates, fallback_enabled):
    return RollingStaticAvoidancePlanner._requires_gap_fallback(
        seed, candidates, fallback_enabled)


def test_racing_gap_requires_attempted_but_failed_rolling_plan():
    obstacle_seed = object()

    assert required(obstacle_seed, [], False)
    assert not required(None, [], False)  # no obstacle / no planning attempt
    assert not required(obstacle_seed, [object()], False)  # valid rolling path
    assert not required(obstacle_seed, [], True)  # static-score fallback selected


def test_gap_episode_forward_progress_handles_track_wrap():
    delta = RollingStaticAvoidancePlanner._forward_progress_delta(47.9, 0.2, 48.1)
    assert abs(delta - 0.4) < 1e-9
    assert RollingStaticAvoidancePlanner._forward_progress_delta(10.0, 9.8, 48.1) < 0.0


def test_false_empty_mode_uses_search_instead_of_gap_when_enabled():
    obstacle_seed = object()
    assert RollingStaticAvoidancePlanner._empty_path_policy(
        obstacle_seed, False, True) == (False, True)
    assert RollingStaticAvoidancePlanner._empty_path_policy(
        obstacle_seed, False, False) == (True, False)
    assert RollingStaticAvoidancePlanner._empty_path_policy(
        obstacle_seed, True, True) == (False, False)


def test_search_window_preserves_braking_distance_at_high_speed():
    distance = RollingStaticAvoidancePlanner._search_entry_distance
    assert distance(1.5, 2.5, 0.25, 3.0, 0.55) == 2.5
    assert distance(5.0, 2.5, 0.25, 3.0, 0.55) > 5.9
    assert distance(float('nan'), 2.5, 0.25, 3.0, 0.55) == float('inf')


def test_search_delays_far_empty_but_stays_active_after_deceleration():
    messages = []
    params = dict(rolling_static_score_fallback_on_empty=False,
                  rolling_search_entry_distance_m=2.5,
                  rolling_search_reaction_time_sec=0.25,
                  rolling_search_deceleration_mps2=3.0,
                  rolling_search_stop_margin_m=0.55)
    planner = SimpleNamespace(
        _path_search_active=False,
        _speed=lambda: 1.5,
        _search_entry_distance=RollingStaticAvoidancePlanner._search_entry_distance,
        get_parameter=lambda key: SimpleNamespace(value=params[key]),
        path_search_pub=SimpleNamespace(publish=lambda msg: messages.append(msg.data)),
    )
    publish = RollingStaticAvoidancePlanner._publish_path_search
    publish(planner, True, 6.0)
    publish(planner, True, 2.4)
    publish(planner, True, 3.0)  # threshold/track variation must not undo slowing
    publish(planner, False)  # valid path / episode end clears the latch
    publish(planner, True, 6.0)
    publish(planner, True)  # invalid active path must slow without distance gate
    assert messages == [False, True, True, False, False, True]
