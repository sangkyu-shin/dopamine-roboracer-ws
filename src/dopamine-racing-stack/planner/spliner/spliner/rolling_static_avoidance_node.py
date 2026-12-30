#!/usr/bin/env python3
"""Continuously repair a static-obstacle avoidance and rejoin trajectory."""

import copy
import time

import numpy as np
import rclpy
import trajectory_planning_helpers as tph
from f110_msgs.msg import OTWpntArray
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import Bool, Float32
from visualization_msgs.msg import Marker, MarkerArray

from spliner.scored_static_avoidance_node import ScoredStaticAvoidancePlanner
from spliner.rolling_wall_guard import RollingWallGuard


class RollingStaticAvoidancePlanner(ScoredStaticAvoidancePlanner):
    """Keep a safe active path and repair its unexecuted suffix on conflicts."""

    def __init__(self):
        self._active_candidate = None
        self._rolling_last_side = ""
        self._last_replan_log_time = 0.0
        self._latest_scan = None
        self._latest_scan_monotonic = float("-inf")
        self._gap_branch_blocked_frames = 0
        self._rolling_vehicle_has_moved = False
        self._gap_escape_active = False
        self._gap_rejoin_active = False
        self._gap_last_s = None
        self._gap_progress_m = 0.0
        self._gap_pass_distance_m = float("inf")
        self._path_search_active = False
        super().__init__()

        self.declare_parameter("rolling_preview_time_sec", 2.5)
        self.declare_parameter("rolling_horizon_min_m", 12.0)
        self.declare_parameter("rolling_horizon_max_m", 30.0)
        self.declare_parameter("rolling_approach_time_sec", 1.2)
        self.declare_parameter("rolling_approach_min_m", 4.0)
        self.declare_parameter("rolling_approach_max_m", 12.0)
        self.declare_parameter("rolling_return_time_sec", 1.4)
        self.declare_parameter("rolling_return_min_m", 4.0)
        self.declare_parameter("rolling_return_max_m", 12.0)
        self.declare_parameter("rolling_hold_buffer_m", 0.6)
        self.declare_parameter("rolling_longitudinal_margin_m", 0.20)
        self.declare_parameter("rolling_max_expansions", 8)
        self.declare_parameter("rolling_rejoin_tolerance_m", 0.08)
        self.declare_parameter("rolling_path_tracking_tolerance_m", 0.30)
        self.declare_parameter("rolling_start_slope_limit", 0.60)
        self.declare_parameter("rolling_start_curvature_limit", 1.50)
        self.declare_parameter("rolling_side_switch_penalty", 2.0)
        self.declare_parameter("rolling_max_path_curvature", 0.0)
        self.declare_parameter("rolling_boundary_margin_m", 0.0)
        self.declare_parameter("rolling_relaxed_margin_fallback", True)
        self.declare_parameter("rolling_static_score_fallback_on_empty", False)
        # Opt-in branch escape for the dedicated GAP-only wrapper. Disabled by
        # default so race_static_rolling_replan.launch.xml is unchanged.
        self.declare_parameter("rolling_gap_branch_override_enabled", False)
        self.declare_parameter("rolling_gap_scan_timeout_sec", 0.25)
        self.declare_parameter("rolling_gap_probe_min_m", 0.8)
        self.declare_parameter("rolling_gap_probe_max_m", 4.0)
        self.declare_parameter("rolling_gap_corridor_width_m", 0.55)
        self.declare_parameter("rolling_gap_block_margin_m", 0.20)
        self.declare_parameter("rolling_gap_front_fov_deg", 140.0)
        self.declare_parameter("rolling_gap_min_alternative_width_m", 0.55)
        self.declare_parameter("rolling_gap_min_alternative_clearance_m", 1.2)
        self.declare_parameter("rolling_gap_min_direction_separation_deg", 12.0)
        self.declare_parameter("rolling_gap_trigger_frames", 3)
        self.declare_parameter("rolling_gap_return_spline_enabled", False)
        self.declare_parameter("rolling_gap_return_pass_margin_m", 0.05)
        self.declare_parameter("rolling_gap_return_boundary_margin_m", 0.05)
        self.declare_parameter("rolling_gap_return_scan_margin_m", 0.08)
        self.declare_parameter("rolling_gap_return_scan_horizon_m", 4.0)
        self.declare_parameter("rolling_gap_return_max_curvature", 1.50)
        self.declare_parameter("rolling_gap_return_max_progress_step_m", 0.75)
        self.declare_parameter("rolling_empty_path_search_enabled", False)
        self.declare_parameter("rolling_search_entry_distance_m", 2.5)
        self.declare_parameter("rolling_search_reaction_time_sec", 0.25)
        self.declare_parameter("rolling_search_deceleration_mps2", 3.0)
        self.declare_parameter("rolling_search_stop_margin_m", 0.55)
        self.declare_parameter("rolling_debug_log", False)
        # Only the dedicated wall-guard wrapper opts in. Legacy launches retain
        # their exact candidate acceptance and do not subscribe to another map.
        self.declare_parameter("rolling_wall_guard_enabled", False)
        self._wall_guard = None
        if self.get_parameter("rolling_wall_guard_enabled").value:
            self._wall_guard = RollingWallGuard()
            self.create_subscription(
                OccupancyGrid, "/map", self._wall_guard.update_map,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.gap_fallback_pub = self.create_publisher(
            Bool, "/planner/avoidance/rolling_gap_fallback_required", 10
        )
        self.gap_rejoin_pub = self.create_publisher(
            Bool, "/planner/avoidance/rolling_gap_rejoin_active", 10
        )
        self.gap_stop_pub = self.create_publisher(
            Bool, "/planner/avoidance/rolling_gap_stop_required", 10
        )
        self.path_search_pub = self.create_publisher(
            Bool, "/planner/avoidance/rolling_path_search_required", 10
        )

        self.get_logger().warning(
            "Rolling static avoidance enabled: the active avoidance/rejoin path "
            "will be repaired when a newly tracked static obstacle conflicts."
        )

    @staticmethod
    def _same_obstacle(first, second):
        return (
            first.id == second.id
            and abs(first.s_center - second.s_center) < 0.75
            and abs(first.d_center - second.d_center) < 0.50
        )

    def _contains_obstacle(self, obstacles, target):
        return any(self._same_obstacle(obstacle, target) for obstacle in obstacles)

    @staticmethod
    def _clamp(value, minimum, maximum):
        return max(minimum, min(maximum, value))

    def _speed(self):
        return abs(float(self.cur_vs)) if self.cur_vs is not None else 0.0

    def _approach_distance(self):
        return self._clamp(
            self._speed() * self.get_parameter("rolling_approach_time_sec").value,
            self.get_parameter("rolling_approach_min_m").value,
            self.get_parameter("rolling_approach_max_m").value,
        )

    def _return_distance(self):
        return self._clamp(
            self._speed() * self.get_parameter("rolling_return_time_sec").value,
            self.get_parameter("rolling_return_min_m").value,
            self.get_parameter("rolling_return_max_m").value,
        )

    def _planning_horizon(self):
        requested = (
            self._speed() * self.get_parameter("rolling_preview_time_sec").value
            + self._return_distance()
        )
        requested = max(requested, self._approach_distance() + self._return_distance())
        return self._clamp(
            requested,
            self.get_parameter("rolling_horizon_min_m").value,
            self.get_parameter("rolling_horizon_max_m").value,
        )

    def _rolling_front_static_obstacles(self, fallback=None, unwrapped_base_s=None):
        """Return current static tracks in the speed-dependent forward horizon."""
        if self.cur_s is None or not self.gb_max_s:
            return []
        horizon = min(self._planning_horizon(), self.gb_max_s / 2.0)
        obstacles = [copy.deepcopy(obstacle) for obstacle in self._tracked_static_obstacles]
        if fallback is not None and fallback.is_static and not self._contains_obstacle(obstacles, fallback):
            obstacles.append(copy.deepcopy(fallback))

        base_s = self.cur_s if unwrapped_base_s is None else float(unwrapped_base_s)
        ahead = []
        for obstacle in obstacles:
            gap = (obstacle.s_center - self.cur_s) % self.gb_max_s
            if gap < horizon:
                ahead.append((base_s + gap, obstacle))
        return sorted(ahead, key=lambda item: item[0])

    @staticmethod
    def _quintic_values(s_values, start_s, end_s, start_d, end_d, start_d1=0.0, start_d2=0.0):
        """Evaluate a quintic with position/slope/curvature continuity in Frenet s."""
        length = max(float(end_s - start_s), 1e-3)
        a0 = float(start_d)
        a1 = float(start_d1)
        a2 = 0.5 * float(start_d2)
        rhs = np.array([
            end_d - (a0 + a1 * length + a2 * length ** 2),
            -(a1 + 2.0 * a2 * length),
            -(2.0 * a2),
        ], dtype=float)
        matrix = np.array([
            [length ** 3, length ** 4, length ** 5],
            [3.0 * length ** 2, 4.0 * length ** 3, 5.0 * length ** 4],
            [6.0 * length, 12.0 * length ** 2, 20.0 * length ** 3],
        ], dtype=float)
        a3, a4, a5 = np.linalg.solve(matrix, rhs)
        x = np.clip(np.asarray(s_values, dtype=float) - start_s, 0.0, length)
        return a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3 + a4 * x ** 4 + a5 * x ** 5

    def _candidate_current_s(self, candidate):
        if candidate is None or self.cur_s is None or not self.gb_max_s:
            return None
        start = float(candidate["s_unwrapped"][0])
        start_mod = start % self.gb_max_s
        return start + ((self.cur_s - start_mod) % self.gb_max_s)

    def _active_path_state(self):
        """Use the previous trajectory's local derivatives when repairing its suffix."""
        candidate = self._active_candidate
        current_s = self._candidate_current_s(candidate)
        if candidate is None or current_s is None:
            return 0.0, 0.0
        s_values = candidate["s_unwrapped"]
        if current_s < s_values[0] or current_s > s_values[-1] or len(s_values) < 5:
            return 0.0, 0.0
        d_values = candidate["d"]
        first = np.gradient(d_values, s_values)
        second = np.gradient(first, s_values)
        slope_limit = self.get_parameter("rolling_start_slope_limit").value
        curvature_limit = self.get_parameter("rolling_start_curvature_limit").value
        slope = float(np.clip(np.interp(current_s, s_values, first), -slope_limit, slope_limit))
        curvature = float(np.clip(np.interp(current_s, s_values, second), -curvature_limit, curvature_limit))
        return slope, curvature

    def _build_geometry(
        self, active_obstacles, side, clearance, gb_wpnts,
        start_state=None, allow_boundary_recovery=False,
    ):
        """Build an avoidance/hold/rejoin path and extend it along the raceline horizon."""
        if self.cur_s is None or self.cur_d is None or not gb_wpnts:
            return None

        obstacle_pairs = []
        for obstacle in active_obstacles:
            gap = (obstacle.s_center - self.cur_s) % self.gb_max_s
            if gap < self.gb_max_s / 2.0:
                obstacle_pairs.append((self.cur_s + gap, obstacle))
        obstacle_pairs.sort(key=lambda item: item[0])

        s_track = np.asarray([waypoint.s_m for waypoint in gb_wpnts], dtype=float)
        intervals = np.diff(s_track)
        intervals = intervals[intervals > 1e-6]
        spacing = max(float(np.median(intervals)) if len(intervals) else 0.05, 0.05)
        half_width = self.width_car / 2.0
        longitudinal_margin = self.get_parameter("rolling_longitudinal_margin_m").value
        hold_buffer = self.get_parameter("rolling_hold_buffer_m").value
        if self.get_parameter("static_hold_l1_enabled").value:
            hold_buffer = max(
                hold_buffer,
                self.get_parameter("static_hold_after_obstacle_m").value,
            )
        start_d1, start_d2 = (
            self._active_path_state() if start_state is None else start_state)

        if obstacle_pairs:
            entry_s = min(
                obstacle_s - max(obstacle.size, 0.05) / 2.0 - longitudinal_margin
                for obstacle_s, obstacle in obstacle_pairs
            )
            entry_s = max(self.cur_s + spacing, entry_s)
            # With no path in progress, wait until the speed-scaled approach
            # window before moving laterally. During a rolling repair, start
            # at the current state so the old path's slope/curvature can be
            # carried into the replacement suffix without a steering jump.
            if self._active_candidate is None:
                approach_start_s = max(
                    self.cur_s,
                    entry_s - self._approach_distance(),
                )
                start_d1, start_d2 = 0.0, 0.0
            else:
                approach_start_s = self.cur_s
            exit_s = max(
                obstacle_s + max(obstacle.size, 0.05) / 2.0 + hold_buffer
                for obstacle_s, obstacle in obstacle_pairs
            )
            if side == "left":
                hold_d = max(
                    obstacle.d_center + max(obstacle.size, 0.05) / 2.0 + clearance
                    for _, obstacle in obstacle_pairs
                )
            else:
                hold_d = min(
                    obstacle.d_center - max(obstacle.size, 0.05) / 2.0 - clearance
                    for _, obstacle in obstacle_pairs
                )
        else:
            approach_start_s = self.cur_s
            entry_s = self.cur_s
            exit_s = self.cur_s
            hold_d = self.cur_d

        return_end_s = exit_s + self._return_distance()
        path_end_s = max(self.cur_s + self._planning_horizon(), return_end_s)
        count = max(12, int(np.ceil((path_end_s - self.cur_s) / spacing)) + 1)
        s_unwrapped = np.linspace(self.cur_s, path_end_s, count)
        d_values = np.zeros(count, dtype=float)

        if obstacle_pairs:
            prefix_mask = s_unwrapped < approach_start_s
            d_values[prefix_mask] = self.cur_d
            approach_mask = (
                (s_unwrapped >= approach_start_s)
                & (s_unwrapped <= entry_s)
            )
            d_values[approach_mask] = self._quintic_values(
                s_unwrapped[approach_mask], approach_start_s, entry_s,
                self.cur_d, hold_d, start_d1, start_d2,
            )
            hold_mask = (s_unwrapped > entry_s) & (s_unwrapped <= exit_s)
            d_values[hold_mask] = hold_d
            return_mask = (s_unwrapped > exit_s) & (s_unwrapped <= return_end_s)
            d_values[return_mask] = self._quintic_values(
                s_unwrapped[return_mask], exit_s, return_end_s, hold_d, 0.0,
            )
        else:
            return_mask = s_unwrapped <= return_end_s
            d_values[return_mask] = self._quintic_values(
                s_unwrapped[return_mask], self.cur_s, return_end_s,
                self.cur_d, 0.0, start_d1, start_d2,
            )

        s_values = np.mod(s_unwrapped, self.gb_max_s)
        try:
            points = self._cartesian_points(self.converter.get_cartesian(s_values, d_values))
        except Exception as exc:
            self.get_logger().warning("Rolling Cartesian conversion failed: %s" % exc)
            return None
        if len(points) < 3 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(d_values)):
            return None

        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
        points = points[keep]
        s_values = s_values[keep]
        s_unwrapped = s_unwrapped[keep]
        d_values = d_values[keep]
        if len(points) < 3:
            return None

        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        try:
            psi, kappa = tph.calc_head_curv_num.calc_head_curv_num(
                path=points, el_lengths=lengths, is_closed=False,
            )
        except Exception as exc:
            self.get_logger().warning("Rolling curvature calculation failed: %s" % exc)
            return None
        if not np.all(np.isfinite(psi)) or not np.all(np.isfinite(kappa)):
            return None

        indices = self._waypoint_indices(s_values, gb_wpnts)
        left_clearance = np.asarray([gb_wpnts[index].d_left for index in indices]) - d_values - half_width
        right_clearance = d_values + np.asarray([gb_wpnts[index].d_right for index in indices]) - half_width
        boundary_profile = np.minimum(left_clearance, right_clearance)
        boundary_clearance = float(np.min(boundary_profile))
        boundary_start_clearance = float(boundary_profile[0])
        boundary_end_clearance = float(boundary_profile[-1])
        boundary_margin = float(self.get_parameter("rolling_boundary_margin_m").value)
        if boundary_clearance < boundary_margin:
            if not allow_boundary_recovery:
                return None
            # GAP may legitimately leave the Frenet corridor. Permit a return
            # path that starts outside only when it does not move farther out
            # and finishes with the complete vehicle footprint back in bounds.
            if (
                boundary_clearance < boundary_start_clearance - 0.02
                or boundary_end_clearance < max(boundary_margin, 0.0)
            ):
                return None

        inside = np.asarray([
            self.map_filter.is_point_inside(point[0], point[1]) for point in points
        ])
        outside_ratio = float(1.0 - np.mean(inside))
        max_curvature = float(np.max(np.abs(kappa)))
        curvature_limit = self.get_parameter("rolling_max_path_curvature").value
        if curvature_limit > 0.0 and max_curvature > curvature_limit:
            return None

        obstacle_clearance = float("inf")
        for obstacle_s, obstacle in obstacle_pairs:
            radius = max(obstacle.size, 0.05) / 2.0
            path_d = float(np.interp(obstacle_s, s_unwrapped, d_values))
            obstacle_clearance = min(
                obstacle_clearance,
                abs(path_d - obstacle.d_center) - radius - half_width,
            )
        if not np.isfinite(obstacle_clearance):
            obstacle_clearance = boundary_clearance

        mean_deviation = float(np.mean(np.abs(d_values)))
        score = self.get_parameter("score_obstacle_weight").value * obstacle_clearance
        score += self.get_parameter("score_boundary_weight").value * boundary_clearance
        score -= self.get_parameter("score_curvature_weight").value * max_curvature
        score -= self.get_parameter("score_deviation_weight").value * mean_deviation
        score -= self.get_parameter("score_outside_weight").value * outside_ratio
        if self._rolling_last_side and side != self._rolling_last_side:
            score -= self.get_parameter("score_switch_penalty").value
            score -= self.get_parameter("rolling_side_switch_penalty").value

        return self._guard_wall_candidate({
            "side": side,
            "score": float(score),
            "points": points,
            "s": s_values,
            "s_unwrapped": s_unwrapped,
            "d": d_values,
            "psi": psi,
            "kappa": kappa,
            "indices": indices,
            "obstacle_clearance": obstacle_clearance,
            "boundary_clearance": boundary_clearance,
            "boundary_start_clearance": boundary_start_clearance,
            "boundary_end_clearance": boundary_end_clearance,
            "max_curvature": max_curvature,
            "outside_ratio": outside_ratio,
            "cluster_size": len(obstacle_pairs),
            "active_obstacles": [copy.deepcopy(obstacle) for _, obstacle in obstacle_pairs],
            "return_end_s": return_end_s,
            "collision_clearance": float("inf"),
        }, gb_wpnts)

    def _guard_wall_candidate(self, candidate, gb_wpnts):
        guard = getattr(self, "_wall_guard", None)
        if guard is None or candidate is None:
            return candidate
        reason = guard.rejection_reason(
            candidate, gb_wpnts, self.width_car,
            self.get_parameter("rolling_boundary_margin_m").value)
        if reason is not None:
            self.get_logger().warning(
                "Rolling wall guard rejected candidate: %s" % reason,
                throttle_duration_sec=1.0)
            return None
        return candidate

    def _make_candidate(self, obstacle, side, clearance, gb_wpnts):
        # The single-target score fallback must pass the same hard checks as
        # rolling geometry; a high score can never override wall rejection.
        candidate = super()._make_candidate(obstacle, side, clearance, gb_wpnts)
        return self._guard_wall_candidate(candidate, gb_wpnts)

    def _first_conflict(self, candidate, front_obstacles, collision_margin):
        """Find the earliest obstacle whose Frenet footprint intersects a candidate."""
        if candidate is None:
            return None, float("-inf")
        start_s = float(candidate["s_unwrapped"][0])
        end_s = float(candidate["s_unwrapped"][-1])
        half_width = self.width_car / 2.0
        minimum_clearance = float("inf")
        for obstacle_s, obstacle in front_obstacles:
            radius = max(obstacle.size, 0.05) / 2.0
            if obstacle_s + radius < start_s or obstacle_s - radius > end_s:
                continue
            obstacle_clearance = float("inf")
            for sample_s in np.clip(
                (obstacle_s - radius, obstacle_s, obstacle_s + radius), start_s, end_s
            ):
                path_d = float(np.interp(sample_s, candidate["s_unwrapped"], candidate["d"]))
                free_dist = abs(path_d - obstacle.d_center) - radius - half_width
                obstacle_clearance = min(obstacle_clearance, free_dist)
            minimum_clearance = min(minimum_clearance, obstacle_clearance)
            if obstacle_clearance < collision_margin:
                return (obstacle_s, obstacle), minimum_clearance
        return None, minimum_clearance

    def _make_rolling_candidate(self, initial_obstacles, side, clearance, gb_wpnts, collision_margin):
        """Grow the active set with every obstacle intersecting the provisional return path."""
        active = [copy.deepcopy(obstacle) for obstacle in initial_obstacles]
        front = self._rolling_front_static_obstacles(self.obs_in_interest)
        maximum = max(1, int(self.get_parameter("rolling_max_expansions").value))
        for _ in range(maximum + 1):
            candidate = self._build_geometry(active, side, clearance, gb_wpnts)
            if candidate is None:
                return None
            conflict, minimum_clearance = self._first_conflict(candidate, front, collision_margin)
            if conflict is None:
                candidate["collision_clearance"] = minimum_clearance
                return candidate
            conflict_obstacle = conflict[1]
            if self._contains_obstacle(active, conflict_obstacle):
                return None
            active.append(copy.deepcopy(conflict_obstacle))
        return None

    def _make_static_score_fallback_candidates(self, obstacle, gb_wpnts):
        """Recreate the single-target scored candidates when rolling has no valid path."""
        candidates = []
        for clearance in self._score_clearances(obstacle, gb_wpnts):
            for side in ("left", "right"):
                candidate = self._make_candidate(
                    copy.deepcopy(obstacle), side, clearance, gb_wpnts,
                )
                if candidate is not None:
                    candidates.append(candidate)
        return candidates

    def _remaining_candidate(self, candidate):
        current_s = self._candidate_current_s(candidate)
        if candidate is None or current_s is None or current_s > candidate["s_unwrapped"][-1]:
            return None, current_s
        first_index = int(np.searchsorted(candidate["s_unwrapped"], current_s, side="left"))
        first_index = max(0, first_index - 1)
        if len(candidate["s_unwrapped"]) - first_index < 3:
            return None, current_s
        remaining = dict(candidate)
        for key in ("points", "s", "s_unwrapped", "d", "psi", "kappa", "indices"):
            remaining[key] = candidate[key][first_index:]
        return self._guard_wall_candidate(
            remaining, self.gb_scaled_wpnts.wpnts), current_s

    def _initial_seed(self, front_obstacles, collision_margin):
        if self.obs_in_interest is not None and self.obs_in_interest.is_static:
            gap = (self.obs_in_interest.s_center - self.cur_s) % self.gb_max_s
            if gap < min(self._planning_horizon(), self.gb_max_s / 2.0):
                return copy.deepcopy(self.obs_in_interest)
        half_width = self.width_car / 2.0
        for _, obstacle in front_obstacles:
            radius = max(obstacle.size, 0.05) / 2.0
            if abs(obstacle.d_center) - radius - half_width < collision_margin:
                return copy.deepcopy(obstacle)
        return None

    def _candidate_tracking_error(self, candidate, current_s):
        if candidate is None or current_s is None:
            return float("inf")
        planned_d = float(np.interp(current_s, candidate["s_unwrapped"], candidate["d"]))
        return abs(float(self.cur_d) - planned_d)

    def _delete_markers(self):
        markers = MarkerArray()
        delete = Marker()
        delete.action = Marker.DELETEALL
        delete.header.stamp = self.get_clock().now().to_msg()
        markers.markers.append(delete)
        return markers

    def _publish_candidate(self, candidate, gb_wpnts, remember):
        wpnts, markers = self._build_waypoints(candidate, gb_wpnts)
        self._publish_spline_samples_markers(candidate["points"], [True] * len(candidate["points"]))
        self._publish_score(candidate)
        if remember:
            self._active_candidate = candidate
            self._rolling_last_side = candidate["side"]
            self.last_ot_side = candidate["side"]
        self.evasion_pub.publish(wpnts)
        self.mrks_pub.publish(markers)

    def _log_replan(self, message):
        if not self.get_parameter("rolling_debug_log").value:
            return
        now = time.monotonic()
        if now - self._last_replan_log_time >= 0.5:
            self._last_replan_log_time = now
            self.get_logger().info(message)

    def _publish_gap_fallback(self, required):
        # Apply the mode to every branch, including scan-blocked paths. Both
        # rolling launches must keep their existing controller in score mode.
        if self.get_parameter("rolling_static_score_fallback_on_empty").value:
            required = False
        self.gap_fallback_pub.publish(Bool(data=bool(required)))

    def _publish_gap_rejoin(self, active):
        self.gap_rejoin_pub.publish(Bool(data=bool(active)))

    def _publish_gap_stop(self, required):
        self.gap_stop_pub.publish(Bool(data=bool(required)))

    def _publish_path_search(self, required, obstacle_distance=None):
        if self.get_parameter("rolling_static_score_fallback_on_empty").value:
            required = False
        # Only delay a NEW empty-path search for a distant obstacle. Once
        # slowing down, keep search active even as the braking distance shrinks.
        if required and obstacle_distance is not None and not self._path_search_active:
            threshold = self._search_entry_distance(
                self._speed(),
                self.get_parameter("rolling_search_entry_distance_m").value,
                self.get_parameter("rolling_search_reaction_time_sec").value,
                self.get_parameter("rolling_search_deceleration_mps2").value,
                self.get_parameter("rolling_search_stop_margin_m").value,
            )
            required = not np.isfinite(obstacle_distance) or obstacle_distance <= threshold
        self._path_search_active = bool(required)
        self.path_search_pub.publish(Bool(data=self._path_search_active))

    @staticmethod
    def _search_entry_distance(speed, base_distance, reaction_time, deceleration, stop_margin):
        speed = abs(float(speed))
        if not np.isfinite(speed):
            return float("inf")
        braking_distance = (
            max(0.0, float(stop_margin))
            + speed * max(0.0, float(reaction_time))
            + speed ** 2 / (2.0 * max(0.1, float(deceleration)))
        )
        return max(float(base_distance), braking_distance)

    def _reset_gap_episode(self):
        self._gap_escape_active = False
        self._gap_rejoin_active = False
        self._gap_last_s = None
        self._gap_progress_m = 0.0
        self._gap_pass_distance_m = float("inf")

    def _start_gap_episode(self, obstacle):
        if (
            obstacle is None
            or not self.get_parameter("rolling_gap_return_spline_enabled").value
            or self.get_parameter("rolling_static_score_fallback_on_empty").value
        ):
            return
        if self._gap_escape_active:
            return
        radius = max(float(obstacle.size), 0.05) / 2.0
        obstacle_gap = (float(obstacle.s_center) - float(self.cur_s)) % float(self.gb_max_s)
        self._gap_escape_active = True
        self._gap_rejoin_active = False
        self._gap_last_s = float(self.cur_s)
        self._gap_progress_m = 0.0
        self._gap_pass_distance_m = (
            obstacle_gap + radius
            + float(self.get_parameter("rolling_gap_return_pass_margin_m").value)
        )
        self.get_logger().info(
            "Racing GAP escape episode started; obstacle passage at %.2fm"
            % self._gap_pass_distance_m
        )

    @staticmethod
    def _forward_progress_delta(previous_s, current_s, track_length):
        return (
            float(current_s) - float(previous_s) + 0.5 * float(track_length)
        ) % float(track_length) - 0.5 * float(track_length)

    def _gap_obstacle_passed(self):
        if not self._gap_escape_active or self._gap_last_s is None:
            return False
        delta = self._forward_progress_delta(
            self._gap_last_s, self.cur_s, self.gb_max_s)
        self._gap_last_s = float(self.cur_s)
        maximum_step = float(
            self.get_parameter("rolling_gap_return_max_progress_step_m").value)
        if maximum_step > 0.0 and abs(delta) > maximum_step:
            self.get_logger().warning(
                "Ignoring %.2fm Frenet jump while measuring GAP passage" % delta,
                throttle_duration_sec=1.0,
            )
            return False
        if delta > 0.0:
            self._gap_progress_m += delta
        return self._gap_progress_m >= self._gap_pass_distance_m

    def _gap_return_start_state(self, gb_wpnts):
        if self.cur_yaw is None:
            return 0.0, 0.0
        index = int(self._waypoint_indices([self.cur_s], gb_wpnts)[0])
        heading_error = float(self.cur_yaw) - float(gb_wpnts[index].psi_rad)
        heading_error = float(np.arctan2(np.sin(heading_error), np.cos(heading_error)))
        slope_limit = float(self.get_parameter("rolling_start_slope_limit").value)
        slope = float(np.clip(np.tan(heading_error), -slope_limit, slope_limit))
        return slope, 0.0

    def _gap_return_scan_safe(self, candidate):
        """Reject a return spline whose swept centre corridor contains lidar hits."""
        scan = self._latest_scan
        if (
            scan is None
            or time.monotonic() - self._latest_scan_monotonic
            > float(self.get_parameter("rolling_gap_scan_timeout_sec").value)
            or self.cur_x is None or self.cur_y is None or self.cur_yaw is None
        ):
            return False

        points = np.asarray(candidate["points"], dtype=float)
        delta = points - np.asarray([self.cur_x, self.cur_y], dtype=float)
        cosine = np.cos(self.cur_yaw)
        sine = np.sin(self.cur_yaw)
        local_path = np.column_stack((
            cosine * delta[:, 0] + sine * delta[:, 1],
            -sine * delta[:, 0] + cosine * delta[:, 1],
        ))
        path_distance = np.linalg.norm(local_path, axis=1)
        horizon = float(self.get_parameter("rolling_gap_return_scan_horizon_m").value)
        usable_path = (
            (local_path[:, 0] >= 0.10)
            & (path_distance >= 0.20)
            & (path_distance <= horizon)
        )
        local_path = local_path[usable_path]
        if len(local_path) < 3:
            return False

        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = (
            np.isfinite(ranges)
            & (ranges >= max(float(scan.range_min), 0.02))
            & (ranges <= min(float(scan.range_max), horizon + 0.75))
        )
        scan_points = np.column_stack((
            ranges[valid] * np.cos(angles[valid]),
            ranges[valid] * np.sin(angles[valid]),
        ))
        scan_points = scan_points[scan_points[:, 0] >= 0.0]
        if not len(scan_points):
            return False

        corridor = (
            self.width_car / 2.0
            + float(self.get_parameter("rolling_gap_return_scan_margin_m").value)
        )
        minimum = float("inf")
        for first in range(0, len(scan_points), 128):
            chunk = scan_points[first:first + 128]
            distances = np.linalg.norm(
                chunk[:, None, :] - local_path[None, :, :], axis=2)
            minimum = min(minimum, float(np.min(distances)))
            if minimum < corridor:
                return False
        return True

    def _make_gap_return_candidate(self, front_obstacles, gb_wpnts, collision_margin):
        candidate = self._build_geometry(
            [], "rejoin", 0.0, gb_wpnts,
            start_state=self._gap_return_start_state(gb_wpnts),
            allow_boundary_recovery=True,
        )
        if candidate is None:
            return None
        conflict, minimum_clearance = self._first_conflict(
            candidate, front_obstacles, collision_margin)
        if conflict is not None:
            return None
        return_margin = float(
            self.get_parameter("rolling_gap_return_boundary_margin_m").value)
        if (
            candidate["boundary_clearance"]
            < candidate["boundary_start_clearance"] - 0.02
            or candidate["boundary_end_clearance"] < return_margin
        ):
            return None
        curvature_limit = float(
            self.get_parameter("rolling_gap_return_max_curvature").value)
        if curvature_limit > 0.0 and candidate["max_curvature"] > curvature_limit:
            return None
        if not self._gap_return_scan_safe(candidate):
            return None
        candidate["collision_clearance"] = minimum_clearance
        return candidate

    def _scan_cb(self, data):
        self._latest_scan = data
        self._latest_scan_monotonic = time.monotonic()

    @staticmethod
    def _scan_ranges(scan):
        ranges = np.asarray(scan.ranges, dtype=float)
        maximum = float(scan.range_max) if scan.range_max > 0.0 else 10.0
        return np.where(np.isfinite(ranges), np.clip(ranges, 0.0, maximum), maximum)

    @staticmethod
    def _free_scan_runs(mask):
        if not np.any(mask):
            return []
        edges = np.where(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))[0]
        return [(int(start), int(end) - 1) for start, end in zip(edges[0::2], edges[1::2])]

    def _candidate_scan_blocked(self, candidate):
        """Check whether a near-term rolling path is occluded but another wide gap exists.

        This is intentionally an opt-in, conservative line-of-sight check for map
        branches that are not represented by the global raceline Frenet corridor.
        The racing FTG controller still performs the final gap validation and stops
        when it cannot find a vehicle-width opening.
        """
        if not self.get_parameter("rolling_gap_branch_override_enabled").value:
            self._gap_branch_blocked_frames = 0
            return False
        scan = self._latest_scan
        if scan is None or time.monotonic() - self._latest_scan_monotonic > float(
            self.get_parameter("rolling_gap_scan_timeout_sec").value
        ):
            self._gap_branch_blocked_frames = 0
            return False
        if candidate is None or self.cur_x is None or self.cur_y is None or self.cur_yaw is None:
            self._gap_branch_blocked_frames = 0
            return False

        points = np.asarray(candidate["points"], dtype=float)
        delta = points - np.asarray([self.cur_x, self.cur_y], dtype=float)
        cosine = np.cos(self.cur_yaw)
        sine = np.sin(self.cur_yaw)
        local_x = cosine * delta[:, 0] + sine * delta[:, 1]
        local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
        distances = np.hypot(local_x, local_y)
        probe_min = float(self.get_parameter("rolling_gap_probe_min_m").value)
        probe_max = float(self.get_parameter("rolling_gap_probe_max_m").value)
        usable = (local_x > 0.0) & (distances >= probe_min) & (distances <= probe_max)
        if not np.any(usable) or scan.angle_increment <= 0.0:
            self._gap_branch_blocked_frames = 0
            return False

        usable_indices = np.flatnonzero(usable)
        target_index = int(usable_indices[-1])
        target_distance = float(distances[target_index])
        target_angle = float(np.arctan2(local_y[target_index], local_x[target_index]))
        ranges = self._scan_ranges(scan)
        beam = int(round((target_angle - scan.angle_min) / scan.angle_increment))
        half_width = 0.5 * float(self.get_parameter("rolling_gap_corridor_width_m").value)
        half_angle = np.arctan2(half_width, max(target_distance, 0.05))
        beam_radius = max(1, int(np.ceil(half_angle / scan.angle_increment)))
        lo = max(0, beam - beam_radius)
        hi = min(len(ranges), beam + beam_radius + 1)
        if lo >= hi:
            self._gap_branch_blocked_frames = 0
            return False
        block_limit = target_distance + float(
            self.get_parameter("rolling_gap_block_margin_m").value
        )
        candidate_blocked = float(np.percentile(ranges[lo:hi], 20.0)) < block_limit

        fov = np.deg2rad(float(self.get_parameter("rolling_gap_front_fov_deg").value)) / 2.0
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        in_fov = np.abs(angles) <= fov
        minimum_clearance = float(
            self.get_parameter("rolling_gap_min_alternative_clearance_m").value
        )
        free = in_fov & (ranges >= minimum_clearance)
        minimum_width = float(
            self.get_parameter("rolling_gap_min_alternative_width_m").value
        )
        separation = np.deg2rad(float(
            self.get_parameter("rolling_gap_min_direction_separation_deg").value
        ))
        alternative_open = False
        for start, end in self._free_scan_runs(free):
            run_ranges = ranges[start:end + 1]
            conservative_range = float(np.percentile(run_ranges, 30.0))
            angular_width = max(scan.angle_increment, (end - start + 1) * scan.angle_increment)
            physical_width = 2.0 * conservative_range * np.sin(0.5 * angular_width)
            middle_angle = float(angles[(start + end) // 2])
            if physical_width >= minimum_width and abs(middle_angle - target_angle) >= separation:
                alternative_open = True
                break

        blocked_now = candidate_blocked and alternative_open
        if blocked_now:
            self._gap_branch_blocked_frames += 1
        else:
            self._gap_branch_blocked_frames = 0
        required_frames = max(1, int(self.get_parameter("rolling_gap_trigger_frames").value))
        return self._gap_branch_blocked_frames >= required_frames

    def _raceline_scan_candidate(self, gb_wpnts):
        """Build a short forward raceline probe without requiring obstacle tracking."""
        if self.cur_s is None or not self.gb_max_s:
            return None
        probe_max = float(self.get_parameter("rolling_gap_probe_max_m").value)
        forward = []
        for waypoint in gb_wpnts:
            gap = (float(waypoint.s_m) - float(self.cur_s)) % float(self.gb_max_s)
            if 0.0 < gap <= probe_max + 0.5:
                forward.append((gap, float(waypoint.x_m), float(waypoint.y_m)))
        if not forward:
            return None
        forward.sort(key=lambda item: item[0])
        return {"points": np.asarray([[x, y] for _, x, y in forward], dtype=float)}

    @staticmethod
    def _requires_gap_fallback(seed, candidates, static_score_fallback_enabled):
        return (
            seed is not None
            and not candidates
            and not static_score_fallback_enabled
        )

    @staticmethod
    def _empty_path_policy(seed, static_score_fallback_enabled, search_enabled):
        attempted = seed is not None and not static_score_fallback_enabled
        return attempted and not search_enabled, attempted and search_enabled

    def loop(self):
        start = time.perf_counter() if self.measuring else None
        if self.gb_scaled_wpnts is None or self.cur_s is None or self.cur_d is None:
            self._publish_gap_fallback(False)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            self._publish_path_search(False)
            return
        if self._speed() > 0.2:
            self._rolling_vehicle_has_moved = True
        gb_wpnts = self.gb_scaled_wpnts.wpnts
        if not gb_wpnts:
            self._publish_gap_fallback(False)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            self._publish_path_search(False)
            return

        strict_margin = float(self.get_parameter("score_collision_margin_m").value)
        front = self._rolling_front_static_obstacles(self.obs_in_interest)
        repair_seed = None
        had_active_candidate = self._active_candidate is not None
        empty_path_search_enabled = (
            self.get_parameter("rolling_empty_path_search_enabled").value
            and not self.get_parameter("rolling_static_score_fallback_on_empty").value
        )
        gap_return_enabled = (
            self.get_parameter("rolling_gap_return_spline_enabled").value
            and not self.get_parameter("rolling_static_score_fallback_on_empty").value
            and not empty_path_search_enabled
        )
        if not gap_return_enabled and self._gap_escape_active:
            self._reset_gap_episode()

        gap_obstacle_passed = (
            gap_return_enabled
            and self._gap_escape_active
            and not self._gap_rejoin_active
            and self._gap_obstacle_passed()
        )
        if gap_obstacle_passed and self._active_candidate is None:
            return_candidate = self._make_gap_return_candidate(
                front, gb_wpnts, strict_margin)
            if return_candidate is None:
                self._publish_gap_fallback(True)
                self._publish_gap_rejoin(False)
                self._publish_gap_stop(True)
                self.evasion_pub.publish(OTWpntArray())
                self.mrks_pub.publish(self._delete_markers())
                self.get_logger().warning(
                    "Racing GAP obstacle passed, but no safe return spline is available",
                    throttle_duration_sec=1.0,
                )
                return
            self._gap_rejoin_active = True
            self._publish_gap_fallback(False)
            # Hold the reactive GAP controller stopped until the state machine
            # consumes the fresh path and changes to waypoint tracking. The
            # stop flag is ignored outside RACING_GAP.
            self._publish_gap_stop(True)
            self._publish_candidate(return_candidate, gb_wpnts, remember=True)
            self._publish_gap_rejoin(True)
            self.get_logger().info(
                "Racing GAP return spline accepted: boundary=%.2fm curvature=%.2f"
                % (return_candidate["boundary_clearance"],
                   return_candidate["max_curvature"])
            )
            return

        if (
            gap_return_enabled
            and self._gap_escape_active
            and not self._gap_rejoin_active
        ):
            self._publish_gap_fallback(True)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            self.evasion_pub.publish(OTWpntArray())
            self.mrks_pub.publish(self._delete_markers())
            return

        if self._active_candidate is not None:
            remaining, current_unwrapped_s = self._remaining_candidate(self._active_candidate)
            if remaining is not None:
                active_front = self._rolling_front_static_obstacles(
                    self.obs_in_interest, unwrapped_base_s=current_unwrapped_s
                )
                conflict, _ = self._first_conflict(remaining, active_front, strict_margin)
                tracking_error = self._candidate_tracking_error(
                    self._active_candidate, current_unwrapped_s
                )
                rejoined = (
                    current_unwrapped_s >= self._active_candidate["return_end_s"]
                    and abs(float(self.cur_d)) <= self.get_parameter("rolling_rejoin_tolerance_m").value
                )
                if conflict is None and not rejoined and tracking_error <= self.get_parameter(
                    "rolling_path_tracking_tolerance_m"
                ).value:
                    if self._candidate_scan_blocked(remaining):
                        self._active_candidate = None
                        self._gap_rejoin_active = False
                        self._publish_gap_fallback(not empty_path_search_enabled)
                        self._publish_gap_rejoin(False)
                        self._publish_gap_stop(self._gap_escape_active)
                        self._publish_path_search(empty_path_search_enabled)
                        self.evasion_pub.publish(OTWpntArray())
                        self.mrks_pub.publish(self._delete_markers())
                        self.get_logger().warning(
                            "Active rolling corridor is scan-blocked; publishing an empty avoidance path"
                            if self.get_parameter("rolling_static_score_fallback_on_empty").value else
                            "Active rolling corridor is scan-blocked; continuing low-speed search"
                            if empty_path_search_enabled else
                            "Active rolling corridor is scan-blocked; entering latched Racing GAP",
                            throttle_duration_sec=1.0,
                        )
                        if self.measuring:
                            self.latency_pub.publish(Float32(
                                data=float(time.perf_counter() - start)
                            ))
                        return
                    self._publish_gap_fallback(False)
                    self._publish_gap_stop(self._gap_rejoin_active)
                    self._publish_path_search(False)
                    self._publish_candidate(remaining, gb_wpnts, remember=False)
                    self._publish_gap_rejoin(self._gap_rejoin_active)
                    if self.measuring:
                        self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))
                    return
                if conflict is not None:
                    if self._gap_rejoin_active:
                        self._gap_rejoin_active = False
                    repair_seed = copy.deepcopy(conflict[1])
                    self._log_replan(
                        "rolling repair: obstacle id=%d intersects active avoidance/rejoin path"
                        % repair_seed.id
                    )
                elif rejoined:
                    self._active_candidate = None
                    self._rolling_last_side = ""
                    self._publish_gap_fallback(False)
                    self._publish_gap_rejoin(False)
                    self._publish_gap_stop(False)
                    self._publish_path_search(False)
                    self._reset_gap_episode()
                    self.evasion_pub.publish(OTWpntArray())
                    self.mrks_pub.publish(self._delete_markers())
                    if self.measuring:
                        self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))
                    return
                else:
                    self._active_candidate = None
                    self._gap_rejoin_active = False
                    self._log_replan(
                        "rolling repair: active-path lateral tracking error exceeded tolerance"
                    )
                    if self._gap_escape_active:
                        self._publish_gap_fallback(True)
                        self._publish_gap_rejoin(False)
                        self._publish_gap_stop(True)
                        self.evasion_pub.publish(OTWpntArray())
                        self.mrks_pub.publish(self._delete_markers())
                        return
            else:
                self._active_candidate = None
                self._gap_rejoin_active = False
                self._log_replan("rolling repair: active trajectory horizon expired before rejoin")
                if self._gap_escape_active:
                    self._publish_gap_fallback(True)
                    self._publish_gap_rejoin(False)
                    self._publish_gap_stop(True)
                    self.evasion_pub.publish(OTWpntArray())
                    self.mrks_pub.publish(self._delete_markers())
                    return

        seed = repair_seed or self._initial_seed(front, strict_margin)
        initial_obstacles = [seed] if seed is not None else []
        if not initial_obstacles and self._active_candidate is None:
            # A newly seen object can block the lidar corridor before tracking
            # has accumulated enough frames to label it static. Probe the
            # forward raceline directly so GAP is re-armed on every lap and
            # does not depend on a map-specific obstacle association.
            raceline_probe = self._raceline_scan_candidate(gb_wpnts)
            scan_blocked = (
                self._rolling_vehicle_has_moved
                and self._candidate_scan_blocked(raceline_probe)
            )
            self._publish_gap_fallback(scan_blocked and not empty_path_search_enabled)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            self._publish_path_search(scan_blocked and empty_path_search_enabled)
            self.evasion_pub.publish(OTWpntArray())
            self.mrks_pub.publish(self._delete_markers())
            if scan_blocked:
                self.get_logger().warning(
                    "Forward raceline is scan-blocked; publishing an empty avoidance path"
                    if self.get_parameter("rolling_static_score_fallback_on_empty").value else
                    "Forward raceline is scan-blocked; waiting for a rolling path"
                    if empty_path_search_enabled else
                    "Forward raceline is scan-blocked; entering latched Racing GAP",
                    throttle_duration_sec=1.0,
                )
            if self.measuring:
                self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))
            return

        clearances = self._score_clearances(initial_obstacles[0], gb_wpnts) if initial_obstacles else [0.0]
        side_order = ["left", "right"]
        if self._rolling_last_side in side_order:
            side_order.remove(self._rolling_last_side)
            side_order.insert(0, self._rolling_last_side)

        candidates = []
        for clearance in clearances:
            for side in side_order:
                candidate = self._make_rolling_candidate(
                    initial_obstacles, side, clearance, gb_wpnts, strict_margin
                )
                if candidate is not None:
                    candidates.append(candidate)

        if (
            not candidates
            and strict_margin > 0.0
            and self.get_parameter("rolling_relaxed_margin_fallback").value
        ):
            self._log_replan("rolling fallback: retrying with zero extra collision margin")
            for clearance in clearances:
                for side in side_order:
                    candidate = self._make_rolling_candidate(
                        initial_obstacles, side, clearance, gb_wpnts, 0.0
                    )
                    if candidate is not None:
                        candidates.append(candidate)

        static_score_fallback = False
        if (
            not candidates
            and seed is not None
            and self.get_parameter("rolling_static_score_fallback_on_empty").value
        ):
            # The rolling path can be rejected by its whole-horizon hard checks even
            # though the current obstacle has a usable single-target scored path.
            # In that case, keep publishing the same best-candidate behavior as
            # race_static_score instead of aborting static avoidance with an empty path.
            candidates = self._make_static_score_fallback_candidates(seed, gb_wpnts)
            static_score_fallback = bool(candidates)

        if candidates:
            selected = max(candidates, key=lambda candidate: candidate["score"])
            if self._candidate_scan_blocked(selected):
                self._active_candidate = None
                self._gap_rejoin_active = False
                self._publish_gap_fallback(not empty_path_search_enabled)
                self._publish_gap_rejoin(False)
                self._publish_gap_stop(False)
                self._publish_path_search(empty_path_search_enabled)
                self.evasion_pub.publish(OTWpntArray())
                self.mrks_pub.publish(self._delete_markers())
                self.get_logger().warning(
                    "Rolling candidate corridor is scan-blocked; publishing an empty avoidance path"
                    if self.get_parameter("rolling_static_score_fallback_on_empty").value else
                    "Rolling candidate corridor is scan-blocked; continuing low-speed search"
                    if empty_path_search_enabled else
                    "Rolling candidate corridor is scan-blocked; entering latched Racing GAP",
                    throttle_duration_sec=1.0,
                )
                if self.measuring:
                    self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))
                return
            self._publish_gap_fallback(False)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            self._publish_path_search(False)
            if static_score_fallback:
                self._active_candidate = None
                self._rolling_last_side = selected["side"]
                self.last_ot_side = selected["side"]
                self._publish_candidate(selected, gb_wpnts, remember=False)
                self.get_logger().warning(
                    "Rolling planner had no whole-path candidate; publishing the "
                    "best single-target static-score fallback",
                    throttle_duration_sec=1.0,
                )
            else:
                if self._gap_escape_active:
                    self._gap_rejoin_active = True
                self._publish_candidate(selected, gb_wpnts, remember=True)
                self._publish_gap_rejoin(self._gap_rejoin_active)
                self._publish_gap_stop(self._gap_rejoin_active)
                self._log_replan(
                    "rolling path updated: side=%s active_obstacles=%d return=%.2fm horizon=%.2fm"
                    % (
                        selected["side"], selected["cluster_size"], self._return_distance(),
                        selected["s_unwrapped"][-1] - selected["s_unwrapped"][0],
                    )
                )
        else:
            # A physically blocked corridor cannot satisfy both non-stop and collision-free
            # constraints. Do not republish an invalid stale path.
            self._active_candidate = None
            gap_required, search_required = self._empty_path_policy(
                seed,
                self.get_parameter("rolling_static_score_fallback_on_empty").value,
                empty_path_search_enabled,
            )
            if gap_required:
                self._start_gap_episode(seed)
            self._publish_gap_fallback(gap_required)
            self._publish_gap_rejoin(False)
            self._publish_gap_stop(False)
            # A whole-horizon failure can concern an obstacle far ahead. Keep
            # normal approach until the near/braking window. Invalidating an
            # already-followed path or scan corridor still slows immediately.
            obstacle_distance = None
            if search_required and not had_active_candidate and seed is not None:
                obstacle_distance = min(
                    (obstacle.s_center - self.cur_s) % self.gb_max_s
                    - max(float(obstacle.size), 0.05) / 2.0
                    for obstacle in [seed] + [item[1] for item in front]
                )
            self._publish_path_search(search_required, obstacle_distance)
            self.evasion_pub.publish(OTWpntArray())
            self.mrks_pub.publish(self._delete_markers())
            self.get_logger().error(
                "Rolling planner found no collision-free non-stop path in the current corridor",
                throttle_duration_sec=1.0,
            )

        if self.measuring:
            self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))


def main(args=None):
    rclpy.init(args=args)
    node = RollingStaticAvoidancePlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
