#!/usr/bin/env python3
"""Forced best-candidate static obstacle avoidance planner."""

import copy
import os
import time

import numpy as np
import rclpy
import yaml
from f110_msgs.msg import BehaviorStrategy, ObstacleArray, OTWpntArray
from rclpy.parameter_event_handler import ParameterEventHandler
from std_msgs.msg import Float32, Float32MultiArray
import trajectory_planning_helpers as tph
from visualization_msgs.msg import Marker, MarkerArray

from spliner.static_avoidance_node import ObstacleSpliner


class ScoredStaticAvoidancePlanner(ObstacleSpliner):
    """Generate static-obstacle paths and publish the highest-scoring one."""

    def __init__(self):
        self._latched_static_obstacle = None
        self._last_score_log_time = 0.0
        super().__init__()
        self.declare_parameter("score_candidate_clearances", "0.30,0.45,0.60,0.75")
        self.declare_parameter("score_sector_config_file", "")
        self.declare_parameter("score_return_distance", 5.0)
        self.declare_parameter("score_min_speed", 1.0)
        self.declare_parameter("score_obstacle_weight", 12.0)
        self.declare_parameter("score_boundary_weight", 4.0)
        self.declare_parameter("score_curvature_weight", 2.0)
        self.declare_parameter("score_deviation_weight", 0.35)
        self.declare_parameter("score_outside_weight", 30.0)
        self.declare_parameter("score_switch_penalty", 0.75)
        self.declare_parameter("score_debug_log", False)
        # Opt-in consecutive-static-obstacle handling. The standard scored mode
        # keeps its original single-target behavior unless this is enabled.
        self.declare_parameter("score_cluster_enabled", False)
        self.declare_parameter("score_cluster_horizon_m", 20.0)
        self.declare_parameter("score_cluster_gap_m", 8.0)
        self.declare_parameter("score_collision_margin_m", 0.10)
        self._score_sectors = self._load_score_sectors()
        self._score_sector_event_handler = ParameterEventHandler(self)
        self._score_sector_event_handle = (
            self._score_sector_event_handler.add_parameter_event_callback(
                self._score_sector_parameter_event_cb
            )
        )
        self._tracked_static_obstacles = []
        self.create_subscription(ObstacleArray, "/tracking/obstacles", self._tracked_obstacles_cb, 10)
        self.static_score_pub = self.create_publisher(Float32MultiArray, "/planner/avoidance/static_score", 10)
        self.get_logger().warning("Forced best-candidate static avoidance mode enabled; simulation-only experiment.")

    def behavior_cb(self, data: BehaviorStrategy):
        """Keep the first static target until its Frenet gap is behind the car."""
        for obstacle in data.overtaking_targets:
            if obstacle.is_static:
                self._latched_static_obstacle = copy.deepcopy(obstacle)
                self.obs_in_interest = self._latched_static_obstacle
                return
        if self._latched_static_obstacle is not None and self.cur_s is not None and self.gb_max_s:
            gap = (self._latched_static_obstacle.s_center - self.cur_s) % self.gb_max_s
            if gap < self.gb_max_s / 2.0:
                self.obs_in_interest = self._latched_static_obstacle
                return
        self._latched_static_obstacle = None
        self.obs_in_interest = None

    def _tracked_obstacles_cb(self, data: ObstacleArray):
        """Cache all tracked static obstacles for the opt-in cluster planner."""
        self._tracked_static_obstacles = [
            copy.deepcopy(obstacle) for obstacle in data.obstacles if obstacle.is_static
        ]

    def _front_static_obstacles(self, fallback):
        """Return all static obstacles ahead, ordered by unwrapped Frenet s."""
        horizon = self.get_parameter("score_cluster_horizon_m").value
        ahead = []
        for obstacle in self._tracked_static_obstacles:
            gap = (obstacle.s_center - self.cur_s) % self.gb_max_s
            if gap < min(horizon, self.gb_max_s / 2.0):
                ahead.append((self.cur_s + gap, obstacle))
        if not any(obstacle.id == fallback.id and abs(obstacle.s_center - fallback.s_center) < 1e-3
                   for _, obstacle in ahead):
            gap = (fallback.s_center - self.cur_s) % self.gb_max_s
            if gap < self.gb_max_s / 2.0:
                ahead.append((self.cur_s + gap, copy.deepcopy(fallback)))
        return sorted(ahead, key=lambda item: item[0])

    def _cluster_obstacles(self, fallback):
        """Group adjacent static obstacles until a safe raceline exit is possible."""
        if not self.get_parameter("score_cluster_enabled").value:
            gap = (fallback.s_center - self.cur_s) % self.gb_max_s
            return [(self.cur_s + gap, copy.deepcopy(fallback))]
        ahead = self._front_static_obstacles(fallback)
        if not ahead:
            return []
        cluster = [ahead[0]]
        cluster_end = ahead[0][0] + max(ahead[0][1].size, 0.05) / 2.0
        max_gap = self.get_parameter("score_cluster_gap_m").value
        for obstacle_s, obstacle in ahead[1:]:
            obstacle_start = obstacle_s - max(obstacle.size, 0.05) / 2.0
            if obstacle_start > cluster_end + max_gap:
                break
            cluster.append((obstacle_s, obstacle))
            cluster_end = max(cluster_end, obstacle_s + max(obstacle.size, 0.05) / 2.0)
        return cluster

    def _parse_clearances(self, raw_value, source):
        clearances = []
        values = raw_value if isinstance(raw_value, (list, tuple)) else str(raw_value).split(",")
        for value in values:
            try:
                clearances.append(float(str(value).strip()))
            except (AttributeError, TypeError, ValueError):
                self.get_logger().warning(
                    "Ignoring invalid static-score clearance '%s' from %s" % (value, source)
                )
        return [value for value in clearances if value >= 0.0]

    def _load_score_sectors(self):
        """Load optional per-sector candidates from the map speed-sector YAML."""
        config_file = str(self.get_parameter("score_sector_config_file").value).strip()
        if not config_file:
            return []
        try:
            with open(config_file, "r", encoding="utf-8") as stream:
                document = yaml.safe_load(stream) or {}
            parameters = document["speed_sector_tuner"]["ros__parameters"]
            sector_count = int(parameters.get("n_sectors", 0))
            sectors = []
            for index in range(sector_count):
                name = "Sector%d" % index
                sector = parameters.get(name, {})
                raw_clearances = sector.get("score_candidate_clearances")
                clearances = (
                    [] if raw_clearances is None else self._parse_clearances(
                        raw_clearances,
                        "%s.%s" % (os.path.basename(config_file), name),
                    )
                )
                if raw_clearances is not None and not clearances:
                    self.get_logger().warning(
                        "%s.%s has no valid score_candidate_clearances; using the global fallback"
                        % (os.path.basename(config_file), name)
                    )
                sectors.append({
                    "name": name,
                    "start": int(sector["start"]),
                    "end": int(sector["end"]),
                    "clearances": clearances,
                })
            override_count = sum(bool(sector["clearances"]) for sector in sectors)
            if override_count:
                self.get_logger().info(
                    "Loaded static-score clearance overrides for %d sector(s) from %s"
                    % (override_count, config_file)
                )
            return sectors
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            self.get_logger().warning(
                "Could not load static-score sector config %s: %s; using the global fallback"
                % (config_file, exc)
            )
            return []


    def _parameter_event_value(self, parameter):
        """Convert parameter-event scalar values used by speed_scaling.yaml."""
        value_type = parameter.value.type
        if value_type == 1:
            return parameter.value.bool_value
        if value_type == 2:
            return parameter.value.integer_value
        if value_type == 3:
            return parameter.value.double_value
        if value_type == 4:
            return parameter.value.string_value
        return None

    def _score_sector_parameter_event_cb(self, event):
        """Apply per-sector clearance edits without restarting the planner."""
        if event.node.rstrip("/") != "/speed_sector_tuner":
            return
        changed = list(event.new_parameters) + list(event.changed_parameters)
        sectors_by_name = {sector["name"]: sector for sector in self._score_sectors}
        for parameter in changed:
            if (not parameter.name.startswith("Sector")
                    or not parameter.name.endswith(".score_candidate_clearances")):
                continue
            sector_name = parameter.name.split(".")[0]
            clearances = self._parse_clearances(
                self._parameter_event_value(parameter), parameter.name
            )
            if not clearances:
                self.get_logger().warning(
                    "%s has no valid score_candidate_clearances; keeping the previous value"
                    % sector_name
                )
                continue
            sector = sectors_by_name.get(sector_name)
            if sector is None:
                self.get_logger().warning(
                    "Cannot apply %s clearances because its sector boundaries are unavailable"
                    % sector_name
                )
                continue
            sector["clearances"] = clearances
            self.get_logger().info(
                "Live-updated %s score candidate clearances: %s"
                % (sector_name, ",".join("%g" % value for value in clearances))
            )

    def _score_clearances(self, obstacle=None, gb_wpnts=None):
        """Return the obstacle sector's candidates, or the global fallback."""
        if obstacle is not None and gb_wpnts and self._score_sectors:
            waypoint_index = int(self._waypoint_indices([obstacle.s_center], gb_wpnts)[0])
            for sector in self._score_sectors:
                if (sector["start"] <= waypoint_index <= sector["end"]
                        and sector["clearances"]):
                    return sector["clearances"]
        clearances = self._parse_clearances(
            self.get_parameter("score_candidate_clearances").value,
            "score_candidate_clearances",
        )
        return clearances or [0.30, 0.45, 0.60, 0.75]

    @staticmethod
    def _smoothstep(t):
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def _cartesian_points(cartesian):
        points = np.asarray(cartesian, dtype=float)
        if points.ndim != 2:
            return np.empty((0, 2), dtype=float)
        if points.shape[0] == 2:
            points = points.T
        return points[:, :2] if points.shape[1] >= 2 else np.empty((0, 2), dtype=float)

    def _waypoint_indices(self, s_values, gb_wpnts):
        s_track = np.asarray([wpnt.s_m for wpnt in gb_wpnts], dtype=float)
        indices = np.searchsorted(s_track, np.mod(s_values, self.gb_max_s), side="left")
        return np.mod(indices, len(gb_wpnts))

    def _make_candidate(self, obstacle, side, clearance, gb_wpnts):
        gap = (obstacle.s_center - self.cur_s) % self.gb_max_s
        if gap >= self.gb_max_s / 2.0:
            return None
        obstacle_radius = max(obstacle.size, 0.05) / 2.0
        d_apex = obstacle.d_center + obstacle_radius + clearance if side == "left" else obstacle.d_center - obstacle_radius - clearance
        obstacle_s = self.cur_s + gap
        return_distance = self.get_parameter("score_return_distance").value
        exit_s = obstacle_s
        if self.get_parameter("static_hold_l1_enabled").value:
            exit_s += obstacle_radius + max(
                0.0, float(self.get_parameter("static_hold_after_obstacle_m").value)
            )
        end_s = exit_s + return_distance
        intervals = np.diff(np.asarray([wpnt.s_m for wpnt in gb_wpnts], dtype=float))
        intervals = intervals[intervals > 1e-6]
        spacing = max(float(np.median(intervals)) if len(intervals) else 0.05, 0.05)
        count = max(12, int(np.ceil((end_s - self.cur_s) / spacing)) + 1)
        s_unwrapped = np.linspace(self.cur_s, end_s, count)
        d_values = np.empty(count, dtype=float)
        if gap <= 1e-6:
            d_values.fill(d_apex)
            d_values[-1] = 0.0
        else:
            approaching = s_unwrapped <= obstacle_s
            approach_t = np.clip((s_unwrapped[approaching] - self.cur_s) / gap, 0.0, 1.0)
            d_values[approaching] = self.cur_d + (d_apex - self.cur_d) * self._smoothstep(approach_t)
            holding = (s_unwrapped > obstacle_s) & (s_unwrapped <= exit_s)
            d_values[holding] = d_apex
            returning = s_unwrapped > exit_s
            return_t = np.clip((s_unwrapped[returning] - exit_s) / max(return_distance, 1e-6), 0.0, 1.0)
            d_values[returning] = d_apex * (1.0 - self._smoothstep(return_t))
        s_values = np.mod(s_unwrapped, self.gb_max_s)
        try:
            points = self._cartesian_points(self.converter.get_cartesian(s_values, d_values))
        except Exception as exc:
            self.get_logger().warning("Static-score Cartesian conversion failed: %s" % exc)
            return None
        if len(points) < 3 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(d_values)):
            return None
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
        points, s_values, d_values = points[keep], s_values[keep], d_values[keep]
        if len(points) < 3:
            return None
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        try:
            psi, kappa = tph.calc_head_curv_num.calc_head_curv_num(path=points, el_lengths=lengths, is_closed=False)
        except Exception as exc:
            self.get_logger().warning("Static-score curvature calculation failed: %s" % exc)
            return None
        if not np.all(np.isfinite(kappa)) or not np.all(np.isfinite(psi)):
            return None
        indices = self._waypoint_indices(s_values, gb_wpnts)
        half_width = self.width_car / 2.0
        left_clearance = np.asarray([gb_wpnts[i].d_left for i in indices]) - d_values - half_width
        right_clearance = d_values + np.asarray([gb_wpnts[i].d_right for i in indices]) - half_width
        boundary_clearance = float(np.min(np.minimum(left_clearance, right_clearance)))
        obstacle_clearance = float(abs(d_apex - obstacle.d_center) - obstacle_radius - half_width)
        inside = np.asarray([self.map_filter.is_point_inside(point[0], point[1]) for point in points])
        outside_ratio = float(1.0 - np.mean(inside))
        max_curvature = float(np.max(np.abs(kappa)))
        mean_deviation = float(np.mean(np.abs(d_values)))
        score = self.get_parameter("score_obstacle_weight").value * obstacle_clearance
        score += self.get_parameter("score_boundary_weight").value * boundary_clearance
        score -= self.get_parameter("score_curvature_weight").value * max_curvature
        score -= self.get_parameter("score_deviation_weight").value * mean_deviation
        score -= self.get_parameter("score_outside_weight").value * outside_ratio
        if self.last_ot_side and side != self.last_ot_side:
            score -= self.get_parameter("score_switch_penalty").value
        return {"side": side, "score": float(score), "points": points, "s": s_values, "d": d_values,
                "psi": psi, "kappa": kappa, "indices": indices, "obstacle_clearance": obstacle_clearance,
                "boundary_clearance": boundary_clearance, "max_curvature": max_curvature, "outside_ratio": outside_ratio}

    def _make_cluster_candidate(self, obstacle, side, clearance, gb_wpnts):
        """Build one side of a collision-checked path around a static cluster."""
        cluster = self._cluster_obstacles(obstacle)
        if not cluster:
            return None
        entry_s = cluster[0][0]
        exit_s = max(s + max(obs.size, 0.05) / 2.0 for s, obs in cluster)
        if self.get_parameter("static_hold_l1_enabled").value:
            exit_s += max(
                0.0, float(self.get_parameter("static_hold_after_obstacle_m").value)
            )
        if side == "left":
            d_apex = max(obs.d_center + max(obs.size, 0.05) / 2.0 + clearance for _, obs in cluster)
        else:
            d_apex = min(obs.d_center - max(obs.size, 0.05) / 2.0 - clearance for _, obs in cluster)
        return_distance = self.get_parameter("score_return_distance").value
        end_s = exit_s + return_distance
        intervals = np.diff(np.asarray([wpnt.s_m for wpnt in gb_wpnts], dtype=float))
        intervals = intervals[intervals > 1e-6]
        spacing = max(float(np.median(intervals)) if len(intervals) else 0.05, 0.05)
        count = max(12, int(np.ceil((end_s - self.cur_s) / spacing)) + 1)
        s_unwrapped = np.linspace(self.cur_s, end_s, count)
        d_values = np.empty(count, dtype=float)
        approach = s_unwrapped <= entry_s
        approach_t = np.clip((s_unwrapped[approach] - self.cur_s) / max(entry_s - self.cur_s, 1e-6), 0.0, 1.0)
        d_values[approach] = self.cur_d + (d_apex - self.cur_d) * self._smoothstep(approach_t)
        holding = (s_unwrapped > entry_s) & (s_unwrapped <= exit_s)
        d_values[holding] = d_apex
        returning = s_unwrapped > exit_s
        return_t = np.clip((s_unwrapped[returning] - exit_s) / max(return_distance, 1e-6), 0.0, 1.0)
        d_values[returning] = d_apex * (1.0 - self._smoothstep(return_t))
        s_values = np.mod(s_unwrapped, self.gb_max_s)
        try:
            points = self._cartesian_points(self.converter.get_cartesian(s_values, d_values))
        except Exception as exc:
            self.get_logger().warning("Static cluster Cartesian conversion failed: %s" % exc)
            return None
        if len(points) < 3 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(d_values)):
            return None
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
        points, s_values, d_values, s_unwrapped = points[keep], s_values[keep], d_values[keep], s_unwrapped[keep]
        if len(points) < 3:
            return None
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        try:
            psi, kappa = tph.calc_head_curv_num.calc_head_curv_num(path=points, el_lengths=lengths, is_closed=False)
        except Exception as exc:
            self.get_logger().warning("Static cluster curvature calculation failed: %s" % exc)
            return None
        if not np.all(np.isfinite(kappa)) or not np.all(np.isfinite(psi)):
            return None
        indices = self._waypoint_indices(s_values, gb_wpnts)
        half_width = self.width_car / 2.0
        left_clearance = np.asarray([gb_wpnts[i].d_left for i in indices]) - d_values - half_width
        right_clearance = d_values + np.asarray([gb_wpnts[i].d_right for i in indices]) - half_width
        boundary_clearance = float(np.min(np.minimum(left_clearance, right_clearance)))
        if boundary_clearance < 0.0:
            return None
        inside = np.asarray([self.map_filter.is_point_inside(point[0], point[1]) for point in points])
        outside_ratio = float(1.0 - np.mean(inside))
        collision_margin = self.get_parameter("score_collision_margin_m").value
        collision_clearance = float("inf")
        for obstacle_s, checked_obstacle in self._front_static_obstacles(obstacle):
            radius = max(checked_obstacle.size, 0.05) / 2.0
            if obstacle_s + radius < self.cur_s or obstacle_s - radius > end_s:
                continue
            for sample_s in np.clip((obstacle_s - radius, obstacle_s, obstacle_s + radius), self.cur_s, end_s):
                path_d = float(np.interp(sample_s, s_unwrapped, d_values))
                free_dist = abs(path_d - checked_obstacle.d_center) - radius - half_width
                collision_clearance = min(collision_clearance, free_dist)
                if free_dist < collision_margin:
                    return None
        obstacle_clearance = float(min(
            abs(d_apex - obs.d_center) - max(obs.size, 0.05) / 2.0 - half_width
            for _, obs in cluster
        ))
        max_curvature = float(np.max(np.abs(kappa)))
        mean_deviation = float(np.mean(np.abs(d_values)))
        score = self.get_parameter("score_obstacle_weight").value * obstacle_clearance
        score += self.get_parameter("score_boundary_weight").value * boundary_clearance
        score -= self.get_parameter("score_curvature_weight").value * max_curvature
        score -= self.get_parameter("score_deviation_weight").value * mean_deviation
        score -= self.get_parameter("score_outside_weight").value * outside_ratio
        if self.last_ot_side and side != self.last_ot_side:
            score -= self.get_parameter("score_switch_penalty").value
        return {"side": side, "score": float(score), "points": points, "s": s_values, "d": d_values,
                "psi": psi, "kappa": kappa, "indices": indices, "obstacle_clearance": obstacle_clearance,
                "boundary_clearance": boundary_clearance, "max_curvature": max_curvature, "outside_ratio": outside_ratio,
                "cluster_size": len(cluster), "collision_clearance": collision_clearance}

    def _build_waypoints(self, candidate, gb_wpnts):
        wpnts = OTWpntArray()
        wpnts.header.stamp = self.get_clock().now().to_msg()
        wpnts.header.frame_id = "map"
        markers = MarkerArray()
        min_speed = self.get_parameter("score_min_speed").value
        for i, point in enumerate(candidate["points"]):
            speed = max(gb_wpnts[candidate["indices"][i]].vx_mps, min_speed)
            wpnts.wpnts.append(self.xyv_to_wpnts(s=candidate["s"][i], d=candidate["d"][i], x=point[0], y=point[1],
                v=speed, psi=candidate["psi"][i] + np.pi / 2.0, kappa=candidate["kappa"][i], wpnts=wpnts))
            markers.markers.append(self.xyv_to_markers(point[0], point[1], speed, markers))
        return wpnts, markers

    def _publish_score(self, candidate):
        self.static_score_pub.publish(Float32MultiArray(data=[candidate["score"], 1.0 if candidate["side"] == "left" else -1.0,
            candidate["obstacle_clearance"], candidate["boundary_clearance"], candidate["max_curvature"], candidate["outside_ratio"]]))
        if self.get_parameter("score_debug_log").value and time.monotonic() - self._last_score_log_time >= 1.0:
            self._last_score_log_time = time.monotonic()
            self.get_logger().info("static-score side=%s score=%.3f cluster=%d obstacle_clearance=%.3f collision_clearance=%.3f boundary_clearance=%.3f max_curvature=%.3f outside_ratio=%.3f" %
                (candidate["side"], candidate["score"], candidate.get("cluster_size", 1), candidate["obstacle_clearance"],
                 candidate.get("collision_clearance", candidate["obstacle_clearance"]), candidate["boundary_clearance"],
                 candidate["max_curvature"], candidate["outside_ratio"]))

    def loop(self):
        start = time.perf_counter() if self.measuring else None
        wpnts, markers = OTWpntArray(), MarkerArray()
        if self.obs_in_interest is not None and self.gb_scaled_wpnts is not None:
            gb_wpnts = self.gb_scaled_wpnts.wpnts
            candidate_factory = self._make_cluster_candidate if self.get_parameter("score_cluster_enabled").value else self._make_candidate
            candidates = [candidate for clearance in self._score_clearances(self.obs_in_interest, gb_wpnts) for side in ("left", "right")
                          for candidate in [candidate_factory(copy.deepcopy(self.obs_in_interest), side, clearance, gb_wpnts)]
                          if candidate is not None]
            if candidates:
                selected = max(candidates, key=lambda candidate: candidate["score"])
                self.last_ot_side = selected["side"]
                wpnts, markers = self._build_waypoints(selected, gb_wpnts)
                self._publish_spline_samples_markers(selected["points"], [True] * len(selected["points"]))
                self._publish_score(selected)
            else:
                delete = Marker()
                delete.action = Marker.DELETEALL
                delete.header.stamp = self.get_clock().now().to_msg()
                markers.markers.append(delete)
        else:
            delete = Marker()
            delete.action = Marker.DELETEALL
            delete.header.stamp = self.get_clock().now().to_msg()
            markers.markers.append(delete)
        if self.measuring:
            self.latency_pub.publish(Float32(data=float(time.perf_counter() - start)))
        self.evasion_pub.publish(wpnts)
        self.mrks_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = ScoredStaticAvoidancePlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
