#!/usr/bin/env python3
"""Close-range dynamic-obstacle avoidance using the rolling static planner."""

import copy

from f110_msgs.msg import ObstacleArray

import rclpy

from spliner.rolling_static_avoidance_node import RollingStaticAvoidancePlanner


class DynamicRollingAvoidancePlanner(RollingStaticAvoidancePlanner):
    """Ignore distant moving tracks and rolling-replan around nearby ones."""

    def __init__(self):
        """Initialize dynamic tracking before the rolling planner starts."""
        self._dynamic_obstacle_cache = {}
        super().__init__()

        self.declare_parameter('dynamic_static_avoidance_enabled', False)
        self.declare_parameter('dynamic_static_trigger_distance_m', 6.0)
        self.declare_parameter('dynamic_static_release_hysteresis_m', 1.0)
        self.declare_parameter('dynamic_static_prediction_sec', 0.25)
        self.declare_parameter('dynamic_static_extra_margin_m', 0.10)
        self.declare_parameter('dynamic_static_tracking_hold_sec', 0.40)
        self.declare_parameter('dynamic_static_acceleration_mps2', 1.5)

        if not self.get_parameter(
            'dynamic_static_avoidance_enabled'
        ).value:
            self.get_logger().warning(
                'Dynamic rolling planner was launched while disabled; '
                'it will publish no path.'
            )
        else:
            self.get_logger().warning(
                'Close-range dynamic rolling avoidance enabled '
                '(trigger %.2f m).'
                % self.get_parameter(
                    'dynamic_static_trigger_distance_m'
                ).value
            )

    def behavior_cb(self, _data):
        """Use tracking directly instead of sector-gated behavior targets."""

    def _predicted_envelope(self, obstacle):
        """Convert a moving track to a planning-only swept square."""
        envelope = copy.deepcopy(obstacle)
        prediction_sec = max(
            0.0,
            float(
                self.get_parameter('dynamic_static_prediction_sec').value
            ),
        )
        margin = max(
            0.0,
            float(
                self.get_parameter('dynamic_static_extra_margin_m').value
            ),
        )
        delta_s = float(obstacle.vs) * prediction_sec
        delta_d = float(obstacle.vd) * prediction_sec
        envelope.s_center = float(obstacle.s_center) + 0.5 * delta_s
        if self.gb_max_s:
            envelope.s_center %= self.gb_max_s
        envelope.d_center = float(obstacle.d_center) + 0.5 * delta_d
        envelope.size = max(float(obstacle.size), 0.05) + max(
            abs(delta_s), abs(delta_d)
        ) + 2.0 * margin
        envelope.s_start = envelope.s_center - envelope.size / 2.0
        envelope.s_end = envelope.s_center + envelope.size / 2.0
        envelope.d_right = envelope.d_center - envelope.size / 2.0
        envelope.d_left = envelope.d_center + envelope.size / 2.0
        return envelope

    def _tracked_obstacles_cb(self, data: ObstacleArray):
        """Cache tracks briefly to survive a single perception dropout."""
        if not self.get_parameter(
            'dynamic_static_avoidance_enabled'
        ).value:
            self._tracked_static_obstacles = []
            self.obs_in_interest = None
            return

        now_sec = self.get_clock().now().nanoseconds * 1e-9
        visible_ids = set()
        for obstacle in data.obstacles:
            if obstacle.is_static:
                continue
            visible_ids.add(obstacle.id)
            self._dynamic_obstacle_cache[obstacle.id] = (
                copy.deepcopy(obstacle), now_sec
            )

        hold_sec = max(
            0.0,
            float(
                self.get_parameter('dynamic_static_tracking_hold_sec').value
            ),
        )
        cached_items = list(self._dynamic_obstacle_cache.items())
        for obstacle_id, (_, stamp_sec) in cached_items:
            missing = obstacle_id not in visible_ids
            if missing and now_sec - stamp_sec > hold_sec:
                del self._dynamic_obstacle_cache[obstacle_id]

        self._tracked_static_obstacles = [
            self._predicted_envelope(obstacle)
            for obstacle, _ in self._dynamic_obstacle_cache.values()
        ]
        nearby = self._rolling_front_static_obstacles()
        self.obs_in_interest = copy.deepcopy(nearby[0][1]) if nearby else None

    def _rolling_front_static_obstacles(
        self, fallback=None, unwrapped_base_s=None
    ):
        """Return envelopes only inside the configured activation distance."""
        if (
            not self.get_parameter(
                'dynamic_static_avoidance_enabled'
            ).value
            or self.cur_s is None
            or not self.gb_max_s
        ):
            return []

        trigger = max(
            0.0,
            float(
                self.get_parameter('dynamic_static_trigger_distance_m').value
            ),
        )
        if self._active_candidate is not None:
            trigger += max(
                0.0,
                float(
                    self.get_parameter(
                        'dynamic_static_release_hysteresis_m'
                    ).value
                ),
            )
        horizon = min(trigger, self.gb_max_s / 2.0)
        obstacles = [
            copy.deepcopy(obs) for obs in self._tracked_static_obstacles
        ]
        if (
            fallback is not None
            and not self._contains_obstacle(obstacles, fallback)
        ):
            obstacles.append(copy.deepcopy(fallback))

        base_s = (
            self.cur_s
            if unwrapped_base_s is None
            else float(unwrapped_base_s)
        )
        ahead = []
        for obstacle in obstacles:
            center_gap = (obstacle.s_center - self.cur_s) % self.gb_max_s
            obstacle_radius = max(obstacle.size, 0.05) / 2.0
            front_gap = max(0.0, center_gap - obstacle_radius)
            in_front = center_gap < self.gb_max_s / 2.0
            if in_front and front_gap <= horizon:
                ahead.append((base_s + center_gap, obstacle))
        return sorted(ahead, key=lambda item: item[0])

    def _initial_seed(self, front_obstacles, collision_margin):
        """Select the nearest envelope intersecting the ego corridor."""
        if self.obs_in_interest is not None:
            return copy.deepcopy(self.obs_in_interest)
        half_width = self.width_car / 2.0
        for _, obstacle in front_obstacles:
            radius = max(obstacle.size, 0.05) / 2.0
            clearance = abs(obstacle.d_center) - radius - half_width
            if clearance < collision_margin:
                return copy.deepcopy(obstacle)
        return None


def main(args=None):
    """Run the dynamic rolling avoidance node."""
    rclpy.init(args=args)
    node = DynamicRollingAvoidancePlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
