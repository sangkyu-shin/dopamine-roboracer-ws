#!/usr/bin/env python3

import os
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult, ParameterDescriptor
import yaml

from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import WpntArray, BehaviorStrategy, ObstacleArray
from sensor_msgs.msg import LaserScan
from frenet_conversion.frenet_converter import FrenetConverter
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32, Bool
from tf_transformations import euler_from_quaternion, quaternion_from_euler
from visualization_msgs.msg import Marker, MarkerArray

from controller.combined.src.Controller import Controller
from controller.ftg.ftg import FTG
from controller.risk.risk_gap_layer import RiskAwareGapLayer


# tunable L1 params (ROS1 controller.cfg / dyn_controller). All consumed by the
# Controller; live-tunable + saved to controller.yaml.
L1_PARAMS = [
    't_clip_min', 't_clip_max', 'm_l1', 'q_l1', 'speed_lookahead', 'lat_err_coeff',
    'acc_scaler_for_steer', 'dec_scaler_for_steer', 'start_scale_speed',
    'end_scale_speed', 'downscale_factor', 'static_avoidance_downscale_factor',
    'speed_lookahead_for_steer',
    'trailing_gap', 'trailing_vel_gain', 'trailing_p_gain', 'trailing_i_gain',
    'trailing_d_gain', 'blind_trailing_speed', 'curvature_factor',
    'speed_factor_for_lat_err', 'speed_factor_for_curvature', 'KP', 'KI', 'KD',
    'heading_error_thres', 'steer_gain_for_speed', 'future_constant', 'AEB_thres',
    'speed_diff_thres', 'start_speed', 'start_curvature_factor',
    'max_steer_rate_rad_s',
    'interpolate_lookahead_enabled',
]

# Opt-in IMU slip protection. These parameters affect only the final speed
# command (and optionally the future-state prediction); with the feature
# disabled, the controller follows its pre-existing L1/PID path unchanged.
SLIP_PROTECTION_PARAMS = [
    'slip_protection_enabled', 'slip_speed_weight', 'slip_threshold_rad',
    'slip_full_scale_rad', 'slip_min_speed_ratio', 'slip_min_speed_mps',
    'slip_filter_alpha', 'slip_imu_future_weight',
]

SLIP_PROTECTION_DEFAULTS = {
    'slip_protection_enabled': False,
    'slip_speed_weight': 0.25,
    'slip_threshold_rad': 0.05,
    'slip_full_scale_rad': 0.15,
    'slip_min_speed_ratio': 0.65,
    'slip_min_speed_mps': 2.0,
    'slip_filter_alpha': 0.10,
    'slip_imu_future_weight': 0.0,
}

# Experimental distance-preview / dual-lookahead controller. All defaults are
# inert so existing launch files retain the historical L1 calculation.
ENHANCED_LATERAL_PARAMS = [
    'enhanced_lateral_control_enabled', 'enhanced_preview_time_sec',
    'enhanced_preview_min_m', 'enhanced_preview_max_m',
    'enhanced_curvature_max_blend', 'enhanced_curvature_distance_decay',
    'enhanced_curve_lookahead_gain', 'enhanced_lookahead_enter_alpha',
    'enhanced_lookahead_exit_alpha', 'enhanced_far_lookahead_scale',
    'enhanced_dual_curvature_low', 'enhanced_dual_curvature_high',
    'enhanced_feedforward_gain',
]

ENHANCED_LATERAL_DEFAULTS = {
    'enhanced_lateral_control_enabled': False,
    'enhanced_preview_time_sec': 0.8,
    'enhanced_preview_min_m': 2.0,
    'enhanced_preview_max_m': 8.0,
    'enhanced_curvature_max_blend': 0.6,
    'enhanced_curvature_distance_decay': 1.5,
    'enhanced_curve_lookahead_gain': 0.35,
    'enhanced_lookahead_enter_alpha': 0.45,
    'enhanced_lookahead_exit_alpha': 0.08,
    'enhanced_far_lookahead_scale': 1.35,
    'enhanced_dual_curvature_low': 0.08,
    'enhanced_dual_curvature_high': 0.45,
    'enhanced_feedforward_gain': 0.25,
}

STATIC_HOLD_L1_PARAMS = [
    'static_hold_l1_enabled', 'static_hold_after_obstacle_m',
    'static_hold_l1_min_distance_m', 'static_hold_obstacle_horizon_m',
]

STATIC_HOLD_L1_DEFAULTS = {
    'static_hold_l1_enabled': False,
    'static_hold_after_obstacle_m': 0.70,
    'static_hold_l1_min_distance_m': 0.60,
    'static_hold_obstacle_horizon_m': 20.0,
}

def _enhanced_lateral_env_default(name, default):
    raw = os.environ.get('DOPAMINE_' + name.upper())
    if raw is None:
        return default
    if isinstance(default, bool):
        return RiskAwareGapLayer._as_bool(raw)
    try:
        return float(raw)
    except ValueError:
        return default


# FTG params live-tunable via rqt (controller.yaml). Mapped onto the FTG instance
# in dyn_param_cb. Disparity-extender tunables are in metres/degrees.
FTG_PARAMS = [
    'ftg_profile', 'ftg_debug', 'ftg_max_lidar_dist', 'ftg_max_speed', 'ftg_track_width',
    'ftg_front_fov_deg', 'ftg_smooth_deg', 'ftg_disp_thresh', 'ftg_bubble_m',
    'ftg_steer_ema', 'ftg_max_steer',
]

RISK_GAP_PARAMS = [
    'risk_gap_enabled', 'risk_gap_max_lidar_dist', 'risk_gap_front_fov_deg',
    'risk_gap_smooth_deg', 'risk_gap_disp_thresh', 'risk_gap_bubble_m',
    'risk_gap_track_width', 'risk_gap_safe_distance',
    'risk_gap_obstacle_enter_dist', 'risk_gap_obstacle_hard_dist',
    'risk_gap_max_steer', 'risk_gap_steer_blend_max',
    'risk_gap_smoothing_alpha', 'risk_gap_speed_floor_ratio',
    'risk_gap_emergency_threshold', 'risk_gap_emergency_speed_ratio',
    'risk_gap_curvature_low', 'risk_gap_curvature_high',
    'risk_gap_tracking_low', 'risk_gap_tracking_high',
    'risk_gap_curvature_weight', 'risk_gap_steering_weight',
    'risk_gap_obstacle_weight', 'risk_gap_tracking_weight',
    'risk_gap_recovery_weight', 'risk_gap_debug_log',
]

ACCEL_BOOST_PARAMS = [
    'accel_boost_enabled', 'accel_boost_min_front_dist',
    'accel_boost_front_fov_deg', 'accel_boost_curvature_max',
    'accel_boost_steer_max', 'accel_boost_speed_margin',
    'accel_boost_gain', 'accel_boost_max_extra_speed',
    'accel_boost_max_speed', 'accel_boost_risk_max',
    'accel_boost_obstacle_max', 'accel_boost_debug_log',
]


class ControllerManager(Node):
    """ROS2 port of the ROS1 unicorn controller_manager (Pure-Pursuit only; the
    MAP / steering-lookup branch was intentionally removed).

    Subscribes /behavior_strategy, /car_state/odom, /imu/data,
    /car_state/odom_frenet, /scan, /vesc/odom, /save_start_traj.
    Publishes the ackermann command (default high_level/ackermann_cmd -> simple_mux),
    plus lookahead/future/trailing/l1 visualization.
    """

    def __init__(self):
        super().__init__('controller_manager',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)

        self.name = "controller_manager"
        self.loop_rate = 50  # rate in hertz
        self.scan = None
        self.scan_received_time = float("-inf")
        self.accel_boost_front_min = float('nan')
        self._save_requested = False
        self._last_missing_scan_log = 0.0

        self.mapping = self._get_param('mapping', False)

        # state shared with callbacks
        self.position_in_map = []
        self.position_in_map_frenet = []
        self.waypoint_list_in_map = []
        self.waypoint_array_in_map = None
        self.waypoint_s = None
        # Experiment-only velocity overlay. It is inert unless the speed-profile
        # launcher publishes the matching waypoint array.
        self.speed_profile_speeds = None
        self.speed_profile_points = None
        self.speed_profile_received_time = float("-inf")
        self.speed_profile_timeout_sec = self._get_param("speed_profile_timeout_sec", 0.25)
        self.speed_now = 0
        self.acc_now = np.zeros(10)
        self.speed_now_y = 0
        self.yaw_rate = 0
        self.waypoint_safety_counter = 0
        self.opponent = [0, 0, 0, False, True]  # s, d, vs, is_static, is_visible
        self.state = ""
        self.static_avoidance_active = False
        self.rolling_search_max_speed = self._get_param('rolling_search_max_speed', 0.5)
        self.rolling_search_slow_distance_m = self._get_param('rolling_search_slow_distance_m', 1.5)
        self.rolling_search_stop_distance_m = self._get_param('rolling_search_stop_distance_m', 0.55)
        self.rolling_search_front_fov_deg = self._get_param('rolling_search_front_fov_deg', 30.0)
        self.rolling_search_scan_timeout_sec = self._get_param('rolling_search_scan_timeout_sec', 0.25)
        self.rolling_search_max_lateral_m = self._get_param('rolling_search_max_lateral_m', 0.45)
        self.static_obstacles = []
        self._static_hold_target = None
        self._racing_gap_escape_started = False
        self._racing_gap_wall_side = None
        self._racing_gap_obstacle_xy_size = None
        self._racing_gap_rejoin_started = False
        self._racing_gap_rejoin_visible_cycles = 0
        self._racing_gap_stop_required = False
        self.trailing_command = 2
        self.i_gap = 0
        self.curvature_waypoints = 0
        self.last_l1_distance = 0.0
        self.converter = None
        self.controller = None
        self.waypoints = None
        self.track_length = None
        self.timer = None

        self.use_sim = self._get_param('sim', False)
        self.wheelbase = self._get_param('wheelbase', 0.321)
        self.measuring = self._get_param('measure', False)
        self.state_machine_rate = self._get_param('state_machine_rate', 40)

        # save-back path (controller.yaml in stack_master/config)
        try:
            from ament_index_python.packages import get_package_share_directory
            default_yaml = os.path.join(
                get_package_share_directory('stack_master'), 'config', 'controller.yaml')
        except Exception:
            default_yaml = ''
        self.save_yaml_path = self._get_param('save_yaml_path', default_yaml)

        # load all L1 params into members (startup-apply; mirror ROS1 init)
        for p in L1_PARAMS:
            setattr(self, p, self._get_param(p, False if p == 'interpolate_lookahead_enabled' else None))

        # Keep the standard race flow unchanged unless this opt-in protection
        # is enabled in controller.yaml or through a live ROS parameter update.
        for p, default in SLIP_PROTECTION_DEFAULTS.items():
            value = self._get_param(p, default)
            if p == 'slip_protection_enabled':
                value = RiskAwareGapLayer._as_bool(value)
            else:
                value = float(value)
            setattr(self, p, value)

        for p, default in ENHANCED_LATERAL_DEFAULTS.items():
            startup_default = _enhanced_lateral_env_default(p, default)
            value = self._get_param(p, startup_default)
            if p == 'enhanced_lateral_control_enabled':
                value = RiskAwareGapLayer._as_bool(value)
            else:
                value = float(value)
            setattr(self, p, value)

        for p, default in STATIC_HOLD_L1_DEFAULTS.items():
            value = self._get_param(p, default)
            if p == 'static_hold_l1_enabled':
                value = RiskAwareGapLayer._as_bool(value)
            else:
                value = float(value)
            setattr(self, p, value)

        # Publishers (ROS1 topic names kept)
        self.lookahead_pub = self.create_publisher(Marker, 'lookahead_point', 10)
        # steering-direction arrow on its own topic (was on lookahead_point with the
        # point marker; RViz2's singular-Marker display drops one of two ids at 100Hz)
        self.steering_pub = self.create_publisher(Marker, 'lookahead_steering', 10)
        self.future_position_pub = self.create_publisher(Marker, 'future_position', 10)
        self.trailing_pub = self.create_publisher(Marker, 'trailing_opponent_marker', 10)
        self.l1_pub = self.create_publisher(Point, 'l1_distance', 10)
        self.predict_pub = self.create_publisher(MarkerArray, '/controller_prediction/markers', 10)
        self.publish_topic = self._get_param('drive_topic', '/vesc/high_level/ackermann_cmd')
        self.drive_pub = self.create_publisher(AckermannDriveStamped, self.publish_topic, 10)
        self.risk_gap_pub = self.create_publisher(Point, '/controller/risk_gap', 10)
        self.accel_boost_pub = self.create_publisher(Point, '/controller/accel_boost', 10)
        if self.measuring:
            self.measure_pub = self.create_publisher(Float32, '/controller/latency', 10)

        # FTG controller (params injected from /state_machine/* equivalents)
        self.ftg_controller = FTG(
            node=self,
            mapping=False,
            debug=self._get_param('ftg_debug', False),
            max_lidar_dist=self._get_param('ftg_max_lidar_dist', 10.0),
            max_speed=self._get_param('ftg_max_speed', 1.5),
            track_width=self._get_param('ftg_track_width', 2.0),
            front_fov_deg=self._get_param('ftg_front_fov_deg', 90.0),
            smooth_deg=self._get_param('ftg_smooth_deg', 1.0),
            disp_thresh=self._get_param('ftg_disp_thresh', 0.5),
            bubble_m=self._get_param('ftg_bubble_m', 0.30),
            steer_ema=self._get_param('ftg_steer_ema', 0.0),
            max_steer=self._get_param('ftg_max_steer', 0.4),
        )
        # Separate controller used only by the rolling planner's explicit
        # no-valid-path request. Legacy FTGONLY and mapping remain unchanged.
        self.racing_ftg_controller = FTG(
            node=self,
            mapping=False,
            profile=self._get_param('ftg_profile', 'legacy'),
            wheelbase=self.wheelbase,
            debug=self._get_param('racing_ftg_debug', False),
            max_lidar_dist=self._get_param('racing_ftg_max_lidar_dist', 6.0),
            max_speed=self._get_param('racing_ftg_max_speed', 3.0),
            track_width=self._get_param('racing_ftg_track_width', 0.6),
            front_fov_deg=self._get_param('racing_ftg_front_fov_deg', 100.0),
            smooth_deg=self._get_param('racing_ftg_smooth_deg', 1.0),
            disp_thresh=self._get_param('racing_ftg_disp_thresh', 0.5),
            bubble_m=self._get_param('racing_ftg_bubble_m', 0.30),
            steer_ema=self._get_param('racing_ftg_steer_ema', 0.0),
            max_steer=self._get_param('racing_ftg_max_steer', 0.4),
            racing_min_gap_width_m=self._get_param('racing_ftg_min_gap_width_m', 0.45),
            racing_lateral_accel_mps2=self._get_param('racing_ftg_lateral_accel_mps2', 2.5),
            racing_braking_decel_mps2=self._get_param('racing_ftg_braking_decel_mps2', 4.0),
            racing_min_ttc_sec=self._get_param('racing_ftg_min_ttc_sec', 0.70),
            racing_stop_margin_m=self._get_param('racing_ftg_stop_margin_m', 0.45),
            racing_lookahead_base_m=self._get_param('racing_ftg_lookahead_base_m', 1.0),
            racing_lookahead_speed_gain=self._get_param('racing_ftg_lookahead_speed_gain', 0.5),
            racing_lookahead_min_m=self._get_param('racing_ftg_lookahead_min_m', 1.2),
            racing_lookahead_max_m=self._get_param('racing_ftg_lookahead_max_m', 3.0),
            racing_clearance_weight=self._get_param('racing_ftg_clearance_weight', 0.40),
            racing_forward_weight=self._get_param('racing_ftg_forward_weight', 0.25),
            racing_width_weight=self._get_param('racing_ftg_width_weight', 0.20),
            racing_continuity_weight=self._get_param('racing_ftg_continuity_weight', 0.15),
            racing_gap_center_weight=self._get_param('racing_ftg_gap_center_weight', 0.0),
            racing_goal_weight=self._get_param('racing_ftg_goal_weight', 0.0),
        )
        self.racing_ftg_goal_lookahead_m = self._get_param(
            'racing_ftg_goal_lookahead_m', 4.0)
        self.racing_ftg_goal_lookahead_min_m = self._get_param(
            'racing_ftg_goal_lookahead_min_m', 2.0)
        self.racing_ftg_goal_lookahead_max_m = self._get_param(
            'racing_ftg_goal_lookahead_max_m', 6.0)
        self.racing_ftg_goal_enable_lateral_m = self._get_param(
            'racing_ftg_goal_enable_lateral_m', 0.9)
        self.racing_ftg_pre_escape_goal_scale = self._get_param(
            'racing_ftg_pre_escape_goal_scale', 1.0)
        self.racing_ftg_obstacle_pass_margin_m = self._get_param(
            'racing_ftg_obstacle_pass_margin_m', 0.20)
        self.racing_ftg_rejoin_visibility_margin_m = self._get_param(
            'racing_ftg_rejoin_visibility_margin_m', 0.35)
        self.racing_ftg_rejoin_visible_cycles = int(self._get_param(
            'racing_ftg_rejoin_visible_cycles', 3))
        self.racing_ftg_occluded_goal_scale = self._get_param(
            'racing_ftg_occluded_goal_scale', 0.25)
        self.racing_ftg_wall_distance_m = self._get_param(
            'racing_ftg_wall_distance_m', 0.9)
        self.racing_ftg_wall_follow_gain = self._get_param(
            'racing_ftg_wall_follow_gain', 0.9)
        self.racing_ftg_wall_follow_max_angle_rad = math.radians(self._get_param(
            'racing_ftg_wall_follow_max_angle_deg', 40.0))
        self.racing_ftg_wall_follow_radial_max_rad = math.radians(self._get_param(
            'racing_ftg_wall_follow_radial_max_deg', 35.0))
        self.racing_ftg_wall_follow_weight_scale = self._get_param(
            'racing_ftg_wall_follow_weight_scale', 0.60)
        self.racing_ftg_escape_obstacle_distance_m = self._get_param(
            'racing_ftg_escape_obstacle_distance_m', 3.0)
        self.risk_gap_layer = RiskAwareGapLayer(
            enabled=self._get_param('risk_gap_enabled', False),
            max_lidar_dist=self._get_param('risk_gap_max_lidar_dist', 8.0),
            front_fov_deg=self._get_param('risk_gap_front_fov_deg', 100.0),
            smooth_deg=self._get_param('risk_gap_smooth_deg', 1.0),
            disp_thresh=self._get_param('risk_gap_disp_thresh', 0.5),
            bubble_m=self._get_param('risk_gap_bubble_m', 0.35),
            track_width=self._get_param('risk_gap_track_width', 1.8),
            safe_distance=self._get_param('risk_gap_safe_distance', 1.0),
            obstacle_enter_dist=self._get_param('risk_gap_obstacle_enter_dist', 1.8),
            obstacle_hard_dist=self._get_param('risk_gap_obstacle_hard_dist', 0.75),
            max_steer=self._get_param('risk_gap_max_steer', 0.4),
            steer_blend_max=self._get_param('risk_gap_steer_blend_max', 0.35),
            risk_smoothing_alpha=self._get_param('risk_gap_smoothing_alpha', 0.4),
            speed_floor_ratio=self._get_param('risk_gap_speed_floor_ratio', 0.35),
            emergency_threshold=self._get_param('risk_gap_emergency_threshold', 0.82),
            emergency_speed_ratio=self._get_param('risk_gap_emergency_speed_ratio', 0.35),
            curvature_low=self._get_param('risk_gap_curvature_low', 0.08),
            curvature_high=self._get_param('risk_gap_curvature_high', 0.5),
            tracking_low=self._get_param('risk_gap_tracking_low', 0.25),
            tracking_high=self._get_param('risk_gap_tracking_high', 0.9),
            curvature_weight=self._get_param('risk_gap_curvature_weight', 1.0),
            steering_weight=self._get_param('risk_gap_steering_weight', 0.8),
            obstacle_weight=self._get_param('risk_gap_obstacle_weight', 1.4),
            tracking_weight=self._get_param('risk_gap_tracking_weight', 0.8),
            recovery_weight=self._get_param('risk_gap_recovery_weight', 0.7),
        )
        self.risk_gap_debug_log = RiskAwareGapLayer._as_bool(
            self._get_param('risk_gap_debug_log', False))
        self._last_risk_gap_log = 0.0

        self.accel_boost_enabled = RiskAwareGapLayer._as_bool(
            self._get_param('accel_boost_enabled', False))
        self.accel_boost_min_front_dist = self._get_param('accel_boost_min_front_dist', 1.2)
        self.accel_boost_front_fov_deg = self._get_param('accel_boost_front_fov_deg', 20.0)
        self.accel_boost_curvature_max = self._get_param('accel_boost_curvature_max', 0.2)
        self.accel_boost_steer_max = self._get_param('accel_boost_steer_max', 0.25)
        self.accel_boost_speed_margin = self._get_param('accel_boost_speed_margin', 0.4)
        self.accel_boost_gain = self._get_param('accel_boost_gain', 0.4)
        self.accel_boost_max_extra_speed = self._get_param('accel_boost_max_extra_speed', 1.0)
        self.accel_boost_max_speed = self._get_param('accel_boost_max_speed', 0.0)
        self.accel_boost_risk_max = self._get_param('accel_boost_risk_max', 0.8)
        self.accel_boost_obstacle_max = self._get_param('accel_boost_obstacle_max', 1.0)
        self.accel_boost_debug_log = RiskAwareGapLayer._as_bool(
            self._get_param('accel_boost_debug_log', False))
        self._last_accel_boost_log = 0.0

        # Subscribers
        self.create_subscription(BehaviorStrategy, '/behavior_strategy', self.behavior_cb, 10)
        self.create_subscription(WpntArray, '/speed_governor/local_waypoints',
                                 self.speed_profile_cb, 10)
        self.create_subscription(Odometry, '/car_state/odom', self.odom_cb, 10)
        self.create_subscription(Imu, '/imu/data', self.imu_cb, 10)
        self.create_subscription(Odometry, '/car_state/odom_frenet', self.car_state_frenet_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/vesc/odom', self.vesc_odom_cb, 10)
        self.create_subscription(Bool, '/save_start_traj', self.save_start_traj_cb, 10)
        self.create_subscription(
            Bool, '/state_machine/static_avoidance_active',
            self.static_avoidance_active_cb, 10)
        self.create_subscription(
            ObstacleArray, '/tracking/obstacles', self.static_obstacles_cb, 10)
        self.create_subscription(
            Bool, '/planner/avoidance/rolling_gap_stop_required',
            self.racing_gap_stop_cb, 10)
        # global waypoints to build the FrenetConverter + Controller lazily
        self.create_subscription(WpntArray, '/global_waypoints', self.global_wpnts_cb, 10)

        # live param tuning (ROS1 dynamic_reconfigure)
        self.add_on_set_parameters_callback(self.dyn_param_cb)

        # 50 Hz control loop (gated until lazy-init done)
        self.timer = self.create_timer(1.0 / self.loop_rate, self.control_loop)
        if self.mapping:
            self.get_logger().info(
                f"[{self.name}] up in mapping/FTG mode; waiting for /scan...")
        else:
            self.get_logger().info(
                f"[{self.name}] up; waiting for /global_waypoints + state...")

    # ---- param helpers ----
    def _get_param(self, name, default=None):
        if not self.has_parameter(name):
            if default is None:
                self.get_logger().error(f'[{self.name}] missing required parameter: {name}')
                return None
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _num(self, name):
        # int-or-double tolerant read for the L1 params
        p = self.get_parameter(name)
        v = p.value
        return v

    ############################################ LAZY INIT ############################################
    def global_wpnts_cb(self, data: WpntArray):
        if self.controller is not None:
            return
        if len(data.wpnts) < 2:
            return
        self.waypoints = np.array([[wpnt.x_m, wpnt.y_m] for wpnt in data.wpnts])
        self.waypoint_s = np.array([wpnt.s_m for wpnt in data.wpnts])
        # ROS1 read /global_republisher/track_length; derive from the waypoints' s_m
        self.track_length = data.wpnts[-1].s_m
        self.converter = FrenetConverter(self.waypoints[:, 0], self.waypoints[:, 1])
        self.controller = Controller(
            self.t_clip_min, self.t_clip_max, self.m_l1, self.q_l1,
            self.curvature_factor,
            self.KP, self.KI, self.KD, self.heading_error_thres, self.steer_gain_for_speed,
            self.future_constant,
            self.speed_lookahead, self.lat_err_coeff, self.acc_scaler_for_steer,
            self.dec_scaler_for_steer, self.start_scale_speed, self.end_scale_speed,
            self.downscale_factor, self.static_avoidance_downscale_factor,
            self.speed_lookahead_for_steer,
            self.trailing_gap, self.trailing_vel_gain, self.trailing_p_gain,
            self.trailing_i_gain, self.trailing_d_gain, self.blind_trailing_speed,
            self.loop_rate, self.wheelbase,
            self.speed_factor_for_lat_err, self.speed_factor_for_curvature,
            self.speed_diff_thres, self.start_speed, self.start_curvature_factor,
            self.AEB_thres,
            self.converter,
            predict_pub=self.predict_pub,
            max_steer_rate_rad_s=self.max_steer_rate_rad_s,
            interpolate_lookahead_enabled=self.interpolate_lookahead_enabled,
            logger_info=self.get_logger().info,
            logger_warn=self.get_logger().warning,
            **{p: getattr(self, p) for p in SLIP_PROTECTION_PARAMS},
            **{p: getattr(self, p) for p in ENHANCED_LATERAL_PARAMS},
        )
        self.controller.speed_now = self.speed_now
        self.controller.yaw_rate = self.yaw_rate
        self.controller.static_avoidance_active = self.static_avoidance_active
        for p in STATIC_HOLD_L1_PARAMS:
            setattr(self.controller, p, getattr(self, p))
        self.get_logger().info(f"[{self.name}] initialized FrenetConverter + Controller. Ready!")

    ############################################ CALLBACKS ############################################
    def save_start_traj_cb(self, msg):
        if self.controller is not None:
            self.controller.boost_mode = True
            self.controller.cur_state_speed = self.controller.start_speed

    def static_avoidance_active_cb(self, msg: Bool):
        """Use the selected static-path signal instead of OVERTAKE alone."""
        self.static_avoidance_active = bool(msg.data)
        if self.controller is not None:
            self.controller.static_avoidance_active = self.static_avoidance_active

    def static_obstacles_cb(self, msg: ObstacleArray):
        self.static_obstacles = [obstacle for obstacle in msg.obstacles if obstacle.is_static]

    def racing_gap_stop_cb(self, msg: Bool):
        self._racing_gap_stop_required = bool(msg.data)

    def _static_hold_l1_limit(self):
        """Distance to the active obstacle's hold/rejoin boundary.

        The target is latched while static avoidance is selected, so a brief
        tracking dropout cannot expose the return suffix before the obstacle's
        rear edge has passed the ego Frenet reference.
        """
        if (not self.static_hold_l1_enabled or not self.static_avoidance_active
                or self.track_length is None or len(self.position_in_map_frenet) == 0):
            self._static_hold_target = None
            return None

        track_length = float(self.track_length)
        if track_length <= 0.0:
            return None
        car_s = float(self.position_in_map_frenet[0])

        def signed_gap(obstacle_s):
            return (float(obstacle_s) - car_s + track_length / 2.0) % track_length - track_length / 2.0

        if self._static_hold_target is not None:
            target_id = self._static_hold_target['id']
            for obstacle in self.static_obstacles:
                if obstacle.id == target_id:
                    self._static_hold_target = {
                        'id': obstacle.id,
                        's': float(obstacle.s_center),
                        'radius': max(float(obstacle.size), 0.05) / 2.0,
                    }
                    break

        if self._static_hold_target is None:
            candidates = []
            horizon = max(0.0, self.static_hold_obstacle_horizon_m)
            for obstacle in self.static_obstacles:
                radius = max(float(obstacle.size), 0.05) / 2.0
                gap = signed_gap(obstacle.s_center)
                if gap + radius >= 0.0 and gap <= horizon:
                    candidates.append((gap, obstacle, radius))
            if not candidates:
                return None
            _, obstacle, radius = min(candidates, key=lambda item: item[0])
            self._static_hold_target = {
                'id': obstacle.id,
                's': float(obstacle.s_center),
                'radius': radius,
            }

        gap = signed_gap(self._static_hold_target['s'])
        rear_edge_distance = gap + self._static_hold_target['radius']
        if rear_edge_distance < 0.0:
            self._static_hold_target = None
            return None
        hold_end_distance = rear_edge_distance + max(0.0, self.static_hold_after_obstacle_m)
        return max(self.static_hold_l1_min_distance_m, hold_end_distance)

    def scan_cb(self, data: LaserScan):
        self.scan = data
        self.scan_received_time = time.monotonic()
        self.accel_boost_front_min = self._scan_front_min(data, self.accel_boost_front_fov_deg)
        self.risk_gap_layer.update_scan(data)

    def dyn_param_cb(self, params):
        # ROS2 replacement for /dyn_controller/parameter_updates: live-update the
        # L1 params on the manager AND the Controller instance (mirror ROS1 l1_params_cb).
        # This is an on-set-parameters callback (fires BEFORE commit), so it must NOT
        # call set_parameters() itself -> save-back is deferred to the timer.
        for param in params:
            name = param.name
            if name in L1_PARAMS:
                setattr(self, name, param.value)
                if self.controller is not None:
                    setattr(self.controller, name, param.value)
            elif name in SLIP_PROTECTION_PARAMS:
                value = (RiskAwareGapLayer._as_bool(param.value)
                         if name == 'slip_protection_enabled' else float(param.value))
                setattr(self, name, value)
                if self.controller is not None:
                    setattr(self.controller, name, value)
            elif name in ENHANCED_LATERAL_PARAMS:
                value = (RiskAwareGapLayer._as_bool(param.value)
                         if name == 'enhanced_lateral_control_enabled' else float(param.value))
                setattr(self, name, value)
                if self.controller is not None:
                    setattr(self.controller, name, value)
                    if name == 'enhanced_lateral_control_enabled' and not value:
                        self.controller._filtered_enhanced_lookahead = None
            elif name in STATIC_HOLD_L1_PARAMS:
                value = (RiskAwareGapLayer._as_bool(param.value)
                         if name == 'static_hold_l1_enabled' else float(param.value))
                setattr(self, name, value)
                if self.controller is not None:
                    setattr(self.controller, name, value)
                if name == 'static_hold_l1_enabled' and not value:
                    self._static_hold_target = None
            elif name in FTG_PARAMS:
                self._apply_ftg_param(name, param.value)
            elif name in RISK_GAP_PARAMS:
                self._apply_risk_gap_param(name, param.value)
            elif name in ACCEL_BOOST_PARAMS:
                self._apply_accel_boost_param(name, param.value)
            elif name == 'save_params' and param.value:
                self._save_requested = True
        return SetParametersResult(successful=True)

    def _apply_accel_boost_param(self, name, value):
        current = getattr(self, name)
        setattr(self, name,
                RiskAwareGapLayer._as_bool(value) if isinstance(current, bool) else float(value))

    def _apply_risk_gap_param(self, name, value):
        attr = name.removeprefix('risk_gap_')
        aliases = {
            'enabled': 'enabled',
            'max_lidar_dist': 'max_lidar_dist',
            'front_fov_deg': 'front_fov_deg',
            'smooth_deg': 'smooth_deg',
            'disp_thresh': 'disp_thresh',
            'bubble_m': 'bubble_m',
            'track_width': 'track_width',
            'safe_distance': 'safe_distance',
            'obstacle_enter_dist': 'obstacle_enter_dist',
            'obstacle_hard_dist': 'obstacle_hard_dist',
            'max_steer': 'max_steer',
            'steer_blend_max': 'steer_blend_max',
            'smoothing_alpha': 'risk_smoothing_alpha',
            'speed_floor_ratio': 'speed_floor_ratio',
            'emergency_threshold': 'emergency_threshold',
            'emergency_speed_ratio': 'emergency_speed_ratio',
            'curvature_low': 'curvature_low',
            'curvature_high': 'curvature_high',
            'tracking_low': 'tracking_low',
            'tracking_high': 'tracking_high',
        }
        if attr == 'debug_log':
            self.risk_gap_debug_log = RiskAwareGapLayer._as_bool(value)
            return
        if attr in aliases:
            target = aliases[attr]
            current = getattr(self.risk_gap_layer, target)
            setattr(self.risk_gap_layer, target,
                    RiskAwareGapLayer._as_bool(value) if isinstance(current, bool) else float(value))
            return
        weights = ['curvature_weight', 'steering_weight', 'obstacle_weight', 'tracking_weight', 'recovery_weight']
        if attr in weights:
            self.risk_gap_layer.weights[weights.index(attr)] = float(value)

    def _apply_ftg_param(self, name, value):
        """Live-update an ftg_* param on the FTG instance (rqt tuning)."""
        if self.ftg_controller is None:
            return
        f = self.ftg_controller
        if name == 'ftg_profile':
            self.racing_ftg_controller.profile = str(value).lower()
        elif name == 'ftg_debug':
            f.DEBUG = bool(value)
        elif name == 'ftg_max_lidar_dist':
            f.MAX_LIDAR_DIST = float(value)
        elif name == 'ftg_track_width':
            f.track_width = float(value)
        elif name == 'ftg_front_fov_deg':
            f.FRONT_FOV = np.radians(float(value) / 2.0)   # param = TOTAL front FOV
        elif name == 'ftg_smooth_deg':
            f.SMOOTH_RAD = np.radians(float(value))
        elif name == 'ftg_disp_thresh':
            f.DISP_THRESH = float(value)
        elif name == 'ftg_bubble_m':
            f.BUBBLE_M = float(value)
        elif name == 'ftg_steer_ema':
            f.STEER_EMA = float(value)
        elif name == 'ftg_max_steer':
            f.MAX_STEER = float(value)
        elif name == 'ftg_max_speed':
            f.MAX_SPEED = float(value)
            f.recompute_speeds()

    def save_yaml(self):
        if not self.save_yaml_path:
            self.get_logger().warn("No save_yaml_path; skipping save.")
            return
        try:
            data = {}
            if os.path.exists(self.save_yaml_path):
                with open(self.save_yaml_path, "r") as f:
                    data = yaml.safe_load(f) or {}
            params = {p: float(getattr(self, p)) for p in L1_PARAMS}
            for p in FTG_PARAMS:                      # keep FTG tuning + current values
                if self.has_parameter(p):
                    params[p] = self.get_parameter(p).value
            for p in RISK_GAP_PARAMS:
                if self.has_parameter(p):
                    params[p] = self.get_parameter(p).value
            for p in ACCEL_BOOST_PARAMS:
                if self.has_parameter(p):
                    params[p] = self.get_parameter(p).value
            for p in SLIP_PROTECTION_PARAMS:
                if self.has_parameter(p):
                    params[p] = self.get_parameter(p).value
            # Enhanced values belong to the experiment wrapper and must not
            # be persisted into the shared controller.yaml baseline.
            params['save_params'] = False
            block = data.setdefault('controller_manager', {}).setdefault('ros__parameters', {})
            block.update(params)                      # merge: don't drop other keys
            with open(self.save_yaml_path, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            self.get_logger().info(f"controller params saved to: {self.save_yaml_path}")
        except Exception as e:
            self.get_logger().error(f"failed to save controller params: {e}")

    def odom_cb(self, data: Odometry):
        self.speed_now = data.twist.twist.linear.x
        self.speed_now_y = data.twist.twist.linear.y
        # car pose: formerly a separate /car_state/pose (PoseStamped); read it
        # straight from /car_state/odom so it works on the real car too (nothing
        # publishes /car_state/pose there — only the simulator used to).
        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        theta = euler_from_quaternion([data.pose.pose.orientation.x, data.pose.pose.orientation.y,
                                       data.pose.pose.orientation.z, data.pose.pose.orientation.w])[2]
        self.position_in_map = np.array([x, y, theta])[np.newaxis]
        if self.controller is not None:
            self.controller.speed_now = self.speed_now
        self.ftg_controller.set_vel(data.twist.twist.linear.x)
        self.racing_ftg_controller.set_vel(data.twist.twist.linear.x)

    def vesc_odom_cb(self, data: Odometry):
        self.wheelspeed_now = data.twist.twist.linear.x
        self.ftg_controller.set_vel(data.twist.twist.linear.x)
        self.racing_ftg_controller.set_vel(data.twist.twist.linear.x)

    def car_state_frenet_cb(self, data: Odometry):
        s = data.pose.pose.position.x
        d = data.pose.pose.position.y
        vs = data.twist.twist.linear.x
        vd = data.twist.twist.linear.y
        self.position_in_map_frenet = np.array([s, d, vs, vd])

    def speed_profile_cb(self, data: WpntArray):
        if not data.wpnts:
            return
        self.speed_profile_points = np.array([[wpnt.x_m, wpnt.y_m] for wpnt in data.wpnts])
        self.speed_profile_speeds = np.array([wpnt.vx_mps for wpnt in data.wpnts])
        self.speed_profile_received_time = time.monotonic()
        self._apply_speed_profile()

    def _apply_speed_profile(self):
        if (self.waypoint_array_in_map is None or self.speed_profile_points is None or
                time.monotonic() - self.speed_profile_received_time > self.speed_profile_timeout_sec):
            return
        if len(self.waypoint_array_in_map) != len(self.speed_profile_speeds):
            return
        if not np.allclose(self.waypoint_array_in_map[:, :2], self.speed_profile_points, atol=0.15):
            return
        self.waypoint_array_in_map[:, 2] = self.speed_profile_speeds

    def behavior_cb(self, data: BehaviorStrategy):
        if len(data.trailing_targets) != 0:
            opponent = data.trailing_targets[0]
            opponent_s = opponent.s_center
            opponent_d = opponent.d_center
            opponent_vs = opponent.vs
            opponent_visible = opponent.is_visible
            opponent_static = opponent.is_static
            self.opponent = [opponent_s, opponent_d, opponent_vs, opponent_static, opponent_visible]
        else:
            self.opponent = None

        self.waypoint_list_in_map = []

        for waypoint in data.local_wpnts:
            waypoint_in_map = [waypoint.x_m, waypoint.y_m]
            speed = waypoint.vx_mps
            if waypoint.d_right + waypoint.d_left != 0:
                self.waypoint_list_in_map.append([waypoint_in_map[0],
                                                  waypoint_in_map[1],
                                                  speed,
                                                  min(waypoint.d_left, waypoint.d_right)/(waypoint.d_right + waypoint.d_left),
                                                  waypoint.s_m, waypoint.kappa_radpm, waypoint.psi_rad, waypoint.ax_mps2, waypoint.d_m]
                                                 )
            else:
                self.waypoint_list_in_map.append([waypoint_in_map[0], waypoint_in_map[1], speed, 0, waypoint.s_m, waypoint.kappa_radpm, waypoint.psi_rad, waypoint.ax_mps2, waypoint.d_m])
        self.waypoint_array_in_map = np.array(self.waypoint_list_in_map)
        self._apply_speed_profile()
        self.waypoint_safety_counter = 0
        previous_state = self.state
        self.state = data.state
        if self.state == 'RACING_GAP' and previous_state != 'RACING_GAP':
            self.racing_ftg_controller._steer_prev = None
            self.racing_ftg_controller._target_angle_prev = 0.0
            self._racing_gap_escape_started = False
            self._racing_gap_wall_side = None
            self._racing_gap_obstacle_xy_size = None
            self._racing_gap_rejoin_started = False
            self._racing_gap_rejoin_visible_cycles = 0

    def imu_cb(self, data):
        self.acc_now[1:] = self.acc_now[:-1]
        self.acc_now[0] = -data.linear_acceleration.x  # vesc is rotated 90 deg, so (-acc_y) == (long_acc)

        self.yaw_rate = -data.angular_velocity.z  # vesc is rotated 90 deg, so (-acc_y) == (long_acc)
        if self.controller is not None:
            self.controller.yaw_rate = self.yaw_rate

    ############################################ MAIN LOOP ############################################
    def control_loop(self):
        # save-back requested via the param callback (done here, outside the
        # on-set-parameters callback, so set_parameters() is safe).
        if self._save_requested:
            self._save_requested = False
            self.save_yaml()
            self.set_parameters([rclpy.parameter.Parameter(
                'save_params', rclpy.Parameter.Type.BOOL, False)])

        if self.mapping:
            self.mapping_loop()
            return
        # gate until lazy-init + first inputs
        if self.controller is None or self.waypoint_array_in_map is None or len(self.position_in_map) == 0 or len(self.position_in_map_frenet) == 0:
            return

        if self.measuring:
            start = time.perf_counter()
        speed, acceleration, jerk, steering_angle = 0, 0, 0, 0

        # Logic to select controller
        if self.state == "FTGONLY":
            speed, steering_angle = self.ftg_cycle()
        elif self.state == "RACING_GAP":
            speed, steering_angle = self.racing_ftg_cycle()
        else:
            speed, acceleration, jerk, steering_angle = self.controller_cycle()

        ack_msg = self.create_ack_msg(speed, acceleration, jerk, steering_angle)
        self.drive_pub.publish(ack_msg)
        if self.measuring:
            end = time.perf_counter()
            msg = Float32()
            msg.data = float(1/(end-start))
            self.measure_pub.publish(msg)

    def mapping_loop(self):
        if self.scan is None:
            now = time.time()
            if now - self._last_missing_scan_log > 2.0:
                self._last_missing_scan_log = now
                self.get_logger().warning(
                    f"[{self.name}] mapping/FTG mode is waiting for /scan before publishing {self.publish_topic}")
            return
        speed, acceleration, jerk, steering_angle = 0, 0, 0, 0
        speed, steering_angle = self.ftg_controller.process_lidar(
            self.scan.ranges, self.scan.angle_min, self.scan.angle_increment)
        ack_msg = self.create_ack_msg(speed, acceleration, jerk, steering_angle)
        self.drive_pub.publish(ack_msg)

    def controller_cycle(self):
        self.controller.static_hold_l1_limit_m = self._static_hold_l1_limit()
        speed, acceleration, jerk, steering_angle, L1_point, L1_distance, idx_nearest_waypoint, curvature_waypoints, future_position = self.controller.main_loop(
            self.state,
            self.position_in_map,
            self.waypoint_array_in_map,
            self.speed_now,
            self.opponent,
            self.position_in_map_frenet,
            self.acc_now,
            self.track_length)

        self.set_lookahead_marker(L1_point, 100)
        self.visualize_steering(steering_angle)
        self.visualize_trailing_opponent()
        self.viz_future_position(future_position, 200)

        self.curvature_waypoints = curvature_waypoints
        self.last_l1_distance = float(L1_distance)
        self.l1_pub.publish(Point(x=float(idx_nearest_waypoint), y=float(L1_distance), z=float(self.curvature_waypoints)))

        self.waypoint_safety_counter += 1
        if self.waypoint_safety_counter >= self.loop_rate/self.state_machine_rate * 10:
            self.get_logger().error(f"[{self.name}] Received no local wpnts. STOPPING!!", throttle_duration_sec=0.5)
            speed = 0
            steering_angle = 0

        speed, _ = self._apply_accel_boost(speed, steering_angle)

        if self.state == "ROLLING_SEARCH":
            scan_fresh = (
                time.monotonic() - self.scan_received_time
                <= float(self.rolling_search_scan_timeout_sec)
            )
            front_min = self._scan_front_min(
                self.scan if scan_fresh else None,
                self.rolling_search_front_fov_deg)
            speed = self._rolling_search_speed_limit(
                speed, front_min, self.rolling_search_max_speed,
                self.rolling_search_slow_distance_m,
                self.rolling_search_stop_distance_m)
            if (
                len(self.position_in_map_frenet) < 2
                or abs(float(self.position_in_map_frenet[1]))
                > float(self.rolling_search_max_lateral_m)
            ):
                speed = 0.0
            self.get_logger().warning(
                f"[{self.name}] ROLLING_SEARCH speed={speed:.2f} front={front_min:.2f}",
                throttle_duration_sec=1.0,
            )

        out = self.risk_gap_layer.apply(
            speed, acceleration, jerk, steering_angle,
            self.curvature_waypoints, self.last_l1_distance)
        if self.risk_gap_layer.enabled:
            self.risk_gap_pub.publish(Point(
                x=float(out.risk), y=float(out.obstacle_intensity), z=float(out.gap_steer)))
            if self.risk_gap_debug_log and time.time() - self._last_risk_gap_log > 1.0:
                self._last_risk_gap_log = time.time()
                self.get_logger().info(
                    '[risk_gap] risk=%.3f obstacle=%.3f gap_steer=%.3f cmd_speed=%.3f cmd_steer=%.3f'
                    % (out.risk, out.obstacle_intensity, out.gap_steer, out.speed, out.steering))

        return out.speed, out.acceleration, out.jerk, out.steering

    @staticmethod
    def _scan_front_min(scan, front_fov_deg):
        if scan is None or not scan.ranges or scan.angle_increment <= 0.0:
            return float('nan')
        half_fov = np.radians(float(front_fov_deg) * 0.5)
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        mask = (
            (angles >= -half_fov) & (angles <= half_fov)
            & np.isfinite(ranges)
            & (ranges >= scan.range_min)
            & (ranges <= scan.range_max)
        )
        if not np.any(mask):
            return float('nan')
        return float(np.min(ranges[mask]))

    @staticmethod
    def _rolling_search_speed_limit(command_speed, front_min, max_speed,
                                    slow_distance, stop_distance):
        if not np.isfinite(front_min):
            return 0.0
        stop = float(stop_distance)
        slow = max(stop + 1e-3, float(slow_distance))
        clearance_scale = float(np.clip(
            (float(front_min) - stop) / (slow - stop), 0.0, 1.0))
        return min(
            max(0.0, float(command_speed)),
            float(max_speed) * clearance_scale,
        )

    def _apply_accel_boost(self, speed, steering_angle):
        if not self.accel_boost_enabled:
            return speed, 0.0
        if speed <= 0.0:
            return speed, 0.0
        speed_margin = float(speed) - max(float(self.speed_now), 0.0)
        if speed_margin < float(self.accel_boost_speed_margin):
            return speed, 0.0
        front_min = float(self.accel_boost_front_min)
        if not np.isfinite(front_min) or front_min < float(self.accel_boost_min_front_dist):
            return speed, 0.0
        if abs(float(self.curvature_waypoints)) > float(self.accel_boost_curvature_max):
            return speed, 0.0
        if abs(float(steering_angle)) > float(self.accel_boost_steer_max):
            return speed, 0.0
        if self.risk_gap_layer.enabled:
            if self.risk_gap_layer.filtered_risk > float(self.accel_boost_risk_max):
                return speed, 0.0
            if self.risk_gap_layer.obstacle_intensity > float(self.accel_boost_obstacle_max):
                return speed, 0.0

        extra = min(
            float(self.accel_boost_max_extra_speed),
            max(0.0, float(self.accel_boost_gain) * speed_margin))
        boosted = float(speed) + extra
        if float(self.accel_boost_max_speed) > 0.0:
            boosted = min(boosted, float(self.accel_boost_max_speed))
        extra = max(0.0, boosted - float(speed))
        if extra <= 0.0:
            return speed, 0.0

        self.accel_boost_pub.publish(Point(x=float(extra), y=front_min, z=speed_margin))
        if self.accel_boost_debug_log and time.time() - self._last_accel_boost_log > 1.0:
            self._last_accel_boost_log = time.time()
            self.get_logger().info(
                '[accel_boost] extra=%.3f front=%.3f margin=%.3f base=%.3f boosted=%.3f'
                % (extra, front_min, speed_margin, speed, boosted))
        return boosted, extra

    def ftg_cycle(self):
        speed, steer = self.ftg_controller.process_lidar(
            self.scan.ranges, self.scan.angle_min, self.scan.angle_increment)
        self.get_logger().warning(f"[{self.name}] FTGONLY!!!")
        return speed, steer

    def racing_ftg_cycle(self):
        if self._racing_gap_stop_required:
            self.get_logger().warning(
                f"[{self.name}] RACING_GAP waiting for a safe return spline",
                throttle_duration_sec=1.0,
            )
            return 0.0, 0.0
        if self.scan is None:
            return 0.0, 0.0

        # While the raceline is occluded, avoidance is intentionally based
        # only on lidar gaps in the vehicle frame.  A raceline bearing becomes
        # a soft preference only after a vehicle-width corridor to a forward
        # waypoint is visible; FTG still rejects every blocked scan ray.
        preferred_angle = None
        preferred_weight_scale = 0.0
        if (self.racing_ftg_controller.racing_goal_weight > 0.0
                and self.waypoint_s is not None
                and self.track_length is not None
                and len(self.position_in_map) != 0
                and len(self.position_in_map_frenet) != 0):
            car_s = float(self.position_in_map_frenet[0])
            car_d = float(self.position_in_map_frenet[1])
            x, y, yaw = self.position_in_map[0]
            scan_angles = (
                self.scan.angle_min
                + np.arange(len(self.scan.ranges)) * self.scan.angle_increment
            )
            scan_ranges = np.asarray(self.scan.ranges, dtype=float)
            scan_ranges = np.where(
                np.isfinite(scan_ranges), scan_ranges, float(self.scan.range_max))

            def route_bearing(lookahead):
                target_s = (car_s + float(lookahead)) % float(self.track_length)
                s_error = (
                    self.waypoint_s - target_s + 0.5 * float(self.track_length)
                ) % float(self.track_length) - 0.5 * float(self.track_length)
                target = self.waypoints[int(np.argmin(np.abs(s_error)))]
                dx = float(target[0] - x)
                dy = float(target[1] - y)
                angle = math.atan2(dy, dx) - yaw
                angle = math.atan2(math.sin(angle), math.cos(angle))
                return angle, math.hypot(dx, dy)

            direct_angle, direct_distance = route_bearing(
                self.racing_ftg_goal_lookahead_m)

            def corridor_visible(angle, distance):
                if not (self.scan.angle_min <= angle <= self.scan.angle_max):
                    return False
                half_corridor = math.atan2(
                    0.5 * float(self.racing_ftg_controller.track_width),
                    max(distance, 0.05),
                )
                corridor = np.abs(scan_angles - angle) <= half_corridor
                corridor_ranges = scan_ranges[corridor]
                return bool(len(corridor_ranges)) and float(np.percentile(
                    corridor_ranges, 20.0)) >= (
                        distance
                        + float(self.racing_ftg_rejoin_visibility_margin_m))

            nominal_visible = corridor_visible(direct_angle, direct_distance)
            direct_visible = False
            visible_bearings = []
            lookahead_min = float(self.racing_ftg_goal_lookahead_min_m)
            lookahead_max = max(
                lookahead_min, float(self.racing_ftg_goal_lookahead_max_m))
            for lookahead in np.linspace(lookahead_min, lookahead_max, 5):
                candidate_angle, candidate_distance = route_bearing(lookahead)
                if corridor_visible(candidate_angle, candidate_distance):
                    visible_bearings.append(
                        (abs(candidate_angle), candidate_angle, candidate_distance))
            if visible_bearings:
                _, direct_angle, direct_distance = min(visible_bearings)
                direct_visible = True

            nearest_obstacle = None
            nearest_obstacle_bearing = 0.0
            nearest_obstacle_distance = float('inf')
            if self.static_obstacles:
                nearest_obstacle = min(
                    self.static_obstacles,
                    key=lambda item: math.hypot(
                        float(item.x_m) - x, float(item.y_m) - y),
                )
                obstacle_dx = float(nearest_obstacle.x_m) - x
                obstacle_dy = float(nearest_obstacle.y_m) - y
                nearest_obstacle_distance = math.hypot(obstacle_dx, obstacle_dy)
                nearest_obstacle_bearing = math.atan2(obstacle_dy, obstacle_dx) - yaw
                nearest_obstacle_bearing = math.atan2(
                    math.sin(nearest_obstacle_bearing),
                    math.cos(nearest_obstacle_bearing))
                if (nearest_obstacle_distance
                        <= float(self.racing_ftg_escape_obstacle_distance_m)
                        and abs(nearest_obstacle_bearing)
                        <= float(self.racing_ftg_controller.FRONT_FOV)):
                    self._racing_gap_escape_started = True
                    self._racing_gap_obstacle_xy_size = (
                        float(nearest_obstacle.x_m), float(nearest_obstacle.y_m),
                        max(0.0, float(nearest_obstacle.size)),
                    )

            # A full vehicle-width LOS corridor can remain false beside a wall
            # even after the blocking obstacle is already behind the rear axle.
            # In that case scan-only FTG would keep following the deep forward
            # opening indefinitely. Detect obstacle passage in the vehicle
            # frame and start the raceline bias; blocked lidar rays are still
            # excluded by FTG, so the goal cannot command through a wall.
            obstacle_passed = False
            if self._racing_gap_obstacle_xy_size is not None:
                obstacle_x, obstacle_y, obstacle_size = (
                    self._racing_gap_obstacle_xy_size)
                obstacle_dx = obstacle_x - x
                obstacle_dy = obstacle_y - y
                obstacle_local_x = (
                    math.cos(yaw) * obstacle_dx + math.sin(yaw) * obstacle_dy)
                obstacle_passed = obstacle_local_x <= -(
                    0.5 * obstacle_size
                    + float(self.racing_ftg_obstacle_pass_margin_m))

            if self._racing_gap_obstacle_xy_size is not None:
                route_rejoin_ready = obstacle_passed
            else:
                route_rejoin_ready = direct_visible
            rejoin_candidate = (
                self._racing_gap_escape_started
                and route_rejoin_ready
                and abs(car_d) >= float(self.racing_ftg_goal_enable_lateral_m)
            )
            if rejoin_candidate:
                self._racing_gap_rejoin_visible_cycles += 1
            elif not self._racing_gap_rejoin_started:
                self._racing_gap_rejoin_visible_cycles = 0
            if self._racing_gap_rejoin_visible_cycles >= max(
                    1, self.racing_ftg_rejoin_visible_cycles):
                if not self._racing_gap_rejoin_started:
                    self.get_logger().info(
                        f"[{self.name}] RACING_GAP rejoin started "
                        f"obstacle_passed={obstacle_passed} "
                        f"raceline_visible={direct_visible} d={car_d:.2f}")
                self._racing_gap_rejoin_started = True

            # LOS is the one-way transition from scan-only escape to rejoin.
            # After that transition, keeping the route bearing prevents one
            # briefly occluded frame from sending the vehicle back toward the
            # largest outside opening. Blocked rays are still excluded by FTG.
            # GAP can be requested well before the obstacle. Stay on a clear
            # raceline during that approach, then permanently enter scan-only
            # escape as soon as the nominal route corridor is occluded.
            if not self._racing_gap_escape_started:
                if nominal_visible:
                    preferred_angle = float(np.clip(
                        direct_angle,
                        -0.95 * self.racing_ftg_controller.FRONT_FOV,
                        0.95 * self.racing_ftg_controller.FRONT_FOV,
                    ))
                    preferred_weight_scale = float(
                        self.racing_ftg_pre_escape_goal_scale)
                else:
                    self._racing_gap_escape_started = True

            if self._racing_gap_escape_started and not self._racing_gap_rejoin_started:
                # Pick the clearer passing side once, then keep the obstacle on
                # the opposite side at a lidar-measured distance. This is a
                # vehicle-frame Bug/wall-follow phase and mirrors naturally.
                if self._racing_gap_wall_side is None:
                    sector_min = math.radians(15.0)
                    sector_max = math.radians(75.0)
                    left = scan_ranges[
                        (scan_angles >= sector_min) & (scan_angles <= sector_max)]
                    right = scan_ranges[
                        (scan_angles <= -sector_min) & (scan_angles >= -sector_max)]
                    left_clearance = float(np.percentile(left, 40.0)) if len(left) else 0.0
                    right_clearance = float(np.percentile(right, 40.0)) if len(right) else 0.0
                    min_clearance = (
                        0.5 * float(self.racing_ftg_controller.track_width)
                        + float(self.racing_ftg_controller.BUBBLE_M))
                    left_open = float(np.mean(left >= min_clearance)) if len(left) else 0.0
                    right_open = float(np.mean(right >= min_clearance)) if len(right) else 0.0
                    # Clearance is the primary term; the open-ray fraction
                    # distinguishes a genuinely wide passage from one deep,
                    # narrow lidar ray.  This stays entirely in vehicle-frame
                    # scan coordinates and is therefore map independent.
                    left_score = left_clearance + min_clearance * left_open
                    right_score = right_clearance + min_clearance * right_open
                    pass_side = 1.0 if left_score >= right_score else -1.0
                    self._racing_gap_wall_side = -pass_side

                    side_name = "left" if pass_side > 0.0 else "right"
                    self.get_logger().info(
                        f"[{self.name}] RACING_GAP side={side_name} "
                        f"left_score={left_score:.2f} "
                        f"right_score={right_score:.2f} "
                        f"left_clearance={left_clearance:.2f} "
                        f"right_clearance={right_clearance:.2f}")

                    if nearest_obstacle is not None:
                        obstacle = nearest_obstacle
                        self._racing_gap_obstacle_xy_size = (
                            float(obstacle.x_m), float(obstacle.y_m),
                            max(0.0, float(obstacle.size)),
                        )

                wall_side = float(self._racing_gap_wall_side)
                if self._racing_gap_obstacle_xy_size is not None:
                    obstacle_x, obstacle_y, obstacle_size = (
                        self._racing_gap_obstacle_xy_size)
                    obstacle_dx = obstacle_x - x
                    obstacle_dy = obstacle_y - y
                    obstacle_distance = math.hypot(obstacle_dx, obstacle_dy)
                    obstacle_bearing = math.atan2(obstacle_dy, obstacle_dx) - yaw
                    obstacle_bearing = math.atan2(
                        math.sin(obstacle_bearing), math.cos(obstacle_bearing))
                    desired_radius = (
                        float(self.racing_ftg_wall_distance_m) + 0.5 * obstacle_size)
                    radial_correction = wall_side * float(np.clip(
                        float(self.racing_ftg_wall_follow_gain)
                        * (obstacle_distance - desired_radius),
                        -float(self.racing_ftg_wall_follow_radial_max_rad),
                        float(self.racing_ftg_wall_follow_radial_max_rad),
                    ))
                    wall_angle = (
                        obstacle_bearing - wall_side * 0.5 * math.pi
                        + radial_correction
                    )
                    preferred_angle = float(np.clip(
                        wall_angle,
                        -float(self.racing_ftg_wall_follow_max_angle_rad),
                        float(self.racing_ftg_wall_follow_max_angle_rad),
                    ))
                    preferred_weight_scale = float(
                        self.racing_ftg_wall_follow_weight_scale)
                else:
                    side_angles = wall_side * scan_angles
                    side = scan_ranges[
                        (side_angles >= math.radians(35.0))
                        & (side_angles <= math.radians(80.0))]
                    if not len(side):
                        side = np.asarray([self.racing_ftg_wall_distance_m])
                    side_distance = float(np.percentile(side, 30.0))
                    wall_angle = wall_side * float(np.clip(
                        float(self.racing_ftg_wall_follow_gain)
                        * (side_distance - float(self.racing_ftg_wall_distance_m)),
                        -float(self.racing_ftg_wall_follow_max_angle_rad),
                        float(self.racing_ftg_wall_follow_max_angle_rad),
                    ))
                    preferred_angle = wall_angle
                    preferred_weight_scale = float(
                        self.racing_ftg_wall_follow_weight_scale)

            if self._racing_gap_rejoin_started:
                preferred_angle = float(np.clip(
                    direct_angle,
                    -0.95 * self.racing_ftg_controller.FRONT_FOV,
                    0.95 * self.racing_ftg_controller.FRONT_FOV,
                ))
                preferred_weight_scale = (
                    1.0 if direct_visible
                    else float(self.racing_ftg_occluded_goal_scale)
                )
        speed, steer = self.racing_ftg_controller.process_lidar(
            self.scan.ranges, self.scan.angle_min, self.scan.angle_increment,
            preferred_angle=preferred_angle,
            preferred_weight_scale=preferred_weight_scale)
        self.get_logger().warning(
            f"[{self.name}] RACING_GAP speed={speed:.2f} steer={steer:.3f}",
            throttle_duration_sec=0.5,
        )
        return speed, steer

    def create_ack_msg(self, speed, acceleration, jerk, steering_angle):
        ack_msg = AckermannDriveStamped()
        ack_msg.header.stamp = self.get_clock().now().to_msg()
        ack_msg.header.frame_id = 'base_link'
        ack_msg.drive.steering_angle = float(steering_angle)
        ack_msg.drive.speed = float(speed)
        ack_msg.drive.jerk = float(jerk)
        ack_msg.drive.acceleration = float(acceleration)
        return ack_msg

    ############################################ VIZ ############################################
    def visualize_steering(self, theta):
        quaternions = quaternion_from_euler(0, 0, theta)

        lookahead_marker = Marker()
        lookahead_marker.header.frame_id = "base_link"
        lookahead_marker.header.stamp = self.get_clock().now().to_msg()
        lookahead_marker.type = Marker.ARROW
        lookahead_marker.id = 50
        lookahead_marker.scale.x = 0.6
        lookahead_marker.scale.y = 0.05
        lookahead_marker.scale.z = 0.05  # nonzero so RViz doesn't warn "scale of 0"
        lookahead_marker.color.r = 1.0
        lookahead_marker.color.g = 0.0
        lookahead_marker.color.b = 0.0
        lookahead_marker.color.a = 1.0
        lookahead_marker.pose.position.x = 0.0
        lookahead_marker.pose.position.y = 0.0
        lookahead_marker.pose.position.z = 0.0
        lookahead_marker.pose.orientation.x = quaternions[0]
        lookahead_marker.pose.orientation.y = quaternions[1]
        lookahead_marker.pose.orientation.z = quaternions[2]
        lookahead_marker.pose.orientation.w = quaternions[3]
        self.steering_pub.publish(lookahead_marker)

    def set_lookahead_marker(self, lookahead_point, id):
        lookahead_marker = Marker()
        lookahead_marker.header.frame_id = "map"
        lookahead_marker.header.stamp = self.get_clock().now().to_msg()
        lookahead_marker.type = 2
        lookahead_marker.id = id
        lookahead_marker.scale.x = 0.35
        lookahead_marker.scale.y = 0.35
        lookahead_marker.scale.z = 0.35
        lookahead_marker.color.r = 1.0
        lookahead_marker.color.g = 0.0
        lookahead_marker.color.b = 0.0
        lookahead_marker.color.a = 1.0
        lookahead_marker.pose.position.x = float(lookahead_point[0])
        lookahead_marker.pose.position.y = float(lookahead_point[1])
        lookahead_marker.pose.position.z = 0.0
        lookahead_marker.pose.orientation.x = 0.0
        lookahead_marker.pose.orientation.y = 0.0
        lookahead_marker.pose.orientation.z = 0.0
        lookahead_marker.pose.orientation.w = 1.0
        self.lookahead_pub.publish(lookahead_marker)

    def viz_future_position(self, future_position, id):
        quaternions = quaternion_from_euler(0, 0, future_position[0, 2])

        future_position_marker = Marker()
        future_position_marker.header.frame_id = "map"
        future_position_marker.header.stamp = self.get_clock().now().to_msg()
        future_position_marker.type = Marker.ARROW
        future_position_marker.id = id
        future_position_marker.scale.x = 1.2
        future_position_marker.scale.y = 0.06
        future_position_marker.scale.z = 0.06  # nonzero so RViz doesn't warn "scale of 0"
        future_position_marker.color.r = 0.5
        future_position_marker.color.g = 0.0
        future_position_marker.color.b = 0.5
        future_position_marker.color.a = 1.0
        future_position_marker.pose.position.x = float(future_position[0, 0])
        future_position_marker.pose.position.y = float(future_position[0, 1])
        future_position_marker.pose.position.z = 0.0
        future_position_marker.pose.orientation.x = quaternions[0]
        future_position_marker.pose.orientation.y = quaternions[1]
        future_position_marker.pose.orientation.z = quaternions[2]
        future_position_marker.pose.orientation.w = quaternions[3]
        self.future_position_pub.publish(future_position_marker)

    def visualize_trailing_opponent(self):
        if (self.state == "TRAILING" and (self.opponent is not None)):
            on = True
        else:
            on = False
        opponent_marker = Marker()
        opponent_marker.header.frame_id = "map"
        opponent_marker.header.stamp = self.get_clock().now().to_msg()
        opponent_marker.type = 2
        opponent_marker.scale.x = 0.3
        opponent_marker.scale.y = 0.3
        opponent_marker.scale.z = 0.3
        opponent_marker.color.r = 1.0
        opponent_marker.color.g = 0.0
        opponent_marker.color.b = 0.0
        opponent_marker.color.a = 1.0
        if self.opponent is not None:
            pos = self.converter.get_cartesian([self.opponent[0]], [self.opponent[1]])
            # ROS2 FrenetConverter returns a (2, N) array; pull the scalar out.
            opponent_marker.pose.position.x = float(pos[0][0])
            opponent_marker.pose.position.y = float(pos[1][0])
            opponent_marker.pose.position.z = 0.0

        opponent_marker.pose.orientation.x = 0.0
        opponent_marker.pose.orientation.y = 0.0
        opponent_marker.pose.orientation.z = 0.0
        opponent_marker.pose.orientation.w = 1.0
        if on == False:
            opponent_marker.action = Marker.DELETE
        self.trailing_pub.publish(opponent_marker)


def main(args=None):
    rclpy.init(args=args)
    node = ControllerManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
