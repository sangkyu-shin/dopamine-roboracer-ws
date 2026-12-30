from __future__ import annotations

from typing import List, TYPE_CHECKING

from rcl_interfaces.msg import (
    SetParametersResult,
    ParameterDescriptor,
    ParameterType,
    FloatingPointRange,
    IntegerRange,
)
from rclpy.parameter import Parameter

if TYPE_CHECKING:
    from state_machine.state_machine_node import StateMachine

"""
Replaces the ROS1 `dynamic_reconfigure` server (`dyn_statemachine_tuner.cfg`) and the
plain `rospy.get_param` reads in the ROS1 state machine node.

All tunable parameters are declared here with descriptors (replacing the .cfg ranges) and
live-updated through a single `add_on_set_parameters_callback` registered on the node.
"""


class StateMachineParams:
    # dynamic params that the node also mirrors as a same-named attribute
    _NODE_MIRRORED_PARAMS = {
        "lateral_width_gb_m",
        "lateral_width_ot_m",
        "splini_hyst_timer_sec",
        "emergency_break_horizon",
        "ftg_speed_mps",
        "ftg_timer_sec",
        "racing_gap_fallback_enabled",
        "rolling_path_priority_over_gap",
        "rolling_empty_path_search_enabled",
        "rolling_empty_path_raceline_enabled",
        "rolling_gap_request_timeout_sec",
        "racing_gap_latch_enabled",
        "racing_gap_min_hold_sec",
        "racing_gap_release_clear_sec",
        "racing_gap_rejoin_distance_m",
        "racing_gap_rejoin_heading_deg",
        "gb_ego_width_m",
        "gb_horizon_m",
        "interest_horizon_m",
        "overtaking_horizon_m",
        "static_overtake_max_speed_mps",
        "force_static_avoidance_path",
        "force_static_min_speed_mps",
        "force_static_max_speed_mps",
        "static_avoidance_abort_on_empty",
        "dynamic_static_avoidance_enabled",
        "dynamic_static_trigger_distance_m",
        "dynamic_static_acceleration_mps2",
        "dynamic_static_speed_cap_mps",
    }

    def __init__(self, node: "StateMachine") -> None:
        self.node = node

        # ------------------------------------------------------------------ #
        # NON-DYNAMIC / STRUCTURAL PARAMETERS (read once)
        # ------------------------------------------------------------------ #
        self._declare(
            "rate", 80,
            ParameterDescriptor(
                description="Rate at which the state machine runs in Hz",
                type=ParameterType.PARAMETER_INTEGER,
                integer_range=[IntegerRange(from_value=1, to_value=200, step=1)],
            ),
        )
        self.rate_hz: int = node.get_parameter("rate").value

        self._declare(
            "n_loc_wpnts", 80,
            ParameterDescriptor(
                description="Number of local waypoints published",
                type=ParameterType.PARAMETER_INTEGER,
            ),
        )
        self.n_loc_wpnts: int = node.get_parameter("n_loc_wpnts").value

        self._declare("timetrials_only", False)
        self.timetrials_only: bool = node.get_parameter("timetrials_only").value

        self._declare("sim", True)
        self.sim: bool = node.get_parameter("sim").value

        self._declare("measure", False)
        self.measuring: bool = node.get_parameter("measure").value

        self._declare("racecar_version", "NUCX")
        self.racecar_version: str = node.get_parameter("racecar_version").value

        self._declare(
            "ot_planner", "predictive_spliner",
            ParameterDescriptor(
                description="Overtaking planner: spliner, predictive_spliner or graph_based",
                type=ParameterType.PARAMETER_STRING,
            ),
        )
        self.ot_planner: str = node.get_parameter("ot_planner").value

        self._declare("track_length", 1.0)
        self.track_length: float = node.get_parameter("track_length").value

        self._declare(
            "volt_threshold", 11.0,
            ParameterDescriptor(
                description="Voltage threshold below which the car is considered low bat",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )
        self.volt_threshold: float = node.get_parameter("volt_threshold").value

        self._declare(
            "gb_ego_width_m", 0.4,
            ParameterDescriptor(
                description="Distance from gb path for rejoining in meters",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )
        self.gb_ego_width_m: float = node.get_parameter("gb_ego_width_m").value

        self._declare(
            "gb_horizon_m", 15.0,
            ParameterDescriptor(
                description="Horizon considered on the global waypoints to check for obstacles [m]",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )
        self.gb_horizon_m: float = node.get_parameter("gb_horizon_m").value

        self._declare(
            "interest_horizon_m", 20.0,
            ParameterDescriptor(
                description="Horizon in which obstacles are considered of interest [m]",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )
        self.interest_horizon_m: float = node.get_parameter("interest_horizon_m").value

        self._declare(
            "overtaking_horizon_m", 6.9,
            ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE),
        )
        self.overtaking_horizon_m: float = node.get_parameter("overtaking_horizon_m").value

        self._declare(
            "static_overtake_max_speed_mps", 8.0,
            ParameterDescriptor(
                description="Maximum speed at which static obstacle avoidance may enter OVERTAKE [mps]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.5, to_value=15.0, step=0.1)],
            ),
        )
        self.static_overtake_max_speed_mps: float = node.get_parameter("static_overtake_max_speed_mps").value

        self._declare("force_static_avoidance_path", False)
        self.force_static_avoidance_path: bool = node.get_parameter("force_static_avoidance_path").value
        self._declare("force_static_min_speed_mps", 0.0, ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE))
        self.force_static_min_speed_mps: float = node.get_parameter("force_static_min_speed_mps").value
        self._declare(
            "force_static_max_speed_mps", 0.0,
            ParameterDescriptor(
                description="Optional speed cap for forced static avoidance; 0 disables it [mps]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=15.0, step=0.1)],
            ),
        )
        self.force_static_max_speed_mps: float = node.get_parameter("force_static_max_speed_mps").value
        self._declare("static_avoidance_abort_on_empty", False)
        self.static_avoidance_abort_on_empty: bool = node.get_parameter("static_avoidance_abort_on_empty").value
        self._declare("recovery_static_obstacle_priority", False)
        self.recovery_static_obstacle_priority: bool = node.get_parameter("recovery_static_obstacle_priority").value

        self._declare("dynamic_static_avoidance_enabled", False)
        self.dynamic_static_avoidance_enabled: bool = node.get_parameter(
            "dynamic_static_avoidance_enabled").value
        self._declare(
            "dynamic_static_trigger_distance_m", 6.0,
            ParameterDescriptor(
                description="Distance at which dynamic rolling avoidance becomes active [m]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=50.0, step=0.1)],
            ),
        )
        self.dynamic_static_trigger_distance_m: float = node.get_parameter(
            "dynamic_static_trigger_distance_m").value
        self._declare(
            "dynamic_static_acceleration_mps2", 1.5,
            ParameterDescriptor(
                description="Maximum positive acceleration on a dynamic avoidance path [mps2]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=15.0, step=0.1)],
            ),
        )
        self.dynamic_static_acceleration_mps2: float = node.get_parameter(
            "dynamic_static_acceleration_mps2").value
        self._declare(
            "dynamic_static_speed_cap_mps", 2.25,
            ParameterDescriptor(
                description="Speed cap for opt-in dynamic-as-static avoidance; 0 disables the cap [mps]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=15.0, step=0.05)],
            ),
        )
        self.dynamic_static_speed_cap_mps: float = node.get_parameter(
            "dynamic_static_speed_cap_mps").value
        self._declare(
            "dynamic_static_tracking_hold_sec", 0.5,
            ParameterDescriptor(
                description="Maximum age of an opt-in dynamic avoidance path after tracking drops [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=5.0, step=0.05)],
            ),
        )
        self.dynamic_static_tracking_hold_sec: float = node.get_parameter(
            "dynamic_static_tracking_hold_sec").value

        self._declare("emergency_break_horizon", 0.5)
        self.emergency_break_horizon: float = node.get_parameter("emergency_break_horizon").value

        # ------------------------------------------------------------------ #
        # DYNAMIC PARAMETERS (replaces dyn_statemachine_tuner.cfg)
        # ------------------------------------------------------------------ #
        self._declare(
            "lateral_width_gb_m", 0.3,
            ParameterDescriptor(
                description="Threshold to raceline for GB_FREE in meters",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.1, to_value=1.75, step=0.05)],
            ),
        )
        self.lateral_width_gb_m: float = node.get_parameter("lateral_width_gb_m").value

        self._declare(
            "lateral_width_ot_m", 0.3,
            ParameterDescriptor(
                description="Threshold to raceline for O_FREE in meters",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.1, to_value=1.75, step=0.05)],
            ),
        )
        self.lateral_width_ot_m: float = node.get_parameter("lateral_width_ot_m").value

        self._declare(
            "splini_hyst_timer_sec", 0.7,
            ParameterDescriptor(
                description="Time between switching overtaking sides [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.1, to_value=1.5, step=0.05)],
            ),
        )
        self.splini_hyst_timer_sec: float = node.get_parameter("splini_hyst_timer_sec").value

        self._declare(
            "splini_ttl", 2.0,
            ParameterDescriptor(
                description="Spliner ttl caching in seconds",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )

        self._declare(
            "pred_splini_ttl", 2.0,
            ParameterDescriptor(
                description="Predictive spliner ttl caching in seconds",
                type=ParameterType.PARAMETER_DOUBLE,
            ),
        )
        # splini_ttl actually used depends on the planner (matches ROS1 logic)
        if self.ot_planner == "spliner":
            self.splini_ttl: float = node.get_parameter("splini_ttl").value
        else:
            self.splini_ttl = node.get_parameter("pred_splini_ttl").value

        self._declare(
            "overtaking_ttl_sec", 3.0,
            ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE),
        )
        self.overtaking_ttl_sec: float = node.get_parameter("overtaking_ttl_sec").value

        self._declare(
            "ftg_speed_mps", 0.1,
            ParameterDescriptor(
                description="Speed threshold below which ftg counter is incremented [mps]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.1, to_value=2.0, step=0.05)],
            ),
        )
        self.ftg_speed_mps: float = node.get_parameter("ftg_speed_mps").value

        self._declare(
            "ftg_timer_sec", 3.0,
            ParameterDescriptor(
                description="Time threshold at which ftg is triggered [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.5, to_value=7.0, step=0.05)],
            ),
        )
        self.ftg_timer_sec: float = node.get_parameter("ftg_timer_sec").value

        self._declare("ftg_active", False)
        self.ftg_active: bool = node.get_parameter("ftg_active").value

        # Opt-in rolling-planner fallback. This is independent of the legacy
        # low-speed TRAILING -> FTGONLY trigger above.
        self._declare("racing_gap_fallback_enabled", False)
        self.racing_gap_fallback_enabled: bool = node.get_parameter(
            "racing_gap_fallback_enabled").value
        self._declare("rolling_path_priority_over_gap", False)
        self.rolling_path_priority_over_gap: bool = node.get_parameter(
            "rolling_path_priority_over_gap").value
        self._declare("rolling_empty_path_search_enabled", False)
        self.rolling_empty_path_search_enabled: bool = node.get_parameter(
            "rolling_empty_path_search_enabled").value
        self._declare("rolling_empty_path_raceline_enabled", False)
        self.rolling_empty_path_raceline_enabled: bool = node.get_parameter(
            "rolling_empty_path_raceline_enabled").value
        self._declare(
            "rolling_gap_request_timeout_sec", 0.20,
            ParameterDescriptor(
                description="Maximum age of the rolling planner's GAP request [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.05, to_value=2.0, step=0.05)],
            ),
        )
        self.rolling_gap_request_timeout_sec: float = node.get_parameter(
            "rolling_gap_request_timeout_sec").value
        self._declare("racing_gap_latch_enabled", False)
        self.racing_gap_latch_enabled: bool = node.get_parameter(
            "racing_gap_latch_enabled").value
        self._declare(
            "racing_gap_min_hold_sec", 1.0,
            ParameterDescriptor(
                description="Minimum time to remain in the opt-in latched Racing GAP state [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=30.0, step=0.1)],
            ),
        )
        self.racing_gap_min_hold_sec: float = node.get_parameter(
            "racing_gap_min_hold_sec").value
        self._declare(
            "racing_gap_release_clear_sec", 0.75,
            ParameterDescriptor(
                description="Continuous safe-rejoin time before releasing latched Racing GAP [s]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=10.0, step=0.05)],
            ),
        )
        self.racing_gap_release_clear_sec: float = node.get_parameter(
            "racing_gap_release_clear_sec").value
        self._declare(
            "racing_gap_rejoin_distance_m", 0.30,
            ParameterDescriptor(
                description="Maximum Frenet lateral distance for releasing latched Racing GAP [m]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=0.05, to_value=2.0, step=0.05)],
            ),
        )
        self.racing_gap_rejoin_distance_m: float = node.get_parameter(
            "racing_gap_rejoin_distance_m").value
        self._declare(
            "racing_gap_rejoin_heading_deg", 25.0,
            ParameterDescriptor(
                description="Maximum heading error for releasing latched Racing GAP [deg]",
                type=ParameterType.PARAMETER_DOUBLE,
                floating_point_range=[FloatingPointRange(from_value=1.0, to_value=90.0, step=1.0)],
            ),
        )
        self.racing_gap_rejoin_heading_deg: float = node.get_parameter(
            "racing_gap_rejoin_heading_deg").value

        self._declare("force_GBTRACK", False)
        self.force_GBTRACK: bool = node.get_parameter("force_GBTRACK").value

        self._declare("use_force_trailing", False)
        self.use_force_trailing: bool = node.get_parameter("use_force_trailing").value

        # Momentary rqt buttons (ROS1: served by dynamic_statemachine_server). When set
        # true they trigger an action and reset to false (done in the node timer, not
        # here, so set_parameters() isn't called inside the on-set callback).
        self._declare("save_start_traj", False)
        self._declare("save_params", False)

    def _declare(self, name, default, descriptor=None):
        """Declare a parameter unless it has already been auto-declared from a yaml
        override (the node is created with
        automatically_declare_parameters_from_overrides=True). When it already exists
        we just (re)apply the descriptor so the GUI ranges still show up."""
        if self.node.has_parameter(name):
            if descriptor is not None:
                try:
                    self.node.set_descriptor(name, descriptor)
                except Exception:
                    pass
            return
        if descriptor is not None:
            self.node.declare_parameter(name, default, descriptor)
        else:
            self.node.declare_parameter(name, default)

    def parameters_callback(self, parameters: List[Parameter]) -> SetParametersResult:
        """Single callback that mirrors the ROS1 dyn_param_cb live update behaviour."""
        for param in parameters:
            name = param.name
            value = param.value

            if name == "rate":
                self.rate_hz = value
                if self.node.main_loop is not None:
                    self.node.main_loop.timer_period_ns = int(1e9 / value)
            elif name == "splini_ttl":
                if self.node.ot_planner == "spliner":
                    self.splini_ttl = value
                    self.node.splini_ttl_counter = int(self.splini_ttl * self.rate_hz)
            elif name == "pred_splini_ttl":
                if self.node.ot_planner != "spliner":
                    self.splini_ttl = value
                    self.node.splini_ttl_counter = int(self.splini_ttl * self.rate_hz)
            elif name == "overtaking_ttl_sec":
                self.overtaking_ttl_sec = value
                self.node.overtaking_ttl_count_threshold = int(value * self.rate_hz)
            elif name == "ftg_active":
                self.ftg_active = value
                self.node.ftg_disabled = not value
            elif name == "save_start_traj":
                # momentary: act + reset in the node timer (not inside this on-set cb)
                if value:
                    self.node._save_start_traj_requested = True
            elif name == "save_params":
                if value:
                    self.node._save_params_requested = True
            else:
                # generic live update for the remaining tunables
                setattr(self, name, value)

            # The node mirrors several of these dynamic params as its own attributes
            # (the _check_* conditions read them directly off the node, matching the
            # ROS1 dyn_param_cb live-update behaviour). Keep them in sync.
            if name in self._NODE_MIRRORED_PARAMS and hasattr(self.node, name):
                setattr(self.node, name, value)
            if name == "force_GBTRACK":
                self.node.force_gbtrack_state = value
            if name == "use_force_trailing":
                self.node.use_force_trailing = value

            self.node.get_logger().info(f"Parameter '{name}' was set to {value}")

        return SetParametersResult(successful=True)
