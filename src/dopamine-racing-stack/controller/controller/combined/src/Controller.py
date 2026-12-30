#!/usr/bin/env python3

import logging

import numpy as np

from visualization_msgs.msg import Marker, MarkerArray


class Controller:
    """This class implements the L1 / Pure-Pursuit controller for autonomous driving.
    Input and output topics are managed by the controller manager.

    ROS2 port note: the ROS1 MAP (steering-lookup) branch was intentionally removed;
    only Pure-Pursuit lateral control remains. The marker publisher and loggers are
    injected by the manager so this class stays ROS-node-free.
    """

    def __init__(self,
                t_clip_min,
                t_clip_max,
                m_l1,
                q_l1,

                curvature_factor,

                KP,
                KI,
                KD,
                heading_error_thres,
                steer_gain_for_speed,

                future_constant,

                speed_lookahead,
                lat_err_coeff,
                acc_scaler_for_steer,
                dec_scaler_for_steer,
                start_scale_speed,
                end_scale_speed,
                downscale_factor,
                static_avoidance_downscale_factor,
                speed_lookahead_for_steer,

                trailing_gap,
                trailing_vel_gain,
                trailing_p_gain,
                trailing_i_gain,
                trailing_d_gain,
                blind_trailing_speed,

                loop_rate,
                wheelbase,

                speed_factor_for_lat_err,
                speed_factor_for_curvature,

                speed_diff_thres,
                start_speed,
                start_curvature_factor,

                AEB_thres,

                converter,

                predict_pub=None,
                logger_info=logging.info,
                logger_warn=logging.warning,
                slip_protection_enabled=False,
                slip_speed_weight=0.25,
                slip_threshold_rad=0.05,
                slip_full_scale_rad=0.15,
                slip_min_speed_ratio=0.65,
                slip_min_speed_mps=2.0,
                slip_filter_alpha=0.10,
                slip_imu_future_weight=0.0,
                max_steer_rate_rad_s=20.0,
                enhanced_lateral_control_enabled=False,
                enhanced_preview_time_sec=0.8,
                enhanced_preview_min_m=2.0,
                enhanced_preview_max_m=8.0,
                enhanced_curvature_max_blend=0.6,
                enhanced_curvature_distance_decay=1.5,
                enhanced_curve_lookahead_gain=0.35,
                enhanced_lookahead_enter_alpha=0.45,
                enhanced_lookahead_exit_alpha=0.08,
                enhanced_far_lookahead_scale=1.35,
                enhanced_dual_curvature_low=0.08,
                enhanced_dual_curvature_high=0.45,
                enhanced_feedforward_gain=0.25,
                interpolate_lookahead_enabled=False,
            ):

        # Parameters from manager
        self.t_clip_min = t_clip_min
        self.t_clip_max = t_clip_max
        self.m_l1 = m_l1
        self.q_l1 = q_l1
        self.interpolate_lookahead_enabled = bool(interpolate_lookahead_enabled)
        self.speed_lookahead = speed_lookahead
        self.lat_err_coeff = lat_err_coeff
        self.acc_scaler_for_steer = acc_scaler_for_steer
        self.dec_scaler_for_steer = dec_scaler_for_steer
        self.start_scale_speed = start_scale_speed
        self.end_scale_speed = end_scale_speed
        self.downscale_factor = downscale_factor
        self.static_avoidance_downscale_factor = static_avoidance_downscale_factor
        self.speed_lookahead_for_steer = speed_lookahead_for_steer

        # marker publisher injected by the manager (ROS2: a Node-created publisher)
        self.predict_pub = predict_pub

        # L1 dist calc param
        self.curvature_factor = curvature_factor

        self.speed_factor_for_lat_err = speed_factor_for_lat_err
        self.speed_factor_for_curvature = speed_factor_for_curvature

        self.KP = KP
        self.KI = KI
        self.KD = KD
        self.heading_error_thres = heading_error_thres
        self.steer_gain_for_speed = steer_gain_for_speed

        self.future_constant = future_constant

        self.trailing_gap = trailing_gap
        self.trailing_vel_gain = trailing_vel_gain
        self.trailing_p_gain = trailing_p_gain
        self.trailing_i_gain = trailing_i_gain
        self.trailing_d_gain = trailing_d_gain
        self.blind_trailing_speed = blind_trailing_speed

        self.loop_rate = loop_rate
        self.AEB_thres = AEB_thres
        self.converter = converter

        # Parameters in the controller
        self.curr_steering_angle = 0
        self.idx_nearest_waypoint = None  # index of nearest waypoint to car
        self.track_length = None
        self.gap = None
        self.gap_should = None
        self.gap_error = None
        self.gap_actual = None
        self.v_diff = None
        self.i_gap = 0
        self.trailing_command = 2
        self.speed_command = None
        self.curvature_waypoints = 0
        self.current_steer_command = 0
        self.static_avoidance_active = False
        self.static_hold_l1_enabled = False
        self.static_hold_after_obstacle_m = 0.70
        self.static_hold_l1_min_distance_m = 0.60
        self.static_hold_obstacle_horizon_m = 20.0
        self.static_hold_l1_limit_m = None
        self.yaw_rate = 0

        self.logger_info = logger_info
        self.logger_warn = logger_warn

        self.speed_diff_thres = speed_diff_thres
        self.start_speed = start_speed
        self.start_curvature_factor = start_curvature_factor

        self.wheelbase = wheelbase

        # Opt-in IMU slip protection. Keep the defaults here as well as in
        # controller.yaml so direct Controller users retain the old behavior.
        self.slip_protection_enabled = slip_protection_enabled
        self.slip_speed_weight = slip_speed_weight
        self.slip_threshold_rad = slip_threshold_rad
        self.slip_full_scale_rad = slip_full_scale_rad
        self.slip_min_speed_ratio = slip_min_speed_ratio
        self.slip_min_speed_mps = slip_min_speed_mps
        self.slip_filter_alpha = slip_filter_alpha
        self.slip_imu_future_weight = slip_imu_future_weight
        self._filtered_slip_error = None

        # Maximum allowed steering-command change. This is expressed per second
        # so tuning is independent of the controller loop frequency.
        self.max_steer_rate_rad_s = max(0.0, float(max_steer_rate_rad_s))

        self.enhanced_lateral_control_enabled = enhanced_lateral_control_enabled
        self.enhanced_preview_time_sec = enhanced_preview_time_sec
        self.enhanced_preview_min_m = enhanced_preview_min_m
        self.enhanced_preview_max_m = enhanced_preview_max_m
        self.enhanced_curvature_max_blend = enhanced_curvature_max_blend
        self.enhanced_curvature_distance_decay = enhanced_curvature_distance_decay
        self.enhanced_curve_lookahead_gain = enhanced_curve_lookahead_gain
        self.enhanced_lookahead_enter_alpha = enhanced_lookahead_enter_alpha
        self.enhanced_lookahead_exit_alpha = enhanced_lookahead_exit_alpha
        self.enhanced_far_lookahead_scale = enhanced_far_lookahead_scale
        self.enhanced_dual_curvature_low = enhanced_dual_curvature_low
        self.enhanced_dual_curvature_high = enhanced_dual_curvature_high
        self.enhanced_feedforward_gain = enhanced_feedforward_gain
        self._filtered_enhanced_lookahead = None
        self._enhanced_signed_curvature = 0.0

        self.start_mode = False
        self.future_lat_err = 0.0
        self.future_lat_e_norm = 0.0
        self.boost_mode = False

    def main_loop(self, state, position_in_map, waypoint_array_in_map, speed_now, opponent, position_in_map_frenet, acc_now, track_length):
        # Updating parameters from manager
        self.state = state
        self.position_in_map = position_in_map

        #-------------------------------Future Position-----------------------------
        self.future_position = np.zeros((1, 3))
        #-------------------------------Future Position-----------------------------

        self.waypoint_array_in_map = waypoint_array_in_map
        self.speed_now = speed_now
        self.opponent = opponent
        self.position_in_map_frenet = position_in_map_frenet
        self.acc_now = acc_now
        self.track_length = track_length

        ## PREPROCESS ##
        # speed vector
        yaw = self.position_in_map[0, 2]

        v = [np.cos(yaw)*self.speed_now, np.sin(yaw)*self.speed_now]

        #-------------------------------Future Position-----------------------------

        self.future_position = self.calc_future_position(self.future_constant)

        #-------------------------------Future Position-----------------------------

        self.idx_nearest_waypoint = self.nearest_waypoint(self.position_in_map[0, :2], self.waypoint_array_in_map[:, :2])

        # if all waypoints are equal set self.idx_nearest_waypoint to 0
        if np.isnan(self.idx_nearest_waypoint):
            self.idx_nearest_waypoint = 0

        if self.enhanced_lateral_control_enabled:
            (self.curvature_waypoints,
             self._enhanced_signed_curvature) = self._distance_preview_curvature()
        else:
            # Keep the legacy preview whenever it contains points. A finite
            # local route can end before that window: use its remaining tail
            # instead of mean(empty), which poisons speed and steering with NaN.
            curvature_preview = self.waypoint_array_in_map[
                self.idx_nearest_waypoint+10:self.idx_nearest_waypoint+20, 5]
            if curvature_preview.size == 0:
                curvature_preview = self.waypoint_array_in_map[
                    self.idx_nearest_waypoint:, 5]
            self.curvature_waypoints = np.mean(np.abs(curvature_preview))

        # calculate future lateral error and future lateral error norm

        self.future_lat_e_norm, self.future_lat_err = self.calc_future_lateral_error_norm()

        ### LONGITUDINAL CONTROL ###

        #-----------------------------------------Future-------------------------------------------
        self.speed_command = self.calc_speed_command(v, self.future_lat_e_norm)
        #-----------------------------------------Future-------------------------------------------

        self.speed_command = self.speed_adjust_heading(self.speed_command)
        self.speed_command *= self._slip_speed_scale()

        # POSTPROCESS for acceleration/speed decision

        if self.speed_command is not None:
            speed = max(self.speed_command, 0)
            acceleration = 0
            jerk = 0

        else:
            speed = 0
            jerk = 0
            acceleration = 0
            self.logger_warn("[Controller] speed was none")

        ### LATERAL CONTROL ###

        steering_angle = None
        self.future_idx_nearest_waypoint = self.nearest_waypoint(self.future_position[0, :2], self.waypoint_array_in_map[:, :2])

        #-----------------------------------------Future-------------------------------------------
        if self.enhanced_lateral_control_enabled:
            guidance = self.calc_enhanced_l1_guidance(self.future_lat_err)
            near_point = guidance['near_point']
            far_point = guidance['far_point']
            near_weight = guidance['near_weight']
            steering_angle = self.calc_steering_angle_for_future(
                near_point, guidance['near_distance'], yaw,
                self.future_lat_e_norm, v,
                far_L1_point=far_point,
                far_L1_distance=guidance['far_distance'],
                near_weight=near_weight,
                feedforward_curvature=guidance['signed_curvature'],
            )
            L1_point = near_weight * near_point + (1.0 - near_weight) * far_point
            L1_distance = (near_weight * guidance['near_distance']
                           + (1.0 - near_weight) * guidance['far_distance'])
        else:
            L1_point, L1_distance = self.calc_future_L1_point(self.future_lat_err)
            steering_angle = self.calc_steering_angle_for_future(
                L1_point, L1_distance, yaw, self.future_lat_e_norm, v)
        #-----------------------------------------Future-------------------------------------------

        if L1_point.any() is not None:
            self.current_steer_command = steering_angle

        else:
            raise Exception("L1_point is None")

        speed = self.AEB_for_weird_local_wpnt(speed)

        return speed, acceleration, jerk, steering_angle, L1_point, L1_distance, self.idx_nearest_waypoint, self.curvature_waypoints, self.future_position

    def AEB_for_weird_local_wpnt(self, speed):
        nearest_local_wpnt = self.waypoint_array_in_map[self.idx_nearest_waypoint, :2]

        local_wpnt_dist = np.sqrt((self.position_in_map[0, 0] - nearest_local_wpnt[0])**2 + (self.position_in_map[0, 1] - nearest_local_wpnt[1])**2)

        if local_wpnt_dist >= self.AEB_thres:
            return 2.0
        else:
            return speed

    def calc_steering_angle_for_future(
            self, future_L1_point, L1_distance, yaw, furture_lat_e_norm, v,
            far_L1_point=None, far_L1_distance=None, near_weight=1.0,
            feedforward_curvature=0.0):
        """
        The purpose of this function is to calculate the steering angle based on the L1 point, desired lateral acceleration and velocity

        Inputs:
            future_L1_point: future_L1_point in frenet coordinates at L1 distance in front of the car
            L1_distance: distance of the L1 point to the car
            yaw: yaw angle of the car
            furture_lat_e_norm: future normed lateral error
            v : future speed vector

        Returns:
            steering_angle: calculated steering angle


        """
        marks = MarkerArray()
        for i in range(1):
            mrk = Marker()
            mrk.header.frame_id = "map"
            mrk.type = mrk.SPHERE
            mrk.scale.x = 0.3
            mrk.scale.y = 0.3
            mrk.scale.z = 0.3
            mrk.color.a = 1.0
            mrk.color.b = 1.0

            mrk.id = i
            mrk.pose.position.x = self.future_position[0, 0]
            mrk.pose.position.y = self.future_position[0, 1]
            mrk.pose.orientation.w = 1.0
            marks.markers.append(mrk)

        if self.predict_pub is not None:
            self.predict_pub.publish(marks)

        if (self.state == "TRAILING") and (self.opponent is not None):
            speed_la_for_lu = self.speed_now
        else:
            adv_ts_st = self.speed_lookahead_for_steer
            la_position_steer = [self.future_position[0, 0] + v[0]*adv_ts_st, self.future_position[0, 1] + v[1]*adv_ts_st]
            idx_future_la_steer = self.nearest_waypoint(la_position_steer, self.waypoint_array_in_map[:, :2])
            speed_la_for_lu = self.waypoint_array_in_map[idx_future_la_steer, 2]

        speed_for_lu = self.speed_adjust_lat_err(speed_la_for_lu, furture_lat_e_norm)

        Future_L1_vector = np.array([
            future_L1_point[0] - self.future_position[0, 0],
            future_L1_point[1] - self.future_position[0, 1],
        ])

        if far_L1_point is None:
            if np.linalg.norm(Future_L1_vector) == 0:
                self.logger_warn("[Controller] norm of L1 vector was 0, eta is set to 0")
                eta = 0
            else:
                eta = np.arcsin(
                    np.dot([-np.sin(yaw), np.cos(yaw)], Future_L1_vector)
                    / np.linalg.norm(Future_L1_vector))
            # Exact legacy Pure-Pursuit branch for every existing launch.
            steering_angle = np.arctan(
                2*self.wheelbase*np.sin(eta)/L1_distance)
            heading_guidance_vector = Future_L1_vector
        else:
            near_steer, near_vector = self._pure_pursuit_component(
                future_L1_point, L1_distance, yaw)
            far_steer, far_vector = self._pure_pursuit_component(
                far_L1_point, far_L1_distance, yaw)
            weight = float(np.clip(near_weight, 0.0, 1.0))
            steering_angle = weight * near_steer + (1.0 - weight) * far_steer
            near_unit = near_vector / max(np.linalg.norm(near_vector), 1e-9)
            far_unit = far_vector / max(np.linalg.norm(far_vector), 1e-9)
            heading_guidance_vector = weight * near_unit + (1.0 - weight) * far_unit
            steering_angle += float(self.enhanced_feedforward_gain) * np.arctan(
                self.wheelbase * float(feedforward_curvature))

        dt = 1.0 / self.loop_rate

        #-------------------------Steering Scaling-----------------------------

        # modifying steer based on heading

        steering_angle += self.compute_future_heading_correction(
            heading_guidance_vector, yaw, dt, self.speed_now)

        # modifying steer based on acceleration
        #########################################
        steering_angle = self.acc_scaling(steering_angle)
        #########################################

        # modifying steer based on speed

        steering_angle = self.speed_steer_scaling(steering_angle, speed_for_lu)

        # modifying steer based on velocity

        steering_angle *= np.clip(1 + (self.speed_now/10), 1, self.steer_gain_for_speed)

        # modifying steer based on lateral error

        steering_angle = self.steer_scaling_for_lat_err(steering_angle, self.future_lat_err)

        #-------------------------Steering Scaling-----------------------------

        # Limit the steering slew rate. max_steer_rate_rad_s=20 at the normal
        # 50 Hz loop preserves the former 0.4 rad/tick hard-coded behaviour.
        threshold = max(0.0, float(self.max_steer_rate_rad_s)) / self.loop_rate
        if abs(steering_angle - self.curr_steering_angle) > threshold:
            self.logger_info("steering angle clipped")
        steering_angle = np.clip(steering_angle, self.curr_steering_angle - threshold, self.curr_steering_angle + threshold)
        steering_angle = np.clip(steering_angle, -0.53, 0.53)

        self.curr_steering_angle = steering_angle

        return steering_angle

    def _pure_pursuit_component(self, point, distance, yaw):
        vector = np.asarray(point, dtype=float) - self.future_position[0, :2]
        norm = np.linalg.norm(vector)
        if norm <= 1e-9:
            return 0.0, vector
        eta = np.arcsin(np.clip(
            np.dot([-np.sin(yaw), np.cos(yaw)], vector) / norm, -1.0, 1.0))
        distance = max(float(distance), 1e-6)
        steering = np.arctan(2.0 * self.wheelbase * np.sin(eta) / distance)
        return float(steering), vector

    def _distance_preview_curvature(self):
        """Return distance-window curvature risk and signed feedforward curvature."""
        start = int(np.clip(
            self.idx_nearest_waypoint, 0, len(self.waypoint_array_in_map) - 1))
        section = self.waypoint_array_in_map[start:]
        if len(section) == 0 or section.shape[1] <= 5:
            return 0.0, 0.0

        speed = max(abs(float(self.speed_now)), 0.0)
        minimum = max(float(self.enhanced_preview_min_m), 0.1)
        maximum = max(float(self.enhanced_preview_max_m), minimum)
        preview_distance = float(np.clip(
            speed * float(self.enhanced_preview_time_sec), minimum, maximum))

        if len(section) == 1:
            curvature = float(section[0, 5])
            return abs(curvature), curvature
        segment_lengths = np.linalg.norm(np.diff(section[:, :2], axis=0), axis=1)
        distances = np.r_[0.0, np.cumsum(segment_lengths)]
        end = min(
            max(2, int(np.searchsorted(distances, preview_distance, side='right')) + 1),
            len(section),
        )
        distances = distances[:end]
        curvatures = np.asarray(section[:end, 5], dtype=float)
        valid = np.isfinite(distances) & np.isfinite(curvatures)
        if not np.any(valid):
            return 0.0, 0.0
        distances = distances[valid]
        curvatures = curvatures[valid]

        decay = max(float(self.enhanced_curvature_distance_decay), 0.0)
        weights = np.exp(-decay * distances / max(preview_distance, 1e-6))
        weight_sum = max(float(np.sum(weights)), 1e-9)
        mean_abs = float(np.sum(weights * np.abs(curvatures)) / weight_sum)
        signed = float(np.sum(weights * curvatures) / weight_sum)
        max_abs = float(np.max(np.abs(curvatures)))
        blend = float(np.clip(self.enhanced_curvature_max_blend, 0.0, 1.0))
        risk = blend * max_abs + (1.0 - blend) * mean_abs
        return float(risk), signed

    def calc_enhanced_l1_guidance(self, future_lateral_error):
        """Build filtered near/far L1 points from the distance preview."""
        speed = max(abs(float(self.speed_now)), 0.0)
        if speed < 2.0:
            speed_reference = np.clip(
                self.speed_command, self.speed_now - 1.0, self.speed_now + 1.0)
        else:
            speed_reference = speed

        base_distance = self.m_l1 * speed_reference + self.q_l1
        lower_bound = max(
            float(self.t_clip_min), np.sqrt(2.0) * abs(float(future_lateral_error)))
        upper_bound = max(float(self.t_clip_max), lower_bound)
        curve_denom = 1.0 + max(float(self.enhanced_curve_lookahead_gain), 0.0) * (
            float(self.curvature_waypoints) * max(speed, 1.0))
        target_near = float(np.clip(
            base_distance / max(curve_denom, 1.0), lower_bound, upper_bound))

        if (self._filtered_enhanced_lookahead is None
                or not np.isfinite(self._filtered_enhanced_lookahead)):
            self._filtered_enhanced_lookahead = target_near
        entering = target_near < self._filtered_enhanced_lookahead
        alpha = (self.enhanced_lookahead_enter_alpha if entering
                 else self.enhanced_lookahead_exit_alpha)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        self._filtered_enhanced_lookahead = (
            alpha * target_near
            + (1.0 - alpha) * self._filtered_enhanced_lookahead)
        near_distance = float(np.clip(
            self._filtered_enhanced_lookahead, lower_bound, upper_bound))

        far_scale = max(float(self.enhanced_far_lookahead_scale), 1.0)
        far_distance = float(np.clip(
            max(near_distance, base_distance * far_scale), lower_bound, upper_bound))
        near_distance = self._apply_static_hold_l1_limit(near_distance)
        far_distance = self._apply_static_hold_l1_limit(far_distance)
        near_point = self.waypoint_at_distance_before_car(
            near_distance, self.waypoint_array_in_map[:, :2],
            self.future_idx_nearest_waypoint)
        far_point = self.waypoint_at_distance_before_car(
            far_distance, self.waypoint_array_in_map[:, :2],
            self.future_idx_nearest_waypoint)

        low = float(self.enhanced_dual_curvature_low)
        high = max(float(self.enhanced_dual_curvature_high), low + 1e-6)
        normalized = float(np.clip(
            (self.curvature_waypoints - low) / (high - low), 0.0, 1.0))
        near_weight = normalized * normalized * (3.0 - 2.0 * normalized)
        return {
            'near_point': near_point,
            'near_distance': near_distance,
            'far_point': far_point,
            'far_distance': far_distance,
            'near_weight': near_weight,
            'signed_curvature': self._enhanced_signed_curvature,
        }

    def calc_future_L1_point(self, future_lateral_error):

        # calculate future L1 guidance

        if self.speed_now < 2.0:

            speed = np.clip(self.speed_command, self.speed_now - 1, self.speed_now + 1)
            speed_scaler = self.m_l1 * speed

        else:

            speed_scaler = self.m_l1 * self.speed_now

        if self.state == "START":
            curvature_scaler = self.start_curvature_factor*self.curvature_waypoints
        else:
            curvature_scaler = self.curvature_factor*self.curvature_waypoints*self.speed_now*self.speed_now

        L1_distance = (speed_scaler - curvature_scaler) + self.q_l1

        # clip lower bound to avoid ultraswerve when far away from mincurv
        lower_bound = max(self.t_clip_min, np.sqrt(2)*future_lateral_error)

        L1_distance = np.clip(L1_distance, lower_bound, self.t_clip_max)

        # Opt-in static-path guard. The manager supplies the distance to the
        # planner's hold end; capping here prevents L1 from selecting the
        # return suffix while the obstacle's rear edge is still ahead.
        L1_distance = self._apply_static_hold_l1_limit(L1_distance)

        future_L1_point = self.waypoint_at_distance_before_car(L1_distance, self.waypoint_array_in_map[:, :2], self.future_idx_nearest_waypoint)

        return future_L1_point, L1_distance

    def _apply_static_hold_l1_limit(self, distance):
        """Cap any normal or enhanced lookahead at the static hold end."""
        distance = float(distance)
        if (self.static_hold_l1_enabled and self.static_avoidance_active
                and self.static_hold_l1_limit_m is not None
                and np.isfinite(self.static_hold_l1_limit_m)):
            return min(
                distance,
                max(float(self.static_hold_l1_min_distance_m),
                    float(self.static_hold_l1_limit_m)),
            )
        return distance

    def calc_speed_command(self, v, lat_e_norm):
        """
        The purpose of this function is to isolate the speed calculation from the main control_loop

        Inputs:
            v: speed vector
            lat_e_norm: normed lateral error
            curvature_waypoints: -
        Returns:
            speed_command: calculated and adjusted speed, which can be sent to mux
        """

        # lookahead for speed (speed delay incorporation by propagating position)
        adv_ts_sp = self.speed_lookahead
        offset = 2
        la_position = [self.position_in_map[0, 0] + v[0]*adv_ts_sp, self.position_in_map[0, 1] + v[1]*adv_ts_sp]
        idx_la_position = self.nearest_waypoint(la_position, self.waypoint_array_in_map[:, :2])
        idx_la_position = np.clip(idx_la_position + offset, 0, len(self.waypoint_array_in_map) - 1)
        global_speed = self.waypoint_array_in_map[idx_la_position, 2]
        cur_speed = self.speed_now

        if cur_speed < 0:
            cur_speed = 0

        if (self.state == "START"
            and self.boost_mode
            and self.waypoint_array_in_map[0, 7] > 0):
            if (global_speed-cur_speed) > 0:
                global_speed = self.start_speed
            elif self.cur_state_speed - cur_speed > 0:
                self.cur_state_speed -= self.speed_diff_thres * (self.cur_state_speed - cur_speed)
                global_speed = self.cur_state_speed
            else:
                self.boost_mode = False
        else:
            self.boost_mode = False

        if ((self.state == "TRAILING") and (self.opponent is not None)):  # Trailing controller
            speed_command = self.trailing_controller(global_speed)
        else:
            self.trailing_speed = global_speed
            self.i_gap = 0
            speed_command = global_speed

        speed_command = self.speed_adjust_lat_err(speed_command, lat_e_norm)

        return speed_command

    def trailing_controller(self, global_speed):
        """
        Adjust the speed of the ego car to trail the opponent at a fixed distance
        Inputs:
            speed_command: velocity of global raceline
            self.opponent: frenet s position and vs velocity of opponent
            self.position_in_map_frenet: frenet s position and vs veloctz of ego car
        Returns:
            trailing_command: reference velocity for trailing
        """

        self.gap = (self.opponent[0] - self.position_in_map_frenet[0]) % self.track_length  # gap to opponent
        self.gap_actual = self.gap
        self.gap_should = self.trailing_vel_gain * self.speed_now + self.trailing_gap

        self.gap_error = self.gap_should - self.gap_actual
        self.v_diff = self.position_in_map_frenet[2] - self.opponent[2]
        self.i_gap = np.clip(self.i_gap + self.gap_error/self.loop_rate, -10, 10)

        p_value = self.gap_error * self.trailing_p_gain
        d_value = self.v_diff * self.trailing_d_gain
        i_value = self.i_gap * self.trailing_i_gain

        self.trailing_command = np.clip(self.opponent[2] - p_value - i_value - d_value, 0, global_speed)
        if not self.opponent[4] and self.gap_actual > self.gap_should:
            self.trailing_command = max(self.blind_trailing_speed, self.trailing_command)

        return self.trailing_command

    def distance(self, point1, point2):
        return np.linalg.norm(point2 - point1)

    def acc_scaling(self, steer):
        """
        Steer scaling based on acceleration
        increase steer when accelerating
        decrease steer when decelerating

        Returns:
            steer: scaled steering angle based on acceleration
        """

        if self.start_mode:
            return steer

        if np.mean(self.acc_now) >= 1:
            steer *= self.acc_scaler_for_steer
        elif np.mean(self.acc_now) <= -3.0:
            if self.state == "START":
                steer *= 0.7
            else:
                steer *= self.dec_scaler_for_steer

        return steer

    def speed_steer_scaling(self, steer, speed):
        """
        Steer scaling based on speed
        decrease steer when driving fast

        Returns:
            steer: scaled steering angle based on speed
        """
        speed_diff = max(0.1, self.end_scale_speed-self.start_scale_speed)  # to prevent division by zero
        downscale_factor = (self.static_avoidance_downscale_factor
                            if self.static_avoidance_active else self.downscale_factor)
        factor = 1 - np.clip((speed - self.start_scale_speed)/(speed_diff), 0.0, 1.0) * downscale_factor
        steer *= factor
        return steer

    def steer_scaling_for_lat_err(self, steer, lateral_error):

        if self.start_mode:
            return steer

        factor = np.exp(np.log(2)*lateral_error)

        steer *= factor
        return steer

    def calc_future_lateral_error_norm(self):
        """
        Calculates future lateral error

        Returns:
           future lat_e_norm: normalization of the future lateral error
           future lateral_error: future distance from car's position to nearest waypoint
        """
        future_position = self.future_position[0, :2]
        idx_future_local_wpnts = self.nearest_waypoint(future_position, self.waypoint_array_in_map[:, :2])
        future_local_wpnts_d = abs(self.waypoint_array_in_map[idx_future_local_wpnts, 8])
        future_potision_s, future_position_d = self.converter.get_frenet([self.future_position[0, 0]], [self.future_position[0, 1]])
        future_position_d = abs(future_position_d[0])
        future_lat_err = future_position_d - future_local_wpnts_d

        max_lat_e = 1
        min_lat_e = 0.
        lat_e_clip = np.clip(future_lat_err, a_min=min_lat_e, a_max=max_lat_e)
        lat_e_norm = ((lat_e_clip - min_lat_e) / (max_lat_e - min_lat_e))
        return lat_e_norm, future_lat_err

    def speed_adjust_lat_err(self, global_speed, lat_e_norm):
        """
        Reduce speed from the global_speed based on the lateral error
        and curvature of the track. lat_e_coeff scales the speed reduction:
        lat_e_coeff = 0: no account for lateral error
        lat_e_coaff = 1: maximum accounting

        Returns:
            global_speed: the speed we want to follow
        """
        # scaling down global speed with lateral error and curvature
        lat_e_coeff = self.lat_err_coeff  # must be in [0, 1]
        lat_e_norm *= self.speed_factor_for_lat_err
        curv = np.clip(2*(np.mean(self.curvature_waypoints)/0.8) - 2, a_min=0.0, a_max=1.0)  # 0.8 ca. max curvature mean
        curv *= self.speed_factor_for_curvature
        global_speed *= (1.0 - lat_e_coeff + lat_e_coeff*np.exp(-lat_e_norm*curv))
        return global_speed

    def speed_adjust_heading(self, speed_command):
        """
        Reduce speed from the global_speed based on the heading error.
        If the difference between the map heading and the actual heading
        is larger than 10 degrees, the speed gets scaled down linearly up to 0.5x

        Returns:
            global_speed: the speed we want to follow
        """

        heading = self.position_in_map[0, 2]
        map_heading = self.waypoint_array_in_map[self.idx_nearest_waypoint, 6]
        if abs(heading - map_heading) > np.pi:
            heading_error = 2*np.pi - abs(heading - map_heading)
        else:
            heading_error = abs(heading - map_heading)

        if heading_error < self.heading_error_thres*np.pi/180:  # 10 degrees error is okay
            return speed_command
        elif heading_error < np.pi/2:
            scaler = 1 - 0.5 * heading_error/(np.pi/2)
        else:
            scaler = 0.5
        return speed_command * scaler

    def _slip_speed_scale(self):
        """Return an opt-in speed multiplier from IMU/model disagreement.

        The baseline controller did not apply an IMU slip correction. Disabled
        protection therefore returns exactly 1.0 and clears its filter state.
        """
        if not self.slip_protection_enabled:
            self._filtered_slip_error = None
            return 1.0

        speed = abs(float(self.speed_now))
        min_speed = max(float(self.slip_min_speed_mps), 0.0)
        if speed <= min_speed or self.wheelbase <= 1e-6:
            self._filtered_slip_error = None
            return 1.0

        steering = float(self.current_steer_command)
        rear_length = 0.48 * self.wheelbase
        beta_model = np.arctan((rear_length / self.wheelbase) * np.tan(steering))
        beta_imu = np.arcsin(np.clip(self.wheelbase * self.yaw_rate / speed, -1.0, 1.0))
        raw_error = abs(beta_imu - beta_model)

        alpha = float(np.clip(self.slip_filter_alpha, 0.0, 1.0))
        if self._filtered_slip_error is None:
            self._filtered_slip_error = raw_error
        else:
            self._filtered_slip_error = (
                alpha * raw_error + (1.0 - alpha) * self._filtered_slip_error)

        threshold = max(float(self.slip_threshold_rad), 0.0)
        full_scale = max(float(self.slip_full_scale_rad), threshold + 1e-6)
        normalized_error = np.clip(
            (self._filtered_slip_error - threshold) / (full_scale - threshold),
            0.0, 1.0)
        weight = float(np.clip(self.slip_speed_weight, 0.0, 1.0))
        minimum_ratio = float(np.clip(self.slip_min_speed_ratio, 0.0, 1.0))
        return max(minimum_ratio, 1.0 - weight * normalized_error)

    def compute_future_heading_correction(self, L1_vector, yaw, dt, speed,
                               alpha=0.1, v_threshold=15.0,
                               use_pid=True, use_filter=True):

        target_heading = np.arctan2(L1_vector[1], L1_vector[0])
        heading_error = target_heading - yaw
        heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi

        if use_filter:
            if not hasattr(self, 'filtered_heading_error'):
                self.filtered_heading_error = heading_error
            self.filtered_heading_error = alpha * heading_error + (1 - alpha) * self.filtered_heading_error
            heading_error = self.filtered_heading_error

        if speed < v_threshold:
            dynamic_gain = self.KP * (speed / v_threshold)
        else:
            dynamic_gain = self.KP

        if self.state == "OVERTAKE":
            dynamic_gain *= 0.65

        if not hasattr(self, 'heading_error_integral'):
            self.heading_error_integral = 0.0
        if not hasattr(self, 'prev_heading_error'):
            self.prev_heading_error = heading_error

        if use_pid:
            self.heading_error_integral += heading_error * dt
            derivative = (heading_error - self.prev_heading_error) / dt if dt > 0 else 0.0
            self.prev_heading_error = heading_error

            correction = dynamic_gain * heading_error + self.KI * self.heading_error_integral + self.KD * derivative
        else:
            correction = dynamic_gain * heading_error

        return correction

    def calc_future_position(self, T):
        """
        Predicts the future vehicle state (position and heading) T seconds ahead
        based on the current vehicle state and updates self.position_in_map[0].

        Inputs:
            T: Prediction time (seconds), e.g., 0.25

        Assumes the following variables exist in self:
            self.position_in_map : 2D array with the first row containing [x, y, psi]
            self.speed_now       : Current vehicle speed (v)
            self.current_steer_command : Current steering input (delta)
            self.yaw_rate        : Current yaw rate from the IMU (rad/s)
            self.wheelbase       : Vehicle wheelbase (distance between front and rear axles)
        """

        x_current = self.position_in_map[0, 0]

        # Extract current state
        x_current = self.position_in_map[0, 0]
        y_current = self.position_in_map[0, 1]
        psi_current = self.position_in_map[0, 2]
        v = self.speed_now
        delta = self.current_steer_command  # Steering input

        # Vehicle geometry parameters.
        # Here, L_f and L_r are assumed to be 52% and 48% of the total wheelbase respectively.
        L_total = self.wheelbase
        L_f = 0.52 * L_total
        L_r = 0.48 * L_total

        # 1. Compute geometric slip angle (basic model)
        beta_model = np.arctan((L_r / (L_f + L_r)) * np.tan(delta))

        # 2. Estimate slip angle indirectly using IMU yaw rate data
        if abs(v) > 2.0:
            # If speed is sufficient, estimate slip angle from IMU yaw rate
            beta_imu = np.arcsin(np.clip(((L_f + L_r) * self.yaw_rate / v), -1.0, 1.0))
        else:
            beta_imu = beta_model  # Maintain basic model when speed is very low

        # 3. Optionally fuse IMU slip into future prediction. Disabled
        # protection keeps the historical model-only (weight 0.0) result.
        imu_weight = (float(np.clip(self.slip_imu_future_weight, 0.0, 1.0))
                      if self.slip_protection_enabled else 0.0)
        beta_fused = (1.0 - imu_weight) * beta_model + imu_weight * beta_imu

        # 4. Predict future position using the fused slip angle
        future_x = x_current + v * np.cos(psi_current + beta_fused) * T
        future_y = y_current + v * np.sin(psi_current + beta_fused) * T

        # 5. Predict future heading:
        # Option A: Model-based prediction
        future_psi_model = psi_current + (v / (L_f + L_r)) * np.sin(beta_fused) * T
        # Option B: IMU-based prediction
        future_psi_imu = psi_current + self.yaw_rate * T
        # Use the same opt-in IMU weight for the heading prediction.
        future_psi = ((1.0 - imu_weight) * future_psi_model
                      + imu_weight * future_psi_imu)
        # Normalize heading to the range [-pi, pi]
        future_psi = np.arctan2(np.sin(future_psi), np.cos(future_psi))

        # Update the global state: overwrite self.position_in_map[0] with the future state.

        future_position = np.zeros((1, 3))

        future_position[0, 0] = future_x
        future_position[0, 1] = future_y
        future_position[0, 2] = future_psi

        return future_position

    def nearest_waypoint(self, position, waypoints):
        """
        Calculates index of nearest waypoint to the car

        Returns:
            index of nearest waypoint to the car
        """
        position_array = np.array([position]*len(waypoints))
        distances_to_position = np.linalg.norm(abs(position_array - waypoints), axis=1)
        return np.argmin(distances_to_position)

    def waypoint_at_distance_before_car(self, distance, waypoints, idx_waypoint_behind_car):
        """
        Calculates the waypoint at a certain frenet distance in front of the car

        Returns:
            waypoint as numpy array at a ceratin distance in front of the car
        """

        if distance is None:
            distance = self.t_clip_min
        if self.interpolate_lookahead_enabled:
            # Measure from the vehicle projection, not a quantized nearest
            # waypoint. Interpolation avoids 0.15 m target jumps at short L1.
            start = max(0, int(idx_waypoint_behind_car) - 1)
            section = np.asarray(waypoints[start:], dtype=float)
            if len(section) < 2:
                return section[-1].copy()
            delta = np.diff(section, axis=0)
            length = np.linalg.norm(delta, axis=1)
            arc = np.r_[0., np.cumsum(length)]
            count = min(2, len(delta))
            position = self.future_position[0, :2]
            fraction = np.clip(np.einsum('ij,ij->i', position - section[:count], delta[:count])
                               / np.maximum(length[:count] ** 2, 1e-12), 0., 1.)
            projections = section[:count] + fraction[:, None] * delta[:count]
            nearest = int(np.argmin(np.sum((projections - position) ** 2, axis=1)))
            target = arc[nearest] + fraction[nearest] * length[nearest] + max(0., float(distance))
            return np.array([np.interp(target, arc, section[:, j]) for j in range(2)])
        d_distance = distance

        # Extract only waypoints ahead of current index
        waypoints_ahead = waypoints[idx_waypoint_behind_car:]

        # Compute segment-wise distances between waypoints
        deltas = np.diff(waypoints_ahead, axis=0)
        seg_lengths = np.linalg.norm(deltas, axis=1)

        # Compute cumulative distances
        cum_lengths = np.cumsum(seg_lengths)

        # Find the first index where cumulative distance exceeds lookahead
        idx_offset = min(np.searchsorted(cum_lengths, d_distance), len(waypoints_ahead) - 1)

        return waypoints_ahead[idx_offset]
