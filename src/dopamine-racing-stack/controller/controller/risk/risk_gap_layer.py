import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RiskGapOutput:
    speed: float
    acceleration: float
    jerk: float
    steering: float
    risk: float
    obstacle_intensity: float
    gap_steer: float


class RiskAwareGapLayer:
    """Reactive safety layer inspired by the legacy f1tenth final-race code.

    The layer does not replace the existing DOPAMINE planner/controller. It reads
    the latest scan, estimates forward obstacle risk and a free-space steering
    hint, then limits speed and optionally blends steering only when risk is high.
    """

    def __init__(self, **kwargs):
        self.enabled = self._as_bool(kwargs.get("enabled", False))
        self.max_lidar_dist = float(kwargs.get("max_lidar_dist", 8.0))
        self.front_fov_deg = float(kwargs.get("front_fov_deg", 100.0))
        self.smooth_deg = float(kwargs.get("smooth_deg", 1.0))
        self.disp_thresh = float(kwargs.get("disp_thresh", 0.5))
        self.bubble_m = float(kwargs.get("bubble_m", 0.35))
        self.track_width = float(kwargs.get("track_width", 1.8))
        self.safe_distance = float(kwargs.get("safe_distance", 1.0))
        self.obstacle_enter_dist = float(kwargs.get("obstacle_enter_dist", 1.8))
        self.obstacle_hard_dist = float(kwargs.get("obstacle_hard_dist", 0.75))
        self.max_steer = float(kwargs.get("max_steer", 0.4))
        self.steer_blend_max = float(kwargs.get("steer_blend_max", 0.35))
        self.risk_smoothing_alpha = float(kwargs.get("risk_smoothing_alpha", 0.4))
        self.speed_floor_ratio = float(kwargs.get("speed_floor_ratio", 0.35))
        self.emergency_threshold = float(kwargs.get("emergency_threshold", 0.82))
        self.emergency_speed_ratio = float(kwargs.get("emergency_speed_ratio", 0.35))
        self.curvature_low = float(kwargs.get("curvature_low", 0.08))
        self.curvature_high = float(kwargs.get("curvature_high", 0.5))
        self.tracking_low = float(kwargs.get("tracking_low", 0.25))
        self.tracking_high = float(kwargs.get("tracking_high", 0.9))
        self.weights = np.asarray([
            float(kwargs.get("curvature_weight", 1.0)),
            float(kwargs.get("steering_weight", 0.8)),
            float(kwargs.get("obstacle_weight", 1.4)),
            float(kwargs.get("tracking_weight", 0.8)),
            float(kwargs.get("recovery_weight", 0.7)),
        ], dtype=float)
        self.filtered_risk = 0.0
        self.obstacle_intensity = 0.0
        self.gap_steer = 0.0

    @staticmethod
    def _as_bool(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    @staticmethod
    def _norm(value, low, high):
        if high <= low:
            return 1.0 if value > high else 0.0
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    def update_scan(self, scan):
        if scan is None or not scan.ranges:
            self.obstacle_intensity = 0.0
            self.gap_steer = 0.0
            return

        ranges = np.asarray(scan.ranges, dtype=float)
        ranges = np.where(np.isfinite(ranges), ranges, self.max_lidar_dist)
        ranges = np.clip(ranges, 0.0, self.max_lidar_dist)
        if scan.angle_increment <= 0.0:
            return

        half_fov = math.radians(self.front_fov_deg) * 0.5
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        mask = (angles >= -half_fov) & (angles <= half_fov)
        if np.count_nonzero(mask) < 3:
            return

        proc = ranges[mask].copy()
        proc_angles = angles[mask]
        inc = float(scan.angle_increment)

        w = max(1, int(round(math.radians(self.smooth_deg) / inc)))
        if w > 1:
            proc = np.convolve(proc, np.ones(w) / w, "same")

        center = len(proc) // 2
        fwd_width = max(1, int(round(math.radians(20.0) / inc)))
        fwd = proc[max(0, center - fwd_width):min(len(proc), center + fwd_width + 1)]
        min_forward = float(np.min(fwd)) if len(fwd) else self.max_lidar_dist
        den = max(self.obstacle_enter_dist - self.obstacle_hard_dist, 1e-3)
        self.obstacle_intensity = float(np.clip((self.obstacle_enter_dist - min_forward) / den, 0.0, 1.0))

        free = proc >= max(self.safe_distance, 0.5 * self.track_width)
        self._apply_disparity_bubbles(proc, free, inc)

        closest = int(np.argmin(proc))
        bubble = int(math.ceil(math.atan2(self.bubble_m * (1.0 + self.obstacle_intensity), max(proc[closest], 0.05)) / inc))
        free[max(0, closest - bubble):min(len(free), closest + bubble + 1)] = False

        target = self._best_gap_index(free, proc, center)
        self.gap_steer = float(np.clip(proc_angles[target], -self.max_steer, self.max_steer))

    def _apply_disparity_bubbles(self, proc, free, inc):
        for i in np.where(np.abs(np.diff(proc)) > self.disp_thresh)[0]:
            near_idx = i if proc[i] < proc[i + 1] else i + 1
            near = max(float(proc[near_idx]), 0.05)
            beams = int(math.ceil(math.atan2(self.bubble_m, near) / inc))
            if near_idx == i:
                free[i + 1:min(len(free), i + 1 + beams)] = False
            else:
                free[max(0, i + 1 - beams):i + 1] = False

    @staticmethod
    def _best_gap_index(free, ranges, center):
        if not np.any(free):
            return center
        edges = np.where(np.diff(np.concatenate(([0], free.view(np.int8), [0]))))[0]
        starts, ends = edges[0::2], edges[1::2]
        best_score = -1.0
        best = center
        for start, end in zip(starts, ends):
            if end <= start:
                continue
            idxs = np.arange(start, end)
            clearance = ranges[idxs] / max(float(np.max(ranges)), 1e-3)
            centered = 1.0 - np.abs(idxs - center) / max(center, 1)
            scores = 1.2 * clearance + 0.5 * centered
            k = int(np.argmax(scores))
            if scores[k] > best_score:
                best_score = float(scores[k])
                best = int(idxs[k])
        return best

    def apply(self, speed, acceleration, jerk, steering, curvature, tracking_error):
        if not self.enabled:
            return RiskGapOutput(speed, acceleration, jerk, steering, 0.0, 0.0, 0.0)

        curvature_risk = self._norm(abs(float(curvature)), self.curvature_low, self.curvature_high)
        steering_risk = float(np.clip(abs(float(steering)) / max(self.max_steer, 1e-3), 0.0, 1.0))
        obstacle_risk = float(np.clip(self.obstacle_intensity, 0.0, 1.0))
        tracking_risk = self._norm(abs(float(tracking_error)), self.tracking_low, self.tracking_high)
        recovery_risk = float(np.clip(max(steering_risk, tracking_risk) * obstacle_risk, 0.0, 1.0))
        risks = np.asarray([curvature_risk, steering_risk, obstacle_risk, tracking_risk, recovery_risk])
        raw = float(np.dot(self.weights, risks) / max(float(np.sum(self.weights)), 1e-6))
        raw = float(np.clip(raw, 0.0, 1.0))

        alpha = float(np.clip(self.risk_smoothing_alpha, 0.0, 1.0))
        self.filtered_risk = alpha * raw + (1.0 - alpha) * self.filtered_risk

        base_speed = abs(float(speed))
        sign = -1.0 if speed < 0.0 else 1.0
        floor = base_speed * float(np.clip(self.speed_floor_ratio, 0.0, 1.0))
        limited = base_speed - self.filtered_risk * (base_speed - floor)
        if raw >= self.emergency_threshold:
            limited = min(limited, base_speed * self.emergency_speed_ratio)

        blend = float(np.clip(self.steer_blend_max * obstacle_risk, 0.0, self.steer_blend_max))
        blended_steer = (1.0 - blend) * float(steering) + blend * self.gap_steer
        blended_steer = float(np.clip(blended_steer, -self.max_steer, self.max_steer))

        return RiskGapOutput(sign * limited, acceleration, jerk, blended_steer,
                             self.filtered_risk, obstacle_risk, self.gap_steer)
