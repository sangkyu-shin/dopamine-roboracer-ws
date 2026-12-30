#!/usr/bin/env python3

import csv
import math
import os
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class SimulationMetricsNode(Node):
    def __init__(self):
        super().__init__('simulation_metrics')
        self.declare_parameter('out_path', '/tmp/dopamine_metrics.csv')
        self.declare_parameter('label', 'run')
        self.declare_parameter('front_fov_deg', 90.0)
        self.declare_parameter('warmup_sec', 3.0)

        self.out_path = str(self.get_parameter('out_path').value)
        self.label = str(self.get_parameter('label').value)
        self.front_fov = math.radians(float(self.get_parameter('front_fov_deg').value))
        self.warmup_sec = float(self.get_parameter('warmup_sec').value)

        self.start_wall = time.time()
        self.last_odom = None
        self.cmd = None
        self.risk = None
        self.scan_min = None
        self.scan_front_min = None
        self.path_length = 0.0
        self.rows = []
        self.summary_written = False

        self.create_subscription(
            AckermannDriveStamped, '/vesc/high_level/ackermann_cmd', self._cmd_cb, 10)
        self.create_subscription(Odometry, '/car_state/odom', self._odom_cb, 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Point, '/controller/risk_gap', self._risk_cb, 10)
        self.create_timer(0.05, self._sample)
        self.create_timer(1.0, self._write_files)

        os.makedirs(os.path.dirname(self.out_path) or '.', exist_ok=True)
        self.get_logger().info(
            f'[metrics] recording {self.label} to {self.out_path}')

    def _cmd_cb(self, msg):
        self.cmd = msg

    def _risk_cb(self, msg):
        self.risk = msg

    def _odom_cb(self, msg):
        p = msg.pose.pose.position
        if self.last_odom is not None:
            lp = self.last_odom.pose.pose.position
            step = math.hypot(p.x - lp.x, p.y - lp.y)
            if step < 1.0:
                self.path_length += step
        self.last_odom = msg

    def _scan_cb(self, msg):
        vals = []
        front_vals = []
        angle = msg.angle_min
        half_front = 0.5 * self.front_fov
        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                vals.append(float(r))
                if abs(angle) <= half_front:
                    front_vals.append(float(r))
            angle += msg.angle_increment
        self.scan_min = min(vals) if vals else math.nan
        self.scan_front_min = min(front_vals) if front_vals else math.nan

    def _sample(self):
        if self.last_odom is None:
            return
        t = time.time() - self.start_wall
        p = self.last_odom.pose.pose.position
        actual_speed = float(self.last_odom.twist.twist.linear.x)
        cmd_speed = float(self.cmd.drive.speed) if self.cmd is not None else math.nan
        cmd_steer = float(self.cmd.drive.steering_angle) if self.cmd is not None else math.nan
        risk = float(self.risk.x) if self.risk is not None else math.nan
        obstacle = float(self.risk.y) if self.risk is not None else math.nan
        gap_steer = float(self.risk.z) if self.risk is not None else math.nan
        self.rows.append({
            'label': self.label,
            't': t,
            'x': float(p.x),
            'y': float(p.y),
            'actual_speed': actual_speed,
            'cmd_speed': cmd_speed,
            'cmd_steer': cmd_steer,
            'scan_min': self.scan_min if self.scan_min is not None else math.nan,
            'scan_front_min': self.scan_front_min if self.scan_front_min is not None else math.nan,
            'risk': risk,
            'obstacle': obstacle,
            'gap_steer': gap_steer,
            'path_length': self.path_length,
        })

    @staticmethod
    def _finite(rows, key):
        return [float(r[key]) for r in rows if math.isfinite(float(r[key]))]

    @staticmethod
    def _mean(values):
        return statistics.fmean(values) if values else math.nan

    @staticmethod
    def _max(values):
        return max(values) if values else math.nan

    @staticmethod
    def _min(values):
        return min(values) if values else math.nan

    def _summary(self):
        rows = [r for r in self.rows if float(r['t']) >= self.warmup_sec]
        if not rows:
            rows = self.rows
        cmd_speed = self._finite(rows, 'cmd_speed')
        actual_speed = self._finite(rows, 'actual_speed')
        cmd_steer_abs = [abs(v) for v in self._finite(rows, 'cmd_steer')]
        scan_front = self._finite(rows, 'scan_front_min')
        risk = self._finite(rows, 'risk')
        obstacle = self._finite(rows, 'obstacle')
        stopped_while_commanded = [
            r for r in rows
            if math.isfinite(float(r['cmd_speed']))
            and float(r['cmd_speed']) > 0.5
            and abs(float(r['actual_speed'])) < 0.05
        ]
        risk_active = [v for v in risk if v > 0.5]
        obstacle_active = [v for v in obstacle if v > 0.5]
        return {
            'label': self.label,
            'duration_sec': self.rows[-1]['t'] if self.rows else 0.0,
            'samples': len(self.rows),
            'path_length_m': self.path_length,
            'avg_cmd_speed_mps': self._mean(cmd_speed),
            'max_cmd_speed_mps': self._max(cmd_speed),
            'avg_actual_speed_mps': self._mean(actual_speed),
            'max_actual_speed_mps': self._max(actual_speed),
            'avg_abs_cmd_steer_rad': self._mean(cmd_steer_abs),
            'max_abs_cmd_steer_rad': self._max(cmd_steer_abs),
            'min_front_scan_m': self._min(scan_front),
            'stopped_while_commanded_sec': len(stopped_while_commanded) * 0.05,
            'max_risk': self._max(risk),
            'avg_risk': self._mean(risk),
            'risk_active_sec': len(risk_active) * 0.05,
            'max_obstacle': self._max(obstacle),
            'obstacle_active_sec': len(obstacle_active) * 0.05,
        }

    def _write_files(self):
        if not self.rows:
            return
        fields = list(self.rows[0].keys())
        with open(self.out_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        summary_path = self.out_path + '.summary.csv'
        summary = self._summary()
        with open(summary_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)
        self.summary_written = True
        self.get_logger().info(
            '[metrics] %s path=%.2fm avg_actual=%.2fm/s min_front=%.2fm stop_cmd=%.2fs max_risk=%.2f'
            % (summary['label'], summary['path_length_m'], summary['avg_actual_speed_mps'],
               summary['min_front_scan_m'], summary['stopped_while_commanded_sec'],
               summary['max_risk'] if math.isfinite(summary['max_risk']) else -1.0),
            throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = SimulationMetricsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._write_files()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
