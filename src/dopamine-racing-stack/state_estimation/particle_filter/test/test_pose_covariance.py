"""Regression tests for the PF covariance consumed by robot_localization."""

import numpy as np
import pytest

from particle_filter.pose_covariance import ros_pose_covariance


def test_ros_axes_preserve_variances_and_cross_covariances():
    """Signed correlations must never occupy a variance or the wrong axis."""
    covariance = np.array([[0.04, -0.005, 0.002],
                           [-0.005, 0.02, -0.003],
                           [0.002, -0.003, 0.09]])
    result = np.array(ros_pose_covariance(covariance, 0.7)).reshape(6, 6)
    np.testing.assert_allclose(np.diag(result), [0.04, 0.02, 0, 0, 0, 0.09])
    np.testing.assert_allclose(result[np.ix_([0, 1, 5], [0, 1, 5])], covariance)
    np.testing.assert_array_equal(result[[2, 3, 4]], 0)
    np.testing.assert_array_equal(result[:, [2, 3, 4]], 0)
    np.testing.assert_allclose(result, result.T)
    assert np.linalg.eigvalsh(result).min() >= -1e-12


def test_front_laser_yaw_uncertainty_moves_base_sideways():
    """A 27 cm forward lever arm creates y/yaw correlation when facing +x."""
    result = np.array(ros_pose_covariance(np.diag([0.01, 0.02, 0.04]),
                                          0.0, (0.27, 0.0, 0.0))).reshape(6, 6)
    assert result[0, 0] == pytest.approx(0.01)
    assert result[1, 1] == pytest.approx(0.02 + 0.27**2 * 0.04)
    assert result[1, 5] == pytest.approx(-0.27 * 0.04)
    assert result[5, 1] == pytest.approx(result[1, 5])
    assert result[5, 5] == pytest.approx(0.04)


def test_pf_publishes_base_pose_and_matching_covariance():
    """Exercise the real odometry publisher without starting a ROS graph."""
    from types import SimpleNamespace

    from rclpy.time import Time
    from particle_filter.particle_filter import ParticleFiler

    messages = []
    pose = np.array([1.0, 2.0, 0.0])
    pf = SimpleNamespace(
        PUBLISH_TF=False, PUBLISH_ODOM=True,
        bl2laser=(0.27, 0.0, 0.0),
        particles=np.array([[1.0, 2.0, -0.1], [1.0, 2.0, 0.1]]),
        weights=np.array([0.5, 0.5]), current_speed=2.0,
        odom_pub=SimpleNamespace(publish=messages.append),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=123)),
        _ensure_bl2laser=lambda: True,
    )
    pf._laser_pose_to_base_link = lambda p: ParticleFiler._laser_pose_to_base_link(pf, p)
    ParticleFiler.publish_tf(pf, pose)

    assert len(messages) == 1
    msg = messages[0]
    assert msg.header.frame_id == 'map'
    assert msg.child_frame_id == 'base_link'
    assert msg.pose.pose.position.x == pytest.approx(0.73)
    assert msg.pose.pose.position.y == pytest.approx(2.0)
    assert msg.pose.covariance[7] == pytest.approx(0.27**2 * 0.01)
    assert msg.pose.covariance[35] == pytest.approx(0.01)
    assert msg.pose.covariance[11] == pytest.approx(-0.0027)
    assert msg.pose.covariance[31] == pytest.approx(-0.0027)


@pytest.mark.parametrize('yaw,offset', [
    (0.0, (0.0, 0.0, 0.0)),
    (np.pi / 2, (0.27, 0.0, 0.0)),
    (-2.0, (0.27, -0.08, 0.6)),
    (np.pi - 1e-6, (-0.1, 0.2, -0.7)),
])
def test_covariance_matches_numerical_pose_transform(yaw, offset):
    """Check the Jacobian against independent finite differences of SE(2)."""
    dx, dy, dyaw = offset
    mount = np.array([[np.cos(dyaw), -np.sin(dyaw), dx],
                      [np.sin(dyaw), np.cos(dyaw), dy], [0, 0, 1]])

    def convert(pose):
        x, y, theta = pose
        laser = np.array([[np.cos(theta), -np.sin(theta), x],
                          [np.sin(theta), np.cos(theta), y], [0, 0, 1]])
        base = laser @ np.linalg.inv(mount)
        return np.array([base[0, 2], base[1, 2], theta - dyaw])

    pose = np.array([1.2, -0.4, yaw])
    epsilon = 1e-6
    jacobian = np.column_stack([
        (convert(pose + epsilon * axis) - convert(pose - epsilon * axis))
        / (2 * epsilon) for axis in np.eye(3)
    ])
    covariance = np.array([[0.04, -0.005, 0.002],
                           [-0.005, 0.02, -0.003],
                           [0.002, -0.003, 0.09]])
    result = np.array(ros_pose_covariance(covariance, yaw, offset)).reshape(6, 6)
    expected = jacobian @ covariance @ jacobian.T
    np.testing.assert_allclose(result[np.ix_([0, 1, 5], [0, 1, 5])],
                               expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(result, result.T, atol=1e-12)
    assert np.linalg.eigvalsh(result).min() >= -1e-12
