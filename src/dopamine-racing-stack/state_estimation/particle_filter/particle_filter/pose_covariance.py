"""Convert planar laser-pose covariance to a ROS base-pose covariance."""

import numpy as np


def ros_pose_covariance(laser_covariance, laser_yaw, base_to_laser=None):
    """Return a row-major 6x6 covariance in ROS (x, y, z, roll, pitch, yaw) order.

    The input is a 3x3 covariance of (map x, map y, laser yaw). If the static
    base-to-laser transform is known, propagate uncertainty through the same
    laser-to-base pose conversion used for the published mean. A yaw error at
    an offset laser also changes the inferred base position.
    """
    covariance = np.asarray(laser_covariance, dtype=float).reshape(3, 3)
    if base_to_laser is not None:
        dx, dy, dyaw = base_to_laser
        base_yaw = laser_yaw - dyaw
        c, s = np.cos(base_yaw), np.sin(base_yaw)
        jacobian = np.eye(3)
        # base_xy = laser_xy - R(base_yaw) @ [dx, dy]
        jacobian[0, 2] = s * dx + c * dy
        jacobian[1, 2] = -c * dx + s * dy
        covariance = jacobian @ covariance @ jacobian.T

    ros_covariance = np.zeros((6, 6))
    ros_covariance[np.ix_([0, 1, 5], [0, 1, 5])] = covariance
    return ros_covariance.ravel().tolist()
