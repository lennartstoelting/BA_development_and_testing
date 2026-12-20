"""
Helper functions for the evaluation scripts (scripts/evaluation/metrics_evaluation/):
time matching between filter results and ground truth, position and orientation errors.
Errors are always pred - gt.
"""

import numpy as np

from modules.definitions.helper_funcs import R, left_quat_matrix, quat_inv

# ---------------------------------------------------------------------------
# time matching
# ---------------------------------------------------------------------------


def nearest_samples(gt_timestamps, pred_timestamps):
    """for every pred timestamp the index of the gt sample before or after it, whichever is closer"""
    after = np.clip(
        np.searchsorted(gt_timestamps, pred_timestamps), 1, len(gt_timestamps) - 1
    )
    before = after - 1
    before_is_closer = (pred_timestamps - gt_timestamps[before]) <= (
        gt_timestamps[after] - pred_timestamps
    )
    return np.where(before_is_closer, before, after)


# ---------------------------------------------------------------------------
# position
# ---------------------------------------------------------------------------


def position_error(p_pred, p_gt):
    """
    e = p_pred - p_gt (x, y, z) and its length ||e||,
    one point (3,) or many (N x 3), NaN in p_gt stays NaN
    """
    error = np.asarray(p_pred) - np.asarray(p_gt)
    return error, np.linalg.norm(error, axis=-1)


# ---------------------------------------------------------------------------
# orientation
# ---------------------------------------------------------------------------


def euler_zxy(q):
    """
    yaw, pitch, roll [rad] of one quaternion (4,) -> (3,) or many (N x 4) -> (N x 3), w x y z,
    with R = R_z(yaw) R_x(pitch) R_y(roll), base axes (x right, y forward, z up):
        yaw   = atan2(2(q_w q_z - q_x q_y), 1 - 2(q_x^2 + q_z^2))    azimuth of the viewing direction (y)
        pitch = arcsin(2(q_w q_x + q_y q_z))                         elevation of the viewing direction
        roll  = atan2(2(q_w q_y - q_x q_z), 1 - 2(q_x^2 + q_y^2))    tilt about the viewing direction
    """
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = np.arctan2(2 * (qw * qz - qx * qy), 1 - 2 * (qx**2 + qz**2))
    pitch = np.arcsin(np.clip(2 * (qw * qx + qy * qz), -1, 1))
    roll = np.arctan2(2 * (qw * qy - qx * qz), 1 - 2 * (qx**2 + qy**2))
    return np.stack([yaw, pitch, roll], axis=-1)


def wrap_angle(angle):
    """[rad] -> [-pi, pi)"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation_angle_between(q_gt, q_pred):
    """
    Δq = q_gt^* ⊗ q_pred,   α = 2 atan2(||Δq_vec||, |Δq_w|) ∈ [0, π]   [rad],
    one pair (4,) -> scalar or many (N x 4) -> (N,),
    transposed to (4 x N), so that the helper_funcs quaternion functions get the components as rows
    """
    q_gt, q_pred = np.asarray(q_gt).T, np.asarray(q_pred).T
    # left_quat_matrix of (4 x N) is (4 x 4 x N), one matrix per pair
    delta_q = np.einsum("ij...,j...->i...", left_quat_matrix(quat_inv(q_gt)), q_pred)
    return 2 * np.arctan2(np.linalg.norm(delta_q[1:], axis=0), np.abs(delta_q[0]))


def orientation_error(q_pred, q_gt):
    """
    one quaternion pair (4,) or many (N x 4), w x y z:
    yaw, pitch, roll error [rad] (difference of the absolute Euler angles, wrapped to [-π, π))
    and the total rotation angle α [rad]
    """
    euler_error = wrap_angle(euler_zxy(q_pred) - euler_zxy(q_gt))
    return euler_error, rotation_angle_between(q_gt, q_pred)


# ---------------------------------------------------------------------------
# direction from the IMU (azimuth, elevation)
# ---------------------------------------------------------------------------


def azimuth_elevation(p, p_imu, q_imu):
    """
    direction of p seen from the IMU, in the IMU frame (base axes: x right, y forward, z up),
    one point (3,) or many (N x 3) with one IMU pose each:
        d         = R(q_IMU)^T (p - p_IMU)
        azimuth   = atan2(d_x, d_y)                  0 forward, positive to the right   [rad]
        elevation = atan2(d_z, sqrt(d_x^2 + d_y^2))  positive up                        [rad]
    transposed to (3 x N) / (4 x N), so that R gets the components as rows
    """
    difference = (np.asarray(p) - np.asarray(p_imu)).T
    # R of (4 x N) is (3 x 3 x N), one matrix per pose, "ji" = transposed
    direction = np.einsum("ji...,j...->i...", R(np.asarray(q_imu).T), difference)
    azimuth = np.arctan2(direction[0], direction[1])
    elevation = np.arctan2(direction[2], np.hypot(direction[0], direction[1]))
    return azimuth, elevation


def direction_error(p_pred, p_imu_pred, q_imu_pred, p_gt, p_imu_gt, q_imu_gt):
    """
    azimuth and elevation error [rad] of a speaker seen from the IMU, pred - gt, each in its own IMU frame
    (pred: estimated IMU pose, gt: RB4), azimuth error wrapped to [-π, π)
    """
    azimuth_pred, elevation_pred = azimuth_elevation(p_pred, p_imu_pred, q_imu_pred)
    azimuth_gt, elevation_gt = azimuth_elevation(p_gt, p_imu_gt, q_imu_gt)
    return wrap_angle(azimuth_pred - azimuth_gt), elevation_pred - elevation_gt
