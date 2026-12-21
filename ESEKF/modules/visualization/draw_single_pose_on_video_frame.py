"""
Draws one pose into one video frame, nothing else (no file handling, no time sync, the drawing itself
converts no frames).
Next to it, as separate helpers the callers use before drawing:
transform_pose_from_global_to_imu_frame (global frame -> IMU frame, with the IMU pose of the same moment),
transform_pose_from_imu_to_camera_frame (IMU frame -> OpenCV camera frame, fixed IMU -> camera transform).

Input is a pose already in the OpenCV camera frame of the Neon scene camera (x right, y down, z forward):
    p_in_local_cam    (3,)  [m]
    q_in_local_cam  (4,)  w x y z, orientation of the body axes in the camera frame
The pose is drawn as a point at the position, the body axes x (red), y (green), z (blue) and an optional label.

cv2.projectPoints does the whole camera model for every 3D point X:
    X' = R X + t   (here R = R(q_in_local_cam), t = p_in_local_cam, X = axis end points in body axes)
    x = X'_x / X'_z, y = X'_y / X'_z        (pinhole)
    distortion of (x, y) with the distortion coefficients
    pixel = K [x_d, y_d, 1]^T              (camera matrix)

Poses behind the camera or outside the field of view are not drawn: the distortion model folds points far
outside the image back into it, so they would show up at wrong places.
"""

import cv2
import numpy as np

from modules.definitions.constants import (
    IMU_CAM_ROTATION,
    IMU_CAM_TRANSLATION,
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.definitions.helper_funcs import R, left_quat_matrix, quat_inv

AXIS_LENGTH_METERS = 0.05
POINT_RADIUS_PIXELS = 6
LINE_THICKNESS_PIXELS = 2
# default color of point and label, RGB (yellow)
POINT_COLOR = (255, 255, 0)
# BGR, OpenCV order
AXIS_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # x red, y green, z blue
MINIMUM_DEPTH_METERS = 0.1
# half of the Neon scene camera field of view (horizontal, vertical),
# a bit more than the nominal 103 x 77 deg, which cut off poses at the edges of the video
HALF_FIELD_OF_VIEW_DEG = (110 / 2, 80 / 2)

# fixed IMU -> camera transform (constants.py), Δp and Δq
DELTA_P = np.asarray(IMU_CAM_TRANSLATION, dtype=float)
DELTA_Q = np.asarray(IMU_CAM_ROTATION, dtype=float)


def transform_pose_from_global_to_imu_frame(p, q, p_imu, q_imu):
    """
    pose in the global frame -> pose in the IMU frame (IMU at the origin), with the IMU pose of the same moment,
    p_local = R(q_imu)^T (p - p_imu),  q_local = q_imu^* ⊗ q
    """
    p_local = R(np.asarray(q_imu, dtype=float)).T @ (
        np.asarray(p, dtype=float) - np.asarray(p_imu, dtype=float)
    )
    q_local = left_quat_matrix(quat_inv(np.asarray(q_imu, dtype=float))) @ np.asarray(
        q, dtype=float
    )
    return p_local, q_local


def transform_pose_from_imu_to_camera_frame(p_local, q_local):
    """
    pose in the IMU frame (IMU at the origin) -> pose in the OpenCV camera frame,
    p_cam = R(Δq)^T (p_local - Δp),  q_cam = Δq^* ⊗ q_local
    """
    p_cam = R(DELTA_Q).T @ (np.asarray(p_local, dtype=float) - DELTA_P)
    q_cam = left_quat_matrix(quat_inv(DELTA_Q)) @ np.asarray(q_local, dtype=float)
    return p_cam, q_cam


def is_in_field_of_view(p_in_local_cam):
    """in front of the camera and inside the field of view (angles to the optical axis)"""
    x, y, z = p_in_local_cam
    if z < MINIMUM_DEPTH_METERS:
        return False
    return abs(x / z) <= np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[0])) and abs(
        y / z
    ) <= np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[1]))


def draw_single_pose_on_video_frame(
    frame,
    p_in_local_cam,
    q_in_local_cam,
    label=None,
    color=POINT_COLOR,
    camera_matrix=NEON_CAMERA_MATRIX,
    distortion_coefficients=NEON_DISTORTION_COEFFICIENTS,
):
    """
    draws point, body axes and label into frame (in place) and returns frame,
    color: RGB (r, g, b) 0-255 of point and label, the axes keep their red / green / blue
    a pose with NaN (tracking gap), behind the camera or outside the field of view is not drawn
    """
    p_in_local_cam = np.asarray(p_in_local_cam, dtype=float)
    q_in_local_cam = np.asarray(q_in_local_cam, dtype=float)
    if np.isnan(p_in_local_cam).any() or np.isnan(q_in_local_cam).any():
        return frame
    if not is_in_field_of_view(p_in_local_cam):
        return frame

    # origin and the three axis end points in body axes, projected with the pose as R, t
    points_body = np.vstack([np.zeros(3), AXIS_LENGTH_METERS * np.eye(3)])
    rotation_vector, _ = cv2.Rodrigues(R(q_in_local_cam))
    pixels, _ = cv2.projectPoints(
        points_body,
        rotation_vector,
        p_in_local_cam,
        camera_matrix,
        distortion_coefficients,
    )
    origin, *axis_ends = [
        tuple(pixel) for pixel in np.round(pixels.reshape(-1, 2)).astype(int)
    ]

    for axis_end, axis_color in zip(axis_ends, AXIS_COLORS):
        cv2.line(frame, origin, axis_end, axis_color, LINE_THICKNESS_PIXELS)
    color_bgr = tuple(int(c) for c in color[::-1])  # OpenCV draws in BGR
    cv2.circle(frame, origin, POINT_RADIUS_PIXELS, color_bgr, -1)
    if label is not None:
        cv2.putText(
            frame,
            str(label),
            (origin[0] + 10, origin[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color_bgr,
            2,
        )
    return frame
