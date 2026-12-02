"""
Camera calibration and face pose conversions between the OpenCV camera frame (solvePnP)
and our camera frame C. Shared by run_face_detection.py and draw_poses_on_video.py.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from modules.definitions.constants import C_FROM_OPENCV


def load_neon_calibration(calibration_path):
    """
    calibration.bin layout (Neon): 1 byte version, 6 bytes serial number,
    9 float64 scene camera matrix, 8 float64 distortion coefficients
    (k1 k2 p1 p2 k3 k4 k5 k6), then the eye camera values (not needed here)
    """
    raw_bytes = np.fromfile(calibration_path, dtype=np.uint8)
    camera_matrix = np.frombuffer(raw_bytes[7:79].tobytes(), dtype="<f8").reshape(3, 3)
    distortion_coefficients = np.frombuffer(raw_bytes[79:143].tobytes(), dtype="<f8")
    return camera_matrix, distortion_coefficients


def pose_in_camera_frame(rotation_vector, translation_vector):
    """solvePnP result (OpenCV frame) -> nose tip position [m] and quaternion in our camera frame C"""
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    rotation_camera_from_face = C_FROM_OPENCV @ rotation_matrix
    nose_tip_position = C_FROM_OPENCV @ translation_vector.ravel()  # metres
    # scalar first (qw, qx, qy, qz), like in the ESEKF
    orientation_quaternion = Rotation.from_matrix(rotation_camera_from_face).as_quat(
        scalar_first=True
    )
    return nose_tip_position, orientation_quaternion


def pose_in_opencv_frame(nose_tip_position, orientation_quaternion):
    """inverse of pose_in_camera_frame: back to rotation and translation vector for OpenCV"""
    rotation_camera_from_face = Rotation.from_quat(
        orientation_quaternion, scalar_first=True
    ).as_matrix()
    rotation_matrix = C_FROM_OPENCV.T @ rotation_camera_from_face
    rotation_vector, _ = cv2.Rodrigues(rotation_matrix)
    translation_vector = (C_FROM_OPENCV.T @ nose_tip_position).reshape(3, 1)
    return rotation_vector, translation_vector
