"""
Face detection on one Neon scene camera frame: InspireFace (dense landmarks) + solvePnP
against the MediaPipe canonical face model -> position p and orientation q of every face
in the camera frame (OpenCV: x right, y down, z forward).
Used by run_face_detection.py (whole video -> CSV) and run_filter.py (frame by frame).
"""

import time
from dataclasses import dataclass

import cv2
import inspireface as isf
import numpy as np

from esekf_config import FACE_MODEL_FILE, INSPIREFACE_MODEL_DIR
from modules.definitions.constants import (
    FACE_DETECTION_CONFIDENCE_THRESHOLD,
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.definitions.helper_funcs import quat_from_axis_angle

# [InspireFace index (2D image), MediaPipe index (3D model)]
LANDMARK_INDICES = np.array(
    [
        [100, 4],  # nose_tip
        [101, 168],  # nose_bridge
        [51, 33],  # right_eye_outer
        [59, 263],  # left_eye_outer
        [33, 46],  # right_eyebrow_outer
        [42, 276],  # left_eyebrow_outer
        [32, 234],  # right_jaw_top
        [0, 454],  # left_jaw_top
        [16, 152],  # chin
    ]
)


@dataclass
class Face:
    face_index: int  # index in the InspireFace detection list of this frame
    box: list  # x1, y1, x2, y2 in pixels
    confidence: float  # InspireFace detection confidence
    position: np.ndarray  # nose tip [m], camera frame
    orientation: np.ndarray  # quaternion (qw, qx, qy, qz), camera frame

    def measurement_vector(self):
        """[position; orientation] = y_face, same layout as h_face in filter_defs"""
        return np.concatenate([self.position, self.orientation])


class FaceDetector:
    def __init__(self):
        # for solvePnP, same 3D coords for all faces
        face_model_points = load_landmark_vertices()
        self.mediapipe_3D_object_points = np.array(
            face_model_points[LANDMARK_INDICES[:, 1]]
        )

        isf.set_logging_level(isf.HF_LOG_ERROR)
        isf.launch(resource_path=str(INSPIREFACE_MODEL_DIR))
        try:
            self.session = isf.InspireFaceSession(
                isf.HF_ENABLE_FACE_POSE,
                isf.HF_DETECT_MODE_ALWAYS_DETECT,
                max_detect_num=10,
                detect_pixel_level=320,
            )
            self.session.set_detection_confidence_threshold(
                FACE_DETECTION_CONFIDENCE_THRESHOLD
            )
        except Exception:
            isf.terminate()
            raise

        # timing of the last detect call (seconds), for run_face_detection's summary
        self.last_detection_time = None  # InspireFace face_detection
        self.last_face_pose_times = []  # per face: landmarks + solvePnP + p/q
        self.last_failed_face_indices = []  # faces where solvePnP failed

    def detect(self, image):
        """one frame -> list of Face, faces where solvePnP fails are left out"""
        detection_start = time.perf_counter()
        inspire_faces = self.session.face_detection(image)
        self.last_detection_time = time.perf_counter() - detection_start
        self.last_face_pose_times = []
        self.last_failed_face_indices = []

        faces = []
        for face_index, face in enumerate(inspire_faces):
            face_pose_start = time.perf_counter()
            dense_points = self.session.get_face_dense_landmark(face)
            detected_face = face_from_dense_landmarks(
                dense_points,
                face_index,
                list(face.location),
                face.detection_confidence,
                self.mediapipe_3D_object_points,
            )
            self.last_face_pose_times.append(time.perf_counter() - face_pose_start)
            if detected_face is None:
                self.last_failed_face_indices.append(face_index)
                continue
            faces.append(detected_face)
        return faces

    def close(self):
        self.session.release()
        isf.terminate()

    # "with FaceDetector(...) as detector:" calls close at the end, also after an error
    def __enter__(self):
        return self

    def __exit__(self, *exception_info):
        self.close()


# ---------------------------------------------------------------------------
# landmarks -> pose (solvePnP)
# ---------------------------------------------------------------------------


def face_from_dense_landmarks(
    dense_points, face_index, box, confidence, mediapipe_3D_object_points
):
    """
    InspireFace dense landmarks of one face -> Face (solvePnP), None if solvePnP fails,
    used by FaceDetector.detect() and by the run with cached face detections
    (modules/evaluation/run_filter_on_recording_using_cached_face_detections.py)
    """
    inspire_face_2D_image_points = np.array(dense_points[LANDMARK_INDICES[:, 0]])
    success, rotation_vector, translation_vector = cv2.solvePnP(
        mediapipe_3D_object_points,
        inspire_face_2D_image_points,
        NEON_CAMERA_MATRIX,
        NEON_DISTORTION_COEFFICIENTS,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not success:
        return None

    # pose in the camera frame (OpenCV)
    # solvePnP returns (3, 1) columns -> (3,)
    nose_tip_position = translation_vector.reshape(3)
    # rotation_vector is a Rodrigues vector (axis-angle notation)
    orientation_quaternion = quat_from_axis_angle(
        rotation_vector.reshape(3), small_angle=False
    )
    return Face(
        face_index=face_index,
        box=box,
        confidence=confidence,
        position=nose_tip_position,
        orientation=orientation_quaternion,
    )


# ---------------------------------------------------------------------------
# loading the face model
# ---------------------------------------------------------------------------


def load_landmark_vertices() -> np.ndarray:
    mediapipe_vertices = []
    with open(FACE_MODEL_FILE) as obj_file:
        for line in obj_file:
            # example of one vertex line: v 3.208229 3.223926 4.115822
            if not line.startswith("v "):
                continue
            coords = [float(value) for value in line.split()[1:4]]
            mediapipe_vertices.append(coords)
    mediapipe_vertices = np.array(mediapipe_vertices)

    # MediaPipe canonical face model (468 points): x = face's left, y = up, z = forward, unit is cm
    # My application: x = face's right, y = forward, z = up, unit is m)
    # also move all points over so (0,0,0) is on the nose tip
    nose_tip = mediapipe_vertices[LANDMARK_INDICES[0][1]]
    face_model_points = 0.01 * np.column_stack(
        [
            -(mediapipe_vertices[:, 0] - nose_tip[0]),
            mediapipe_vertices[:, 2] - nose_tip[2],
            mediapipe_vertices[:, 1] - nose_tip[1],
        ]
    )
    return face_model_points
