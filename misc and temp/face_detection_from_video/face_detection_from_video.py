import csv
import cv2
import inspireface as isf
import os
import time
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEDIAPIPE_OBJ_PATH = os.path.join(
    SCRIPT_DIR, "../face_detection_from_frame/canonical_face_model_modified.obj"
)
RECORDING_DIR = os.path.join(
    SCRIPT_DIR,
    "../../lab_recordings/test_6_24.11_großer Test, 4 Szenarien/2026-11-24-11-46-40",
)
VIDEO_PATH = os.path.join(RECORDING_DIR, "Neon Scene Camera v1 ps1.mp4")
# one int64 timestamp (ns) per video frame, written by the Neon
TIMESTAMPS_PATH = os.path.join(RECORDING_DIR, "Neon Scene Camera v1 ps1.time")
CALIBRATION_PATH = os.path.join(RECORDING_DIR, "calibration.bin")

OUTPUT_CSV_PATH = os.path.join(SCRIPT_DIR, "face_poses.csv")

# short test clip: START_FRAME = 0 and NUMBER_OF_FRAMES = None for the whole video
START_FRAME = 0  # first faces appear around frame 600
NUMBER_OF_FRAMES = 1000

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


# read the calibration directly from the recording
# calibration.bin layout (Neon): 1 byte version, 6 bytes serial number,
# 9 float64 scene camera matrix, 8 float64 distortion coefficients
# (k1 k2 p1 p2 k3 k4 k5 k6), then the eye camera values (not needed here)
raw_bytes = np.fromfile(CALIBRATION_PATH, dtype=np.uint8)
CAMERA_MATRIX = np.frombuffer(raw_bytes[7:79].tobytes(), dtype="<f8").reshape(3, 3)
DISTORTION_COEFFS = np.frombuffer(raw_bytes[79:143].tobytes(), dtype="<f8")


# OpenCV camera frame (x right, y down, z forward) -> our camera frame C (x right, y forward, z up)
C_FROM_OPENCV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
# Orientation of a face looking straight back into the camera, expressed in C (= Rz(180°))
FACING_CAMERA = np.diag([-1.0, -1.0, 1.0])

CSV_HEADER = [
    "frame_index",
    "timestamp_ns",
    "face_index",
    # bounding box in pixels, only needed to place the text in the video
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "px",
    "py",
    "pz",
    "qw",
    "qx",
    "qy",
    "qz",
]


def main():
    face_model_points = load_landmark_vertices()
    mediapipe_3D_object_points = np.array(face_model_points[LANDMARK_INDICES[:, 1]])

    frame_timestamps = np.fromfile(TIMESTAMPS_PATH, dtype="<i8")

    video = cv2.VideoCapture(VIDEO_PATH)
    if not video.isOpened():
        raise FileNotFoundError(VIDEO_PATH)
    video.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    # how many frames will be processed (the video may end before NUMBER_OF_FRAMES)
    total_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = total_frame_count - START_FRAME
    if NUMBER_OF_FRAMES is not None:
        frames_to_process = min(NUMBER_OF_FRAMES, frames_to_process)

    # timing (seconds), CSV writing is not measured
    frame_reading_times = []  # per frame: video.read
    detection_times = []  # per frame: InspireFace face_detection
    face_pose_times = []  # per face: landmarks + solvePnP + p/q

    isf.set_logging_level(isf.HF_LOG_ERROR)
    isf.launch(
        resource_path=os.path.expanduser(
            "~/.inspireface/ms/models/tunmxy--InspireFace/snapshots/master/Pikachu"
        )
    )
    session = None
    try:
        session = isf.InspireFaceSession(
            isf.HF_ENABLE_FACE_POSE,
            isf.HF_DETECT_MODE_ALWAYS_DETECT,
            max_detect_num=10,
            detect_pixel_level=320,
        )
        progress_bar = tqdm(total=frames_to_process, unit=" frame")
        with open(OUTPUT_CSV_PATH, "w", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_HEADER)

            frame_index = START_FRAME
            while (
                NUMBER_OF_FRAMES is None or frame_index < START_FRAME + NUMBER_OF_FRAMES
            ):
                frame_reading_start = time.perf_counter()
                frame_was_read, image = video.read()
                if not frame_was_read:
                    break
                frame_reading_times.append(time.perf_counter() - frame_reading_start)

                detection_start = time.perf_counter()
                faces = session.face_detection(image)
                detection_times.append(time.perf_counter() - detection_start)

                # for solvePnP, same 3D coords for all faces
                for face_index, face in enumerate(faces):
                    face_pose_start = time.perf_counter()
                    # solvePnP
                    dense_points = session.get_face_dense_landmark(face)

                    inspire_face_2D_image_points = np.array(
                        dense_points[LANDMARK_INDICES[:, 0]]
                    )
                    success, rotation_vector, translation_vector = cv2.solvePnP(
                        mediapipe_3D_object_points,
                        inspire_face_2D_image_points,
                        CAMERA_MATRIX,
                        DISTORTION_COEFFS,
                        flags=cv2.SOLVEPNP_SQPNP,
                    )
                    if not success:
                        face_pose_times.append(time.perf_counter() - face_pose_start)
                        progress_bar.write(f"frame {frame_index}: solvePnP failed")
                        continue

                    # pose in our camera frame C -> one CSV row
                    nose_tip_position, orientation_quaternion = pose_in_camera_frame(
                        rotation_vector, translation_vector
                    )
                    face_pose_times.append(time.perf_counter() - face_pose_start)

                    csv_writer.writerow(
                        [
                            frame_index,
                            frame_timestamps[frame_index],
                            face_index,
                            *face.location,
                            *nose_tip_position,
                            *orientation_quaternion,
                        ]
                    )

                frame_index += 1
                progress_bar.update(1)

        progress_bar.close()
        print(f"frames {START_FRAME}..{frame_index - 1} -> {OUTPUT_CSV_PATH}")
        print_timing_summary(frame_reading_times, detection_times, face_pose_times)

    finally:
        video.release()
        if session is not None:
            session.release()
        isf.terminate()


def print_timing_summary(frame_reading_times, detection_times, face_pose_times):
    number_of_frames = len(detection_times)
    if number_of_frames == 0:
        return
    number_of_faces = len(face_pose_times)

    reading_per_frame = sum(frame_reading_times) / number_of_frames
    detection_per_frame = sum(detection_times) / number_of_frames
    face_pose_per_face = sum(face_pose_times) / max(number_of_faces, 1)
    # frames without a face count too
    detection_and_pose_per_frame = (
        sum(detection_times) + sum(face_pose_times)
    ) / number_of_frames
    total_per_frame = reading_per_frame + detection_and_pose_per_frame

    print("\ntiming (without CSV writing):")
    print("---")
    print(
        f" reading frame (video.read):     {1000 * reading_per_frame:6.1f} ms per frame"
    )
    print(
        f" InspireFace detection:          {1000 * detection_per_frame:6.1f} ms per frame"
    )
    print(
        f" landmarks + solvePnP + p/q:     {1000 * face_pose_per_face:6.1f} ms per face"
    )
    print("---")
    print(
        f" -> reading frames included:     {1000 * total_per_frame:6.1f} ms per frame"
        f"   ({1 / total_per_frame:.0f} fps possible)"
    )
    print(
        f" -> detection + pose only:       {1000 * detection_and_pose_per_frame:6.1f} ms per frame"
        f"   ({1 / detection_and_pose_per_frame:.0f} fps possible)"
    )


def pose_in_camera_frame(rotation_vector, translation_vector):
    # same conversion as in draw_solvePnP_info
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    rotation_camera_from_face = C_FROM_OPENCV @ rotation_matrix
    nose_tip_position = C_FROM_OPENCV @ translation_vector.ravel()  # metres
    # scalar first (qw, qx, qy, qz), like in the ESEKF
    orientation_quaternion = Rotation.from_matrix(rotation_camera_from_face).as_quat(
        scalar_first=True
    )
    return nose_tip_position, orientation_quaternion


def load_landmark_vertices() -> np.ndarray:
    mediapipe_vertices = []
    with open(MEDIAPIPE_OBJ_PATH) as obj_file:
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


if __name__ == "__main__":
    main()
