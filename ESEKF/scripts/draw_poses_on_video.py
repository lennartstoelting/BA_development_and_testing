"""
Draws the face poses of one face_detections*.csv (written by run_face_detection.py)
onto the Neon scene video of that recording: axes on the nose tip plus p, d and yaw/pitch/roll.
The video starts at frame 0 and ends at the last frame index in the CSV,
saved to out/intermediate tests/<recording name>/<csv name>.mp4

The original video is only read, never written.
"""

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    FACE_DETECTIONS_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
)
from modules.definitions.constants import (
    FACE_DETECTION_CONFIDENCE_THRESHOLD,
    FACING_CAMERA,
)
from modules.visualization.face_pose import load_neon_calibration, pose_in_opencv_frame
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)

# face_detections.csv -> face_detections*.csv, also finds the sections like face_detections_60s.csv
FACE_DETECTIONS_FILE_PATTERN = FACE_DETECTIONS_FILE_NAME.replace(".csv", "*.csv")


def main():
    # only recordings in out/intermediate tests/ that already have face detections, then one of their CSVs
    output_recording_dirs = find_recording_dirs(INTERMEDIATE_TESTS_DIR, FACE_DETECTIONS_FILE_PATTERN)
    selected_output_dir = prompt_recording_selection(output_recording_dirs)
    face_detection_files = sorted(selected_output_dir.glob(FACE_DETECTIONS_FILE_PATTERN))
    input_csv_path = prompt_file_selection(face_detection_files)

    recording_dir = RECORDINGS_DIR / selected_output_dir.name
    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    camera_matrix, distortion_coefficients = load_neon_calibration(
        recording_dir / CALIBRATION_FILE_NAME
    )
    output_video_path = input_csv_path.with_suffix(".mp4")

    face_detections = pd.read_csv(input_csv_path)
    poses_per_frame = group_poses_by_frame(face_detections)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    # start is always frame 0, end is the last frame with a face in the CSV
    total_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    last_frame_index = int(face_detections["frame_index"].max())
    frames_to_process = min(last_frame_index + 1, total_frame_count)

    frames_per_second = video.get(cv2.CAP_PROP_FPS)
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_video = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        frames_per_second,
        frame_size,
    )

    try:
        progress_bar = tqdm(total=frames_to_process, unit=" frame")
        frame_index = 0
        while frame_index < frames_to_process:
            frame_was_read, image = video.read()
            if not frame_was_read:
                break

            # frames without a face have no CSV row -> empty list
            for (
                face_box,
                confidence,
                nose_tip_position,
                orientation_quaternion,
            ) in poses_per_frame.get(frame_index, []):
                # back to rotation and translation vector (inverse of pose_in_camera_frame)
                rotation_vector, translation_vector = pose_in_opencv_frame(
                    nose_tip_position, orientation_quaternion
                )

                draw_solvePnP_axes(
                    image,
                    rotation_vector,
                    translation_vector,
                    camera_matrix,
                    distortion_coefficients,
                )
                draw_confidence_box(image, face_box, confidence)
                draw_solvePnP_info(
                    image, face_box, confidence, rotation_vector, translation_vector
                )

            output_video.write(image)
            frame_index += 1
            progress_bar.update(1)

        progress_bar.close()
        print(f"frames 0..{frame_index - 1} -> {output_video_path}")

    finally:
        video.release()
        output_video.release()


def group_poses_by_frame(face_detections):
    """{frame_index: [(face_box, confidence, nose_tip_position, orientation_quaternion), ...]}"""
    poses_per_frame = {}
    for row in face_detections.itertuples(index=False):
        face_box = [int(row.box_x1), int(row.box_y1), int(row.box_x2), int(row.box_y2)]
        nose_tip_position = np.array([row.px, row.py, row.pz])
        orientation_quaternion = np.array([row.qw, row.qx, row.qy, row.qz])
        poses_per_frame.setdefault(int(row.frame_index), []).append(
            (face_box, row.confidence, nose_tip_position, orientation_quaternion)
        )
    return poses_per_frame


# ---------------------------------------------------------------------------
# draw calculated poses on output video
# ---------------------------------------------------------------------------


def draw_solvePnP_axes(
    image, rotation_vector, translation_vector, camera_matrix, distortion_coefficients
):
    axis_length = 0.05  # metres
    axis_points_model = np.array(
        [
            [0, 0, 0],
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, axis_length],
        ],
        dtype=float,
    )
    # projectPoints does R·X + t, the distortion and the projection with K
    axis_points_image, _ = cv2.projectPoints(
        axis_points_model,
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion_coefficients,
    )
    axis_points_image = axis_points_image.reshape(-1, 2).astype(int).tolist()
    origin = tuple(axis_points_image[0])
    cv2.line(image, origin, tuple(axis_points_image[1]), (0, 0, 255), 3)
    cv2.line(image, origin, tuple(axis_points_image[2]), (0, 255, 0), 3)
    cv2.line(image, origin, tuple(axis_points_image[3]), (255, 0, 0), 3)


def draw_confidence_box(image, face_box, confidence, color=(0, 255, 0), thickness=3):
    """
    bounding box with an opacity relative to the detection confidence:
    the threshold (lowest possible confidence) is invisible, 1.0 is fully opaque
    """
    opacity = (confidence - FACE_DETECTION_CONFIDENCE_THRESHOLD) / (
        1 - FACE_DETECTION_CONFIDENCE_THRESHOLD
    )
    opacity = float(np.clip(opacity, 0, 1))

    # only blend the region around the box (faster than blending the whole frame),
    # boxes at the image border can reach outside the image, so clip them
    height, width = image.shape[:2]
    x1, y1, x2, y2 = face_box
    left = max(min(x1, x2) - thickness, 0)
    top = max(min(y1, y2) - thickness, 0)
    right = min(max(x1, x2) + thickness, width)
    bottom = min(max(y1, y2) + thickness, height)
    if left >= right or top >= bottom:
        return
    region = image[top:bottom, left:right]
    box_layer = region.copy()
    cv2.rectangle(box_layer, (x1 - left, y1 - top), (x2 - left, y2 - top), color, thickness)
    cv2.addWeighted(box_layer, opacity, region, 1 - opacity, 0, dst=region)


def draw_solvePnP_info(image, face_box, confidence, rotation_vector, translation_vector):
    x1, y1, x2, y2 = face_box

    # pose in the camera frame (OpenCV: x right, y down, z forward)
    rotation_camera_from_face, _ = cv2.Rodrigues(rotation_vector)
    nose_tip_position = translation_vector.ravel()  # metres
    distance = np.linalg.norm(nose_tip_position)

    # Angles relative to "looking straight into the camera":
    # relative_rotation = Rz(yaw) · Rx(pitch) · Ry(roll)
    relative_rotation = FACING_CAMERA.T @ rotation_camera_from_face
    pitch = np.degrees(np.arcsin(np.clip(relative_rotation[2, 1], -1, 1)))
    yaw = np.degrees(np.arctan2(-relative_rotation[0, 1], relative_rotation[1, 1]))
    roll = np.degrees(np.arctan2(-relative_rotation[2, 0], relative_rotation[2, 2]))

    text_lines = [
        f"p = ({nose_tip_position[0]:.2f}, {nose_tip_position[1]:.2f}, {nose_tip_position[2]:.2f}) m",
        f"d = {distance:.2f} m",
        f"yaw {yaw:.0f}  pitch {pitch:.0f}  roll {roll:.0f} deg",
        f"confidence {confidence:.2f}",
    ]
    for line_number, text in enumerate(text_lines):
        draw_boxed_text(image, text, (x1, y2 + 25 + 25 * line_number))


def draw_boxed_text(image, text, position, padding=4):
    """white text on a filled black box, readable on any background"""
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    x, y = position
    cv2.rectangle(
        image,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
    )


if __name__ == "__main__":
    main()
