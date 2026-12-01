import csv
import cv2
import os
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# same video, calibration, frame range and CSV as the detection script
from face_detection_from_video import (
    SCRIPT_DIR,
    VIDEO_PATH,
    OUTPUT_CSV_PATH,
    START_FRAME,
    NUMBER_OF_FRAMES,
    CAMERA_MATRIX,
    DISTORTION_COEFFS,
    C_FROM_OPENCV,
    FACING_CAMERA,
)

INPUT_CSV_PATH = OUTPUT_CSV_PATH
OUTPUT_VIDEO_PATH = os.path.join(SCRIPT_DIR, "detected.mp4")


def main():
    poses_per_frame = read_poses_from_csv()

    video = cv2.VideoCapture(VIDEO_PATH)
    if not video.isOpened():
        raise FileNotFoundError(VIDEO_PATH)
    video.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    # how many frames will be processed (the video may end before NUMBER_OF_FRAMES)
    total_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = total_frame_count - START_FRAME
    if NUMBER_OF_FRAMES is not None:
        frames_to_process = min(NUMBER_OF_FRAMES, frames_to_process)
    progress_bar = tqdm(total=frames_to_process, unit=" frame")
    frames_per_second = video.get(cv2.CAP_PROP_FPS)
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_video = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        frames_per_second,
        frame_size,
    )

    try:
        frame_index = START_FRAME
        while NUMBER_OF_FRAMES is None or frame_index < START_FRAME + NUMBER_OF_FRAMES:
            frame_was_read, image = video.read()
            if not frame_was_read:
                break

            # frames without a face have no CSV row -> empty list
            for face_box, nose_tip_position, orientation_quaternion in poses_per_frame.get(
                frame_index, []
            ):
                # back from our camera frame C to OpenCV (inverse of pose_in_camera_frame)
                rotation_vector, translation_vector = pose_in_opencv_frame(
                    nose_tip_position, orientation_quaternion
                )

                # output/drawings
                draw_solvePnP_axes(image, rotation_vector, translation_vector)
                draw_solvePnP_info(image, face_box, rotation_vector, translation_vector)

            output_video.write(image)
            frame_index += 1
            progress_bar.update(1)

        progress_bar.close()
        print(f"frames {START_FRAME}..{frame_index - 1} -> {OUTPUT_VIDEO_PATH}")

    finally:
        video.release()
        output_video.release()


def read_poses_from_csv():
    # {frame_index: [(face_box, nose_tip_position, orientation_quaternion), ...]}
    poses_per_frame = {}
    with open(INPUT_CSV_PATH, newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            face_box = [int(row[key]) for key in ("box_x1", "box_y1", "box_x2", "box_y2")]
            nose_tip_position = np.array([float(row[key]) for key in ("px", "py", "pz")])
            orientation_quaternion = np.array(
                [float(row[key]) for key in ("qw", "qx", "qy", "qz")]
            )
            poses_per_frame.setdefault(int(row["frame_index"]), []).append(
                (face_box, nose_tip_position, orientation_quaternion)
            )
    return poses_per_frame


def pose_in_opencv_frame(nose_tip_position, orientation_quaternion):
    rotation_camera_from_face = Rotation.from_quat(
        orientation_quaternion, scalar_first=True
    ).as_matrix()
    rotation_matrix = C_FROM_OPENCV.T @ rotation_camera_from_face
    rotation_vector, _ = cv2.Rodrigues(rotation_matrix)
    translation_vector = (C_FROM_OPENCV.T @ nose_tip_position).reshape(3, 1)
    return rotation_vector, translation_vector


# ---------------------------------------------------------------------------
# draw calculated poses on output video (copied from face_detection_from_frame.py)
# ---------------------------------------------------------------------------


def draw_solvePnP_axes(image, rotation_vector, translation_vector):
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
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    axis_points_image = axis_points_image.reshape(-1, 2).astype(int).tolist()
    origin = tuple(axis_points_image[0])
    cv2.line(image, origin, tuple(axis_points_image[1]), (0, 0, 255), 3)
    cv2.line(image, origin, tuple(axis_points_image[2]), (0, 255, 0), 3)
    cv2.line(image, origin, tuple(axis_points_image[3]), (255, 0, 0), 3)


# only change: face_box from the CSV instead of the InspireFace face object
def draw_solvePnP_info(image, face_box, rotation_vector, translation_vector):
    x1, y1, x2, y2 = face_box

    # Pose in our camera frame C
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    rotation_camera_from_face = C_FROM_OPENCV @ rotation_matrix
    nose_tip_position = C_FROM_OPENCV @ translation_vector.ravel()  # metres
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
    ]
    for line_number, text in enumerate(text_lines):
        cv2.putText(
            image,
            text,
            (x1, y2 + 25 + 25 * line_number),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )


if __name__ == "__main__":
    main()
