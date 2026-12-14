"""
Drawing poses onto the Neon scene video.

- draw_solvePnP_axes: x/y/z axes of one pose (rotation and translation vector in the camera frame)
- draw_filter_video: the filter output (filter_history_30hz*.csv) of one recording on its scene video,
  every speaker as a point on its nose (p_s) plus its body axes, labeled with its id.
  Confirmed speakers get point + axes + id, tentative speakers only a gray ring + id.
  Top left: "IMU" with the elapsed time, or "(calibration)" for frames before the filter started.

Speaker pose relative to the camera, exactly the face measurement model of the filter
(speaker_kinematics_sym.py, p_h_s and q_h_s):
    p_c = R(Δq)^T ( R(q)^T (p_s - p) - Δp )
    R_c = ( R(q) R(Δq) )^T R(q_s)
with Δp = IMU_CAM_TRANSLATION, Δq = IMU_CAM_ROTATION (IMU -> OpenCV scene camera),
then cv2.projectPoints with the Neon intrinsics and distortion.
Speakers behind the camera or outside the field of view are left out.

The original video and the CSV are only read.
"""

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    IMU_CAM_ROTATION,
    IMU_CAM_TRANSLATION,
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.definitions.helper_funcs import R

POSITION_COLUMNS = ["p_{x}", "p_{y}", "p_{z}"]
QUATERNION_COLUMNS = [
    "q_{w}",
    "q_{x}",
    "q_{y}",
    "q_{z}",
]  # Hamilton, scalar first, body -> world
# BGR, one color per speaker id (id modulo number of colors)
SPEAKER_COLORS = (
    (0, 165, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
    (203, 192, 255),
    (42, 42, 165),
)
TENTATIVE_COLOR = (180, 180, 180)
TEXT_COLOR = (255, 255, 255)
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
OUTPUT_VIDEO_STEM = "filter_poses"
AXIS_LENGTH_METERS = 0.05
MINIMUM_DEPTH_METERS = (
    0.1  # speakers closer than this (or behind the camera) are not drawn
)
HALF_FIELD_OF_VIEW_DEG = (110 / 2, 80 / 2)  # Neon scene camera, horizontal and vertical
# HALF_FIELD_OF_VIEW_DEG = (103 / 2, 77 / 2)  # old FOV, but this did cut off faces at the edges


# ---------------------------------------------------------------------------
# drawing one pose
# ---------------------------------------------------------------------------


def draw_solvePnP_axes(
    image, rotation_vector, translation_vector, camera_matrix, distortion_coefficients
):
    axis_points_model = np.array(
        [
            [0, 0, 0],
            [AXIS_LENGTH_METERS, 0, 0],
            [0, AXIS_LENGTH_METERS, 0],
            [0, 0, AXIS_LENGTH_METERS],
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


def project_point(position, camera_matrix, distortion_coefficients):
    """point in the camera frame -> pixel (x, y)"""
    pixel, _ = cv2.projectPoints(
        position.reshape(1, 3),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        distortion_coefficients,
    )
    return tuple(pixel.ravel().astype(int))


def is_visible(position, camera_matrix, distortion_coefficients, frame_size):
    """
    a speaker is drawn only if it is in front of the camera and inside the field of view:
      1. z (OpenCV forward) > MINIMUM_DEPTH_METERS
      2. angle to the optical axis below the half field of view
         (needed because the distortion model folds points far outside the image back into it)
      3. projected point inside the image
    """
    x, y, z = position
    if z < MINIMUM_DEPTH_METERS:
        return False
    if abs(x / z) > np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[0])) or abs(
        y / z
    ) > np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[1])):
        return False
    pixel_x, pixel_y = project_point(position, camera_matrix, distortion_coefficients)
    width, height = frame_size
    return 0 <= pixel_x < width and 0 <= pixel_y < height


def draw_label(image, text, position, color, scale=0.8, thickness=2):
    """text with a black outline, readable on bright and dark backgrounds"""
    cv2.putText(
        image, text, position, TEXT_FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(image, text, position, TEXT_FONT, scale, color, thickness, cv2.LINE_AA)


def draw_speaker(image, speaker, camera_matrix, distortion_coefficients):
    x, y = project_point(speaker.position, camera_matrix, distortion_coefficients)
    if speaker.confirmed:
        color = SPEAKER_COLORS[speaker.speaker_id % len(SPEAKER_COLORS)]
        rotation_vector, _ = cv2.Rodrigues(speaker.camera_from_face)
        draw_solvePnP_axes(
            image,
            rotation_vector,
            speaker.position.reshape(3, 1),
            camera_matrix,
            distortion_coefficients,
        )
        cv2.circle(image, (x, y), 7, color, -1)
    else:
        color = TENTATIVE_COLOR
        cv2.circle(image, (x, y), 9, color, 2)
    draw_label(image, str(speaker.speaker_id), (x + 12, y - 12), color)


# ---------------------------------------------------------------------------
# filter history -> camera frame
# ---------------------------------------------------------------------------


def rotation_matrices(rows):
    """one rotation matrix R(q) per row, (N, 3, 3)"""
    return np.array([R(q) for q in rows[QUATERNION_COLUMNS].to_numpy()])


def speakers_in_camera_frame(filter_history):
    """
    one entry per speaker row of the filter history, all frames at once:
    DataFrame with timestamp_ns, speaker_id, confirmed and the camera frame pose
    (position (3,) and camera_from_face (3, 3)), formulas see module docstring
    """
    imu_rows = filter_history[filter_history["state_part"] == "imu"].set_index(
        "timestamp_ns"
    )
    speaker_rows = filter_history[filter_history["state_part"] != "imu"].reset_index(
        drop=True
    )
    imu_at_speaker = imu_rows.loc[speaker_rows["timestamp_ns"]]

    world_from_imu = rotation_matrices(imu_at_speaker)  # R(q)
    imu_from_camera = R(np.array(IMU_CAM_ROTATION))  # R(Δq)
    world_from_camera = world_from_imu @ imu_from_camera  # R(q) R(Δq)

    speaker_minus_imu = (
        speaker_rows[POSITION_COLUMNS].to_numpy()
        - imu_at_speaker[POSITION_COLUMNS].to_numpy()
    )
    # R(q)^T (p_s - p) - Δp, one matrix per row
    in_imu_frame = np.einsum(
        "nji,nj->ni", world_from_imu, speaker_minus_imu
    ) - np.asarray(IMU_CAM_TRANSLATION)
    positions = in_imu_frame @ imu_from_camera  # R(Δq)^T x, row by row
    # ( R(q) R(Δq) )^T R(q_s), one matrix per row
    camera_from_face = np.einsum(
        "nji,njk->nik", world_from_camera, rotation_matrices(speaker_rows)
    )

    return pd.DataFrame(
        {
            "timestamp_ns": speaker_rows["timestamp_ns"].to_numpy(),
            "speaker_id": speaker_rows["speaker_id"].astype(int).to_numpy(),
            "confirmed": (speaker_rows["state_part"] == "speaker").to_numpy(),
            "position": list(positions),
            "camera_from_face": list(camera_from_face),
        }
    )


# ---------------------------------------------------------------------------
# whole video
# ---------------------------------------------------------------------------


def draw_filter_video(
    recording_dir, filter_history_file, output_video_path, progress_bar_position=0
):
    """
    draws the filter history of one recording onto its scene video, the video starts at frame 0
    and ends with the last frame the filter processed,
    progress_bar_position: line of the progress bar, so parallel runs do not draw over each other
    """
    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    filter_history = pd.read_csv(filter_history_file)

    elapsed_time_by_frame = filter_history.groupby("timestamp_ns")[
        "elapsed_time"
    ].first()
    unknown_timestamps = np.setdiff1d(elapsed_time_by_frame.index, frame_timestamps)
    if unknown_timestamps.size:
        raise ValueError(
            f"{unknown_timestamps.size} timestamps in {filter_history_file.name} are not video frame timestamps"
        )
    speakers_by_frame = dict(
        tuple(speakers_in_camera_frame(filter_history).groupby("timestamp_ns"))
    )

    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    frames_to_process = min(
        int(np.searchsorted(frame_timestamps, elapsed_time_by_frame.index.max())) + 1,
        int(video.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_video = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video.get(cv2.CAP_PROP_FPS),
        frame_size,
    )

    progress_bar = tqdm(
        total=frames_to_process,
        unit=" frame",
        desc=recording_dir.name,
        position=progress_bar_position,
    )
    try:
        for frame_index in range(frames_to_process):
            frame_was_read, image = video.read()
            if not frame_was_read:
                break
            timestamp = frame_timestamps[frame_index]

            if timestamp in elapsed_time_by_frame.index:
                draw_label(
                    image,
                    f"IMU  {elapsed_time_by_frame[timestamp]:6.2f} s",
                    (20, 40),
                    TEXT_COLOR,
                )
                speakers = speakers_by_frame.get(timestamp)
                for speaker in [] if speakers is None else speakers.itertuples():
                    if is_visible(
                        speaker.position,
                        NEON_CAMERA_MATRIX,
                        NEON_DISTORTION_COEFFICIENTS,
                        frame_size,
                    ):
                        draw_speaker(
                            image,
                            speaker,
                            NEON_CAMERA_MATRIX,
                            NEON_DISTORTION_COEFFICIENTS,
                        )
            else:
                draw_label(image, "IMU  (calibration)", (20, 40), TEXT_COLOR)

            output_video.write(image)
            progress_bar.update(1)
    finally:
        progress_bar.close()
        video.release()
        output_video.release()


def filter_poses_video_name(filter_history_name):
    """filter_history_30hz_120s.csv -> filter_poses_120s.mp4, the section suffix is kept"""
    section_suffix = filter_history_name.removeprefix(
        FILTER_HISTORY_FILE_NAME.removesuffix(".csv")
    ).removesuffix(".csv")
    return f"{OUTPUT_VIDEO_STEM}{section_suffix}.mp4"
