"""
Draws the filter output of one recording (filter_history_30hz*.csv, written by run_filter.py)
onto its scene video, saved next to the CSV:

out/intermediate tests/<recording name>/filter_history_30hz_<length>s.csv
    -> out/intermediate tests/<recording name>/filter_poses_<length>s.mp4

Every speaker of the filter history, tentative ones included:
    confirmed   point on its nose (p_s), body axes and id, in the color of its id
    tentative   only a gray ring and its id
Top left: "IMU" with the elapsed time, or "(calibration)" for frames before the filter started.
The video starts at frame 0 and ends with the last frame the filter processed.

Speaker pose relative to the camera, exactly the face measurement model of the filter
(speaker_kinematics_sym.py, p_h_s and q_h_s), in two steps (draw_single_pose_on_video_frame.py):
    global -> IMU frame:     p_local = R(q)^T (p_s - p),        q_local = q^* ⊗ q_s
    IMU -> camera frame:     p_c = R(Δq)^T (p_local - Δp),      q_c = Δq^* ⊗ q_local
with the IMU pose (p, q) of the same frame and Δp = IMU_CAM_TRANSLATION, Δq = IMU_CAM_ROTATION.
Speakers behind the camera or outside the field of view are left out.

For all recordings of one version at once see
scripts/evaluation/visualization/draw_filter_results_of_version_in_video.py
The original video and the CSV are only read.
"""

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.definitions.filter_defs import get_def
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)
from modules.visualization.draw_single_pose_on_video_frame import (
    draw_single_pose_on_video_frame,
    is_in_field_of_view,
    transform_pose_from_global_to_imu_frame,
    transform_pose_from_imu_to_camera_frame,
)

# filter_history_30hz.csv -> filter_history_30hz*.csv, also finds the sections like filter_history_30hz_120s.csv
FILTER_HISTORY_FILE_PATTERN = FILTER_HISTORY_FILE_NAME.replace(".csv", "*.csv")
OUTPUT_VIDEO_STEM = "filter_poses"

# speaker rows use the same columns as the imu row (p, v, q)
POSITION_COLUMNS = get_def("imu position")["dims"]
ORIENTATION_COLUMNS = get_def("imu orientation")["dims"]
IMU_STATE_PART = "imu"
CONFIRMED_SPEAKER_STATE_PART = "speaker"

# RGB, one color per speaker id (id modulo number of colors)
SPEAKER_COLORS = (
    (255, 165, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
    (255, 192, 203),
    (165, 42, 42),
)
TENTATIVE_COLOR = (180, 180, 180)
TEXT_COLOR = (255, 255, 255)
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TENTATIVE_RING_RADIUS_PIXELS = 9


def main():
    # only recordings in out/intermediate tests/ that already have a filter history, then one of their CSVs
    output_recording_dirs = find_recording_dirs(
        INTERMEDIATE_TESTS_DIR, FILTER_HISTORY_FILE_PATTERN
    )
    selected_output_dir = prompt_recording_selection(output_recording_dirs)
    filter_history_files = sorted(selected_output_dir.glob(FILTER_HISTORY_FILE_PATTERN))
    filter_history_file = prompt_file_selection(filter_history_files)

    output_video_path = selected_output_dir / filter_poses_video_name(
        filter_history_file.name
    )
    draw_filter_video(
        RECORDINGS_DIR / selected_output_dir.name,  # original recording
        filter_history_file,
        output_video_path,
    )
    print(f"\n > {output_video_path}")


def filter_poses_video_name(filter_history_name):
    """filter_history_30hz_120s.csv -> filter_poses_120s.mp4, the section suffix is kept"""
    section_suffix = filter_history_name.removeprefix(
        FILTER_HISTORY_FILE_NAME.removesuffix(".csv")
    ).removesuffix(".csv")
    return f"{OUTPUT_VIDEO_STEM}{section_suffix}.mp4"


# ---------------------------------------------------------------------------
# filter history -> camera frame
# ---------------------------------------------------------------------------


def speaker_poses_per_frame(filter_history):
    """
    {frame timestamp_ns: [(speaker_id, confirmed, p_c (3,), q_c (4,)), ...]},
    every speaker row of the filter history in the camera frame, formulas see module docstring
    """
    imu_rows = filter_history[filter_history["state_part"] == IMU_STATE_PART].set_index(
        "timestamp_ns"
    )
    speaker_rows = filter_history[filter_history["state_part"] != IMU_STATE_PART]

    poses_per_frame = {}
    for timestamp, speaker_id, state_part, p_s, q_s in zip(
        speaker_rows["timestamp_ns"].to_numpy(),
        speaker_rows["speaker_id"].to_numpy(),
        speaker_rows["state_part"].to_numpy(),
        speaker_rows[POSITION_COLUMNS].to_numpy(dtype=float),
        speaker_rows[ORIENTATION_COLUMNS].to_numpy(dtype=float),
    ):
        imu_row = imu_rows.loc[timestamp]
        p_local, q_local = transform_pose_from_global_to_imu_frame(
            p_s,
            q_s,
            imu_row[POSITION_COLUMNS].to_numpy(dtype=float),
            imu_row[ORIENTATION_COLUMNS].to_numpy(dtype=float),
        )
        p_c, q_c = transform_pose_from_imu_to_camera_frame(p_local, q_local)
        poses_per_frame.setdefault(int(timestamp), []).append(
            (int(speaker_id), state_part == CONFIRMED_SPEAKER_STATE_PART, p_c, q_c)
        )
    return poses_per_frame


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------


def project_point(p_c):
    """point in the camera frame -> pixel (x, y)"""
    pixel, _ = cv2.projectPoints(
        p_c.reshape(1, 3),
        np.zeros(3),
        np.zeros(3),
        NEON_CAMERA_MATRIX,
        NEON_DISTORTION_COEFFICIENTS,
    )
    return tuple(int(value) for value in np.round(pixel.reshape(2)))


def draw_label(image, text, position, color, scale=0.8, thickness=2):
    """text with a black outline, readable on bright and dark backgrounds, color RGB"""
    color_bgr = tuple(int(c) for c in color[::-1])  # OpenCV draws in BGR
    cv2.putText(
        image, text, position, TEXT_FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(image, text, position, TEXT_FONT, scale, color_bgr, thickness, cv2.LINE_AA)


def draw_speaker(image, speaker_id, confirmed, p_c, q_c):
    """confirmed: point, axes and id, tentative: gray ring and id, nothing outside the field of view"""
    if np.isnan(p_c).any() or not is_in_field_of_view(p_c):
        return
    x, y = project_point(p_c)
    if confirmed:
        color = SPEAKER_COLORS[speaker_id % len(SPEAKER_COLORS)]
        draw_single_pose_on_video_frame(image, p_c, q_c, color=color)
    else:
        color = TENTATIVE_COLOR
        color_bgr = tuple(int(c) for c in color[::-1])
        cv2.circle(image, (x, y), TENTATIVE_RING_RADIUS_PIXELS, color_bgr, 2)
    draw_label(image, str(speaker_id), (x + 12, y - 12), color)


# ---------------------------------------------------------------------------
# whole video
# ---------------------------------------------------------------------------


def draw_filter_video(recording_dir, filter_history_file, output_video_path):
    """
    draws the filter history of one recording onto its scene video, the video starts at frame 0
    and ends with the last frame the filter processed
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
    poses_per_frame = speaker_poses_per_frame(filter_history)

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

    progress_bar = tqdm(total=frames_to_process, unit=" frame", desc=recording_dir.name)
    try:
        for frame_index in range(frames_to_process):
            frame_was_read, image = video.read()
            if not frame_was_read:
                break
            timestamp = int(frame_timestamps[frame_index])

            if timestamp in elapsed_time_by_frame.index:
                draw_label(
                    image,
                    f"IMU  {elapsed_time_by_frame[timestamp]:6.2f} s",
                    (20, 40),
                    TEXT_COLOR,
                )
                for speaker_id, confirmed, p_c, q_c in poses_per_frame.get(timestamp, []):
                    draw_speaker(image, speaker_id, confirmed, p_c, q_c)
            else:
                draw_label(image, "IMU  (calibration)", (20, 40), TEXT_COLOR)

            output_video.write(image)
            progress_bar.update(1)
    finally:
        progress_bar.close()
        video.release()
        output_video.release()


if __name__ == "__main__":
    main()
