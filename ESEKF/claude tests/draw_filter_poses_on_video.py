"""
Draws the filter output (filter_history_30hz*.csv of one recording) onto the Neon scene video,
the same way draw_optitrack_poses_on_video.py draws the OptiTrack heads: every speaker as a point
on its nose (p_s) plus its body axes, labeled with its id (number only). Confirmed speakers get
point + axes + id, tentative speakers only a hollow ring + id. Top left: "IMU" with the elapsed time.

Per video frame (the CSV has one block of rows per processed video frame, same timestamp_ns
as the frame in the .time file, frames before the IMU calibration are not in the CSV and stay empty)
  speaker pose relative to the camera, exactly the face measurement model of the filter
  (speaker_kinematics_sym.py, p_h_s and q_h_s):
      p_c = R(Δq)^T ( R(q)^T (p_s - p) - Δp )
      R_c = ( R(q) R(Δq) )^T R(q_s)
  with Δp = IMU_CAM_TRANSLATION, Δq = IMU_CAM_ROTATION (IMU -> OpenCV scene camera),
  then cv2.projectPoints with the Neon intrinsics and distortion.
  Speakers behind the camera or outside the field of view are left out (is_visible of the OptiTrack script).

Saved to out/<recording name>/filter_poses<suffix>.mp4, the suffix is taken over from the CSV name
(filter_history_30hz_120s.csv -> filter_poses_120s.mp4). The original video and the CSV are only read.

Run from anywhere:
    python "ESEKF/claude tests/draw_filter_poses_on_video.py"
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # ESEKF/
sys.path.insert(0, str(Path(__file__).resolve().parent))  # ESEKF/claude tests/
from draw_optitrack_poses_on_video import is_visible
from esekf_config import (
    OUTPUT_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    IMU_CAM_ROTATION,
    IMU_CAM_TRANSLATION,
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)
from modules.visualization.draw_pose_on_video import draw_solvePnP_axes

FILTER_HISTORY_FILE_PATTERN = "filter_history_30hz*.csv"
OUTPUT_VIDEO_STEM = "filter_poses"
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
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX


def rotation_matrices(rows):
    return Rotation.from_quat(
        rows[QUATERNION_COLUMNS].to_numpy(), scalar_first=True
    ).as_matrix()


def speakers_in_camera_frame(history):
    """
    one entry per speaker row of the CSV, all frames at once:
    DataFrame with timestamp_ns, speaker_id, confirmed and the camera frame pose
    (position (3,) and camera_from_face (3, 3)), formulas see module docstring
    """
    imu_rows = history[history["state_part"] == "imu"].set_index("timestamp_ns")
    speaker_rows = history[history["state_part"] != "imu"].reset_index(drop=True)
    imu_at_speaker = imu_rows.loc[speaker_rows["timestamp_ns"]]

    world_from_imu = rotation_matrices(imu_at_speaker)  # R(q)
    imu_from_camera = Rotation.from_quat(
        IMU_CAM_ROTATION, scalar_first=True
    ).as_matrix()  # R(Δq)
    world_from_camera = world_from_imu @ imu_from_camera  # R(q) R(Δq)

    speaker_minus_imu = (
        speaker_rows[POSITION_COLUMNS].to_numpy()
        - imu_at_speaker[POSITION_COLUMNS].to_numpy()
    )
    # R(q)^T (p_s - p) - Δp
    in_imu_frame = np.einsum(
        "nji,nj->ni", world_from_imu, speaker_minus_imu
    ) - np.asarray(IMU_CAM_TRANSLATION)
    positions = in_imu_frame @ imu_from_camera  # R(Δq)^T x, row by row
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


def project_point(position, camera_matrix, distortion_coefficients):
    pixel, _ = cv2.projectPoints(
        position.reshape(1, 3),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        distortion_coefficients,
    )
    return tuple(pixel.ravel().astype(int))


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


def main():
    recording_dirs = find_recording_dirs(OUTPUT_DIR, FILTER_HISTORY_FILE_PATTERN)
    output_dir = prompt_recording_selection(recording_dirs)
    history_path = prompt_file_selection(
        sorted(output_dir.glob(FILTER_HISTORY_FILE_PATTERN))
    )
    recording_dir = RECORDINGS_DIR / output_dir.name
    suffix = history_path.stem.removeprefix("filter_history_30hz")
    output_video_path = output_dir / f"{OUTPUT_VIDEO_STEM}{suffix}.mp4"
    draw_filter_video(recording_dir, history_path, output_video_path)


def draw_filter_video(recording_dir, history_path, output_video_path):
    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    history = pd.read_csv(history_path)

    elapsed_time_by_frame = history.groupby("timestamp_ns")["elapsed_time"].first()
    unknown_timestamps = np.setdiff1d(elapsed_time_by_frame.index, frame_timestamps)
    if unknown_timestamps.size:
        raise ValueError(
            f"{unknown_timestamps.size} CSV timestamps are not video frame timestamps"
        )
    speakers_by_frame = dict(
        tuple(speakers_in_camera_frame(history).groupby("timestamp_ns"))
    )

    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    # video ends with the last frame the filter processed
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

    try:
        progress_bar = tqdm(total=frames_to_process, unit=" frame")
        frame_index = 0
        while frame_index < frames_to_process:
            frame_was_read, image = video.read()
            if not frame_was_read:
                break
            timestamp = frame_timestamps[frame_index]

            if timestamp in elapsed_time_by_frame.index:
                draw_label(
                    image,
                    f"IMU  {elapsed_time_by_frame[timestamp]:6.2f} s",
                    (20, 40),
                    (255, 255, 255),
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
                draw_label(image, "IMU  (calibration)", (20, 40), (255, 255, 255))

            output_video.write(image)
            frame_index += 1
            progress_bar.update(1)

        progress_bar.close()
        print(f"frames 0..{frame_index - 1} -> {output_video_path}")

    finally:
        video.release()
        output_video.release()


if __name__ == "__main__":
    main()
