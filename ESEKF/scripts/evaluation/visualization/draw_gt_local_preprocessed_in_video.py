"""
Draws the preprocessed local ground truth (gt_local.csv, every sample in the IMU frame) of every recording
into its Neon scene video, no prompts.

    out/preprocessed_gt/<recording name>/gt_local.csv  +  lab recording scene video
        -> out/preprocessed_gt/<recording name>/gt_local.mp4

Per video frame
  1. time: nearest OptiTrack sample to the frame timestamp (Neon clock -> OptiTrack time with the
     clock offset of the recording, time_in_optitrack in modules/evaluation/optitrack_to_neon_clock_sync.py)
  2. heads RB1-3 from the IMU frame into the OpenCV camera frame, with the fixed IMU -> camera transform
     Δp = IMU_CAM_TRANSLATION, Δq = IMU_CAM_ROTATION (102 deg):
         p_cam = R(Δq)^T (p_local - Δp)
         q_cam = Δq^* ⊗ q_local
  3. draw_single_pose_on_video_frame (point, body axes, label)

The scene video and gt_local.csv are only read.

Run from ESEKF/:
    python scripts/evaluation/visualization/draw_gt_local_preprocessed_in_video.py
"""

import cv2
import numpy as np
from tqdm import tqdm

from esekf_config import (
    GT_LOCAL_FILE_NAME,
    PREPROCESSED_GROUND_TRUTH_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import IMU_CAM_ROTATION, IMU_CAM_TRANSLATION
from modules.definitions.helper_funcs import R, left_quat_matrix, quat_inv
from modules.evaluation.optitrack_to_neon_clock_sync import time_in_optitrack
from modules.evaluation.extract_optitrack_data_ignoring_header_info import (
    MOTIVE_HEADER_ROWS,
    column_values,
    read_motive_file,
    rigid_body_columns,
)
from modules.visualization.draw_single_pose_on_video_frame import (
    draw_single_pose_on_video_frame,
)

OUTPUT_VIDEO_FILE_NAME = "gt_local.mp4"
# heads only, RB4 is the IMU itself (origin of the local frame)
HEAD_COLORS = {  # RGB
    "Rigid Body 001": (255, 60, 60),
    "Rigid Body 002": (60, 255, 60),
    "Rigid Body 003": (60, 140, 255),
}

DELTA_P = np.asarray(IMU_CAM_TRANSLATION, dtype=float)
DELTA_Q = np.asarray(IMU_CAM_ROTATION, dtype=float)


def imu_to_camera(p_local, q_local):
    """p_cam = R(Δq)^T (p_local - Δp),  q_cam = Δq^* ⊗ q_local"""
    p_cam = R(DELTA_Q).T @ (p_local - DELTA_P)
    q_cam = left_quat_matrix(quat_inv(DELTA_Q)) @ q_local
    return p_cam, q_cam


def read_gt_local(gt_local_file):
    """header, OptiTrack time [s] (N,), {head name: (positions (N, 3), quaternions w x y z (N, 4))}"""
    rows = read_motive_file(gt_local_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    time = column_values(data_rows, [header[7].index("Time (Seconds)")])[:, 0]
    columns = rigid_body_columns(header)
    heads = {}
    for name in HEAD_COLORS:
        quaternion_columns, position_columns = columns[name]
        heads[name] = (
            column_values(data_rows, position_columns),
            column_values(data_rows, quaternion_columns),
        )
    return header, time, heads


def draw_recording(recording_name):
    gt_dir = PREPROCESSED_GROUND_TRUTH_DIR / recording_name
    recording_dir = RECORDINGS_DIR / recording_name
    print(f"\n{recording_name}\n  reading {GT_LOCAL_FILE_NAME}")
    header, optitrack_time, heads = read_gt_local(gt_dir / GT_LOCAL_FILE_NAME)

    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    video = cv2.VideoCapture(str(recording_dir / SCENE_VIDEO_FILE_NAME))
    frame_count = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_timestamps))
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_path = gt_dir / OUTPUT_VIDEO_FILE_NAME
    output = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video.get(cv2.CAP_PROP_FPS),
        frame_size,
    )

    # 1. nearest OptiTrack sample for every video frame, frames outside the take get no sample
    query_times = time_in_optitrack(header, frame_timestamps[:frame_count], recording_name)
    nearest = np.clip(np.searchsorted(optitrack_time, query_times), 1, len(optitrack_time) - 1)
    nearest -= (query_times - optitrack_time[nearest - 1]) < (optitrack_time[nearest] - query_times)
    in_take = (query_times >= optitrack_time[0]) & (query_times <= optitrack_time[-1])

    try:
        for frame_index in tqdm(range(frame_count), unit=" frame"):
            frame_was_read, frame = video.read()
            if not frame_was_read:
                break
            if in_take[frame_index]:
                sample = nearest[frame_index]
                for name, (positions, quaternions) in heads.items():
                    # 2. IMU frame -> camera frame
                    p_cam, q_cam = imu_to_camera(positions[sample], quaternions[sample])
                    # 3. draw (NaN, behind the camera or outside the field of view: nothing)
                    draw_single_pose_on_video_frame(
                        frame, p_cam, q_cam, label=f"RB{name[-1]}", color=HEAD_COLORS[name]
                    )
            output.write(frame)
    finally:
        video.release()
        output.release()
    print(f"  saved {output_path}")


def draw_gt_local_in_videos():
    """all recordings in out/preprocessed_gt that have a gt_local.csv, no prompts"""
    for gt_local_file in sorted(PREPROCESSED_GROUND_TRUTH_DIR.glob(f"*/{GT_LOCAL_FILE_NAME}")):
        draw_recording(gt_local_file.parent.name)


def main():
    draw_gt_local_in_videos()


if __name__ == "__main__":
    main()
