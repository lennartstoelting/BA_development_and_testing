"""
Draws the filter results of one version (prompted) into the Neon scene video of every recording of that
version, all recordings at once (one process per recording), only run when the results should be looked at.

    out/version results/<version>/<recording name>/read_only_data/pred_local_30hz.csv  +  lab recording scene video
        -> out/version results/<version>/<recording name>/visualization/filter_results_drawn_in_video.mp4

pred_local_30hz.csv (postprocess_filter_results.py) has one block per processed video frame, with the
timestamp of that frame: one imu row (IMU at the origin) and one row per confirmed speaker, already in the
IMU frame of that video frame. So no time sync is needed, the frame timestamp picks the block.

Per video frame
  1. the speaker rows of the block with the timestamp of the frame
     (frames without a block, e.g. during the calibration, stay as they are)
  2. every speaker from the IMU frame into the OpenCV camera frame (transform_pose_from_imu_to_camera_frame):
         p_cam = R(Δq)^T (p_local - Δp)
         q_cam = Δq^* ⊗ q_local
  3. draw_single_pose_on_video_frame (point, body axes, label "ID <speaker id>", one color per speaker id)

The poses are drawn as the filter put them out, nothing is corrected or filtered here.
The scene video and pred_local_30hz.csv are only read.

Run from ESEKF/:
    python scripts/evaluation/visualization/draw_filter_results_of_version_in_video.py
"""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

from esekf_config import (
    PRED_LOCAL_FILE_NAME,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.evaluation.find_and_read_filter_runs_of_version import (
    CONFIRMED_SPEAKER_STATE_PART,
    data_file,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)
from modules.visualization.draw_single_pose_on_video_frame import (
    draw_single_pose_on_video_frame,
    transform_pose_from_imu_to_camera_frame,
)

VISUALIZATION_DIR_NAME = "visualization"
OUTPUT_VIDEO_FILE_NAME = "filter_results_drawn_in_video.mp4"

# speaker rows use the same columns as the imu row (p, v, q)
POSITION_COLUMNS = get_def("imu position")["dims"]
ORIENTATION_COLUMNS = get_def("imu orientation")["dims"]

# RGB, speaker id i gets SPEAKER_COLORS[i % len(SPEAKER_COLORS)], so every id keeps its color
SPEAKER_COLORS = [
    (255, 255, 0),  # yellow
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (255, 128, 0),  # orange
    (255, 255, 255),  # white
    (160, 80, 255),  # purple
    (128, 255, 128),  # light green
    (255, 128, 160),  # pink
]


def read_speaker_poses_per_frame(pred_local_file):
    """{frame timestamp_ns: [(speaker_id, p_local (3,), q_local (4,)), ...]}, confirmed speakers only"""
    pred_local = read_filter_history(pred_local_file)
    speaker_rows = pred_local[pred_local["state_part"] == CONFIRMED_SPEAKER_STATE_PART]
    timestamps = speaker_rows["timestamp_ns"].to_numpy()
    speaker_ids = speaker_rows["speaker_id"].to_numpy()
    positions = speaker_rows[POSITION_COLUMNS].to_numpy(dtype=float)
    quaternions = speaker_rows[ORIENTATION_COLUMNS].to_numpy(dtype=float)

    poses_per_frame = {}
    for timestamp, speaker_id, position, quaternion in zip(
        timestamps, speaker_ids, positions, quaternions
    ):
        poses_per_frame.setdefault(int(timestamp), []).append(
            (int(speaker_id), position, quaternion)
        )
    return poses_per_frame


def draw_recording(version_recording_dir, progress_bar_position=0):
    """
    filter results of one recording of the version -> visualization/filter_results_drawn_in_video.mp4,
    progress_bar_position: line of the progress bar, so parallel runs do not draw over each other
    """
    recording_dir = RECORDINGS_DIR / version_recording_dir.name  # original recording
    poses_per_frame = read_speaker_poses_per_frame(
        data_file(version_recording_dir, PRED_LOCAL_FILE_NAME)
    )

    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    video = cv2.VideoCapture(str(recording_dir / SCENE_VIDEO_FILE_NAME))
    if not video.isOpened():
        raise FileNotFoundError(recording_dir / SCENE_VIDEO_FILE_NAME)
    frame_count = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_timestamps))
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_path = (
        version_recording_dir / VISUALIZATION_DIR_NAME / OUTPUT_VIDEO_FILE_NAME
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video.get(cv2.CAP_PROP_FPS),
        frame_size,
    )

    try:
        for frame_index in tqdm(
            range(frame_count),
            unit=" frame",
            desc=version_recording_dir.name,
            position=progress_bar_position,
        ):
            frame_was_read, frame = video.read()
            if not frame_was_read:
                break
            # 1. speakers of this frame, none if the filter did not process it
            for speaker_id, p_local, q_local in poses_per_frame.get(
                int(frame_timestamps[frame_index]), []
            ):
                # 2. IMU frame -> camera frame
                p_cam, q_cam = transform_pose_from_imu_to_camera_frame(p_local, q_local)
                # 3. draw (NaN, behind the camera or outside the field of view: nothing)
                draw_single_pose_on_video_frame(
                    frame,
                    p_cam,
                    q_cam,
                    label=f"ID {speaker_id}",
                    color=SPEAKER_COLORS[speaker_id % len(SPEAKER_COLORS)],
                )
            output.write(frame)
    finally:
        video.release()
        output.release()
    return output_path


def draw_filter_results_of_version_in_videos(version_dir):
    """every recording of version_dir that has a pred_local_30hz.csv, all at once (one process each), no prompts"""
    version_recording_dirs = [
        recording_dir
        for recording_dir in sorted(version_dir.iterdir())
        if data_file(recording_dir, PRED_LOCAL_FILE_NAME).is_file()
    ]
    if not version_recording_dirs:
        print(
            f"no {PRED_LOCAL_FILE_NAME} in this version, run postprocess_filter_results.py first"
        )
        return
    print(
        f"drawing the filter results of {len(version_recording_dirs)} recordings in parallel...\n"
    )
    with ProcessPoolExecutor(
        max_workers=len(version_recording_dirs),
        # one lock shared by all processes, so their progress bars do not draw over each other
        initializer=tqdm.set_lock,
        initargs=(tqdm.get_lock(),),
    ) as executor:
        running_recordings = [
            executor.submit(
                draw_recording, version_recording_dir, progress_bar_position
            )
            for progress_bar_position, version_recording_dir in enumerate(
                version_recording_dirs
            )
        ]
        # same order as version_recording_dirs, raises the error of a process here, if one failed
        output_paths = [running.result() for running in running_recordings]
    # the cursor is still at the first progress bar, move it below all of them
    print("\n" * len(version_recording_dirs))

    print(CONSOLE_DIVIDER)
    for output_path in output_paths:
        print(f" > {output_path}")


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    draw_filter_results_of_version_in_videos(version_dir)


if __name__ == "__main__":
    main()
