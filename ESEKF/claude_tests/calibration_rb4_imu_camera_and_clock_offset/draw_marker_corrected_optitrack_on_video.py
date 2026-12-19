"""
Test only: draws the pivot points of Rigid Body 001..003 into the Neon scene video with the RB4 -> IMU correction
from the marker clicks (fit_rigid_body_to_camera_rotation_from_marker_clicks.py), going through the same chain as the filter / preprocessing:

    base conventions:  p = W p_Motive,  R_RB4 = W R_Motive B           (90 deg permutations only)
    IMU:               R_IMU = R_RB4 R_corr,  p_IMU = p_RB4 + R_IMU d   (proposed for preprocess_ground_truth.py)
    camera:            p_cam = R(Δq)^T ( R_IMU^T (p_i - p_IMU) - Δp )   (IMU_CAM_ROTATION 102 deg, IMU_CAM_TRANSLATION)

Colored points = corrected, small grey points = raw OptiTrack without any correction (as in draw_raw_optitrack_on_video.py).
Time sync as in draw_raw_optitrack_on_video.py (constant delta per recording, nearest OptiTrack frame).

Saved only inside claude_tests/calibration_rb4_imu_camera_and_clock_offset/marker_click_calibration/: <recording>_corrected_<N>s.mp4

Run from anywhere:
    python "ESEKF/claude_tests/calibration_rb4_imu_camera_and_clock_offset/draw_marker_corrected_optitrack_on_video.py"
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for imports of sibling scripts
from draw_raw_optitrack_on_video import (
    C,
    CAMERA_BODY,
    DELTA_SECONDS,
    HEAD_BODIES,
    POINT_COLORS,
    RAW_OPTITRACK_FILE_PATTERN,
    load_raw_optitrack,
    project,
)
from esekf_config import RECORDINGS_DIR, SCENE_VIDEO_FILE_NAME, SCENE_VIDEO_TIMESTAMPS_FILE_NAME
from modules.definitions.constants import IMU_CAM_ROTATION, IMU_CAM_TRANSLATION
from modules.definitions.helper_funcs import R
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "marker_click_calibration"
# base conventions, as in scripts/evaluation/data_pre_and_post_processing/preprocess_ground_truth.py
MOTIVE_TO_BASE_WORLD = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)  # W
BASE_BODY_TO_MOTIVE_BODY = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)  # B
# marker click fit (rotation + translation, Kartenspiel + Infostand + Museum), converted into the IMU frame
IMU_TO_RIGID_BODY_ROTATION_VECTOR_DEG = np.array([-2.47, -6.67, 4.73])  # R_corr
RIGID_BODY_TO_IMU_OFFSET = np.array([-0.003, 0.023, 0.011])  # d [m], IMU axes
RAW_POINT_COLOR = (160, 160, 160)


def main():
    recording_dir = prompt_recording_selection(find_recording_dirs(RECORDINGS_DIR, RAW_OPTITRACK_FILE_PATTERN))
    section_length_seconds = prompt_section_length(default_length_seconds=120)
    csv_path = next(recording_dir.glob(RAW_OPTITRACK_FILE_PATTERN))
    delta = next(v for k, v in DELTA_SECONDS.items() if recording_dir.name.endswith(k))
    print(f"reading {csv_path.name} (takes a while) ...")
    start_epoch, optitrack_time, bodies = load_raw_optitrack(csv_path)
    frame_timestamps = np.fromfile(recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8")

    video = cv2.VideoCapture(str(recording_dir / SCENE_VIDEO_FILE_NAME))
    frames_to_process = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_timestamps))
    if section_length_seconds is not None:
        section_end = frame_timestamps[0] + section_length_seconds * 1e9
        frames_to_process = min(int(np.count_nonzero(frame_timestamps <= section_end)), frames_to_process)
    frame_size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / section_file_name(f"{recording_dir.name}_corrected.mp4", section_length_seconds)
    output = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS), frame_size)

    # nearest OptiTrack row per video frame
    query = frame_timestamps[:frames_to_process] / 1e9 - start_epoch - delta
    nearest = np.clip(np.searchsorted(optitrack_time, query), 1, len(optitrack_time) - 1)
    nearest -= (query - optitrack_time[nearest - 1]) < (optitrack_time[nearest] - query)
    in_take = (query >= optitrack_time[0]) & (query <= optitrack_time[-1])

    camera_valid, camera_quaternions, camera_positions = bodies[CAMERA_BODY]
    camera_valid = camera_valid[nearest] & in_take
    q4 = camera_quaternions[nearest].copy()
    q4[~camera_valid] = [0.0, 0.0, 0.0, 1.0]
    R4_motive = Rotation.from_quat(q4).as_matrix()
    p4_motive = camera_positions[nearest]

    # raw (no correction), as draw_raw_optitrack_on_video.py
    # corrected chain
    W, B = MOTIVE_TO_BASE_WORLD, BASE_BODY_TO_MOTIVE_BODY
    R_corr = Rotation.from_rotvec(np.radians(IMU_TO_RIGID_BODY_ROTATION_VECTOR_DEG)).as_matrix()
    R_imu = W @ R4_motive @ B @ R_corr  # (N, 3, 3)
    p_imu = p4_motive @ W.T + np.einsum("nij,j->ni", R_imu, RIGID_BODY_TO_IMU_OFFSET)
    imu_from_camera = R(np.array(IMU_CAM_ROTATION))
    delta_p = np.asarray(IMU_CAM_TRANSLATION)

    points = {}
    for name in HEAD_BODIES:
        valid, _, positions = bodies[name]
        heads_motive = positions[nearest]
        raw = np.einsum("nji,nj->ni", R4_motive, heads_motive - p4_motive) @ C
        in_imu = np.einsum("nji,nj->ni", R_imu, heads_motive @ W.T - p_imu) - delta_p
        corrected = in_imu @ imu_from_camera  # R(Δq)^T x, row by row
        points[name] = (valid[nearest] & camera_valid, raw, corrected)

    try:
        frame_index = 0
        for frame_index in tqdm(range(frames_to_process), unit=" frame"):
            ok, image = video.read()
            if not ok:
                break
            for name, (valid, raw, corrected) in points.items():
                if not valid[frame_index]:
                    continue
                pixel = project(raw[frame_index], frame_size)
                if pixel is not None:
                    cv2.circle(image, pixel, 4, RAW_POINT_COLOR, -1)
                pixel = project(corrected[frame_index], frame_size)
                if pixel is not None:
                    cv2.circle(image, pixel, 6, POINT_COLORS[name], -1)
                    cv2.putText(image, f"RB{name[-1]}", (pixel[0] + 8, pixel[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, POINT_COLORS[name], 2)
            output.write(image)
        print(f"frames 0..{frame_index} -> {output_path}")
    finally:
        video.release()
        output.release()


if __name__ == "__main__":
    main()
