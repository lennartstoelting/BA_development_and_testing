"""
Throwaway check (not reviewed): draws the preprocessed OptiTrack ground truth (gt_local.csv) onto the scene video,
to see if the RB4 -> IMU correction and the IMU -> camera transformation put the heads on the noses.

gt_local.csv (scripts/evaluation/ground_truth_preprocessing.py) is already in the IMU frame of every sample,
so only the IMU -> camera step of the filter's face measurement model (speaker_kinematics_sym.py) is left:
    p_c = R(Δq)^T ( p_local - Δp )
    R_c = R(Δq)^T R(q_local)
with Δp = IMU_CAM_TRANSLATION, Δq = IMU_CAM_ROTATION.

Time: Neon frame timestamp -> OptiTrack time with the Capture Start Time (local time, Europe/Berlin)
and the per recording clock offset from claude tests/fit_imu_to_rigid_body_rotation.py,
then the nearest OptiTrack sample (at most 1/240 s away).

Output: out/intermediate tests/<recording name>/preprocessed_gt_poses[_<length>s].mp4, the original video is only read.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from tqdm import tqdm

from esekf_config import (
    INTERMEDIATE_TESTS_DIR,
    PREPROCESSED_GROUND_TRUTH_DIR,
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
from modules.definitions.helper_funcs import R
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)
from modules.visualization.draw_pose_on_video import (
    SPEAKER_COLORS,
    TEXT_COLOR,
    draw_label,
    draw_solvePnP_axes,
    is_visible,
    project_point,
)
import importlib.util

from esekf_config import PROJECT_ROOT

# scripts/ is no package, so ground_truth_preprocessing.py is loaded by its path
_preprocessing_spec = importlib.util.spec_from_file_location(
    "ground_truth_preprocessing", PROJECT_ROOT / "scripts" / "evaluation" / "ground_truth_preprocessing.py"
)
ground_truth_preprocessing = importlib.util.module_from_spec(_preprocessing_spec)
_preprocessing_spec.loader.exec_module(ground_truth_preprocessing)
IMU_RIGID_BODY_NAME = ground_truth_preprocessing.IMU_RIGID_BODY_NAME
read_rigid_bodies = ground_truth_preprocessing.read_rigid_bodies

OPTITRACK_TIME_ZONE = ZoneInfo("Europe/Berlin")
# Neon clock - OptiTrack clock after the wall clock alignment [s], from fit_imu_to_rigid_body_rotation.py (17.12.)
CLOCK_OFFSET_SECONDS = {
    "2026-11-24-11-46-40_Kartenspiel": 0.126,
    "2026-11-24-12-08-11_Infostand": 0.136,
    "2026-11-24-12-15-41_Museum": 0.134,
    "2026-11-24-12-25-13_Bahnhofshalle": 0.112,
}
OUTPUT_VIDEO_NAME = "preprocessed_gt_poses.mp4"


def rigid_body_label(name):
    """ "Rigid Body 001" -> "RB1" """
    return f"RB{int(name.split()[-1])}"


def capture_start_seconds(header):
    """Capture Start Time (local time of the OptiTrack PC, 24 h) as unix time [s]"""
    start_text = header[0][header[0].index("Capture Start Time") + 1].strip()
    start = datetime.strptime(start_text, "%Y-%m-%d %H.%M.%S.%f")
    return start.replace(tzinfo=OPTITRACK_TIME_ZONE).timestamp()


def heads_in_camera_frame(local_rigid_bodies):
    """
    {label: (positions (N x 3), camera_from_face (N x 3 x 3))} for RB1-3, formulas see module docstring
    """
    camera_from_imu = R(np.array(IMU_CAM_ROTATION)).T  # R(Δq)^T
    heads = {}
    for name, (quaternions, positions) in local_rigid_bodies.items():
        if name == IMU_RIGID_BODY_NAME:
            continue
        camera_positions = (positions - np.asarray(IMU_CAM_TRANSLATION)) @ camera_from_imu.T
        camera_from_face = np.array([camera_from_imu @ R(quaternion) for quaternion in quaternions])
        heads[rigid_body_label(name)] = (camera_positions, camera_from_face)
    return heads


def draw_video(recording_dir, section_length_seconds):
    gt_local_path = PREPROCESSED_GROUND_TRUTH_DIR / recording_dir.name / "gt_local.csv"
    header, _, optitrack_time, local_rigid_bodies = read_rigid_bodies(gt_local_path)
    heads = heads_in_camera_frame(local_rigid_bodies)
    optitrack_start = capture_start_seconds(header) + CLOCK_OFFSET_SECONDS[recording_dir.name]

    frame_timestamps = np.fromfile(recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8")
    video = cv2.VideoCapture(str(recording_dir / SCENE_VIDEO_FILE_NAME))
    frame_size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames_to_process = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if section_length_seconds is not None:
        section_end = frame_timestamps[0] + section_length_seconds * 1e9
        frames_to_process = min(frames_to_process, int(np.searchsorted(frame_timestamps, section_end)))

    output_video_path = (
        INTERMEDIATE_TESTS_DIR / recording_dir.name / section_file_name(OUTPUT_VIDEO_NAME, section_length_seconds)
    )
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_video = cv2.VideoWriter(
        str(output_video_path), cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS), frame_size
    )

    try:
        for frame_index in tqdm(range(frames_to_process), unit=" frame"):
            frame_was_read, image = video.read()
            if not frame_was_read:
                break
            time_in_optitrack = frame_timestamps[frame_index] / 1e9 - optitrack_start
            sample = int(np.argmin(np.abs(optitrack_time - time_in_optitrack)))
            if abs(optitrack_time[sample] - time_in_optitrack) > 1 / 120:
                draw_label(image, "no OptiTrack sample", (20, 40), TEXT_COLOR)
            else:
                draw_label(image, f"OptiTrack {optitrack_time[sample]:7.2f} s", (20, 40), TEXT_COLOR)
                for head_index, (label, (positions, camera_from_face)) in enumerate(heads.items()):
                    position = positions[sample]
                    if np.isnan(position).any() or not is_visible(
                        position, NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS, frame_size
                    ):
                        continue
                    color = SPEAKER_COLORS[head_index % len(SPEAKER_COLORS)]
                    rotation_vector, _ = cv2.Rodrigues(camera_from_face[sample])
                    draw_solvePnP_axes(
                        image, rotation_vector, position.reshape(3, 1),
                        NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS,
                    )
                    x, y = project_point(position, NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS)
                    cv2.circle(image, (x, y), 7, color, -1)
                    draw_label(image, label, (x + 12, y - 12), color)
            output_video.write(image)
    finally:
        video.release()
        output_video.release()
    print(f"\nsaved {output_video_path}")


def main():
    recording_dir = prompt_recording_selection(find_recording_dirs(RECORDINGS_DIR, SCENE_VIDEO_FILE_NAME))
    section_length_seconds = prompt_section_length(default_length_seconds=60)
    draw_video(recording_dir, section_length_seconds)


if __name__ == "__main__":
    main()
