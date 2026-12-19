"""
Draws the pivot points of Rigid Body 001..003 (heads) from the RAW OptiTrack CSV into the Neon scene video.

Inputs, nothing else:
    OptiTrack Take <date>.csv           raw Motive export, read as is (only the Rigid Body rotation/position columns)
    Neon Scene Camera v1 ps1.mp4/.time  scene video and its frame timestamps
No IMU, no face detection, no fitted corrections, no imports from other claude_tests scripts.

Per video frame
  1. time:  t_OT = t_Neon - t_start - DELTA
            t_start = "Capture Start Time" of the take (local time, CET), DELTA = constant per recording
            (Neon clock minus OptiTrack clock), nearest OptiTrack frame (120 Hz), no interpolation
  2. local frame of Rigid Body 004 (glasses), quaternions and positions exactly as in the CSV (only mm -> m):
            p_i^(4) = R_4^T (p_i - p_4)
  3. axis convention only (90 deg permutation): Motive body axes x forward, y up, z right
            -> OpenCV camera axes x right, y down, z forward:  p_cam = C^T p_i^(4)
  4. cv2.projectPoints with the Neon intrinsics and distortion from constants.py

Points behind the camera or outside the field of view are left out.
Saved to out/intermediate tests/<recording name>/raw_optitrack_points.mp4 (..._<N>s.mp4 for a section).
Inputs are only read, never written.

Run from anywhere:
    python "ESEKF/claude_tests/calibration_rb4_imu_camera_and_clock_offset/draw_raw_optitrack_on_video.py"
"""

import csv
import datetime
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
from esekf_config import (
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)

RAW_OPTITRACK_FILE_PATTERN = "OptiTrack Take *M.csv"  # raw export ends with "AM.csv" / "PM.csv"
OUTPUT_VIDEO_STEM = "raw_optitrack_points"
HEADER_ROW_COUNT = 8
LOCAL_TIMEZONE = datetime.timezone(datetime.timedelta(hours=1))  # CET, November
CAMERA_BODY = "Rigid Body 004"
HEAD_BODIES = ["Rigid Body 001", "Rigid Body 002", "Rigid Body 003"]
# Neon clock minus OptiTrack clock [s], constant per recording (keyed by the end of the folder name)
DELTA_SECONDS = {
    "Kartenspiel": 0.126,
    "Infostand": 0.136,
    "Museum": 0.134,
    "Bahnhofshalle": 0.112,
}
# columns = OpenCV camera axes (x right, y down, z forward) written in Motive body axes (x forward, y up, z right)
C = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
MINIMUM_DEPTH_METERS = 0.1
HALF_FIELD_OF_VIEW_DEG = (103 / 2, 77 / 2)
POINT_COLORS = {  # BGR
    "Rigid Body 001": (0, 0, 255),
    "Rigid Body 002": (0, 255, 0),
    "Rigid Body 003": (255, 0, 0),
}


def load_raw_optitrack(csv_path):
    """start time (epoch s), time (N,), {body: (valid (N,), quaternions xyzw (N,4), positions m (N,3))}"""
    with open(csv_path, newline="") as file:
        reader = csv.reader(file)
        header_rows = [next(reader) for _ in range(HEADER_ROW_COUNT)]
    metadata = dict(zip(header_rows[0][0::2], header_rows[0][1::2]))
    columns = {}
    for column, (column_type, name, kind, axis) in enumerate(
        zip(header_rows[2], header_rows[3], header_rows[6], header_rows[7])
    ):
        if column_type == "Rigid Body" and kind in ("Rotation", "Position"):
            columns.setdefault(name, {})[f"{kind} {axis}"] = column
    used_columns = [1] + sorted(c for body in columns.values() for c in body.values())
    data = pd.read_csv(
        csv_path, skiprows=HEADER_ROW_COUNT, header=None, usecols=used_columns, low_memory=False
    )
    time = data[1].to_numpy(dtype=float)
    bodies = {}
    for name in [CAMERA_BODY, *HEAD_BODIES]:
        quaternions = data[[columns[name][f"Rotation {a}"] for a in "XYZW"]].to_numpy(dtype=float)
        positions = data[[columns[name][f"Position {a}"] for a in "XYZ"]].to_numpy(dtype=float) / 1000.0
        valid = ~np.isnan(quaternions).any(axis=1) & ~np.isnan(positions).any(axis=1)
        bodies[name] = (valid, quaternions, positions)
    start_local = datetime.datetime.strptime(
        metadata["Capture Start Time"].strip(), "%Y-%m-%d %H.%M.%S.%f"
    )
    return start_local.replace(tzinfo=LOCAL_TIMEZONE).timestamp(), time, bodies


def project(point_camera, frame_size):
    """pixel (u, v) or None if behind the camera / outside the field of view / outside the image"""
    x, y, z = point_camera
    if z < MINIMUM_DEPTH_METERS:
        return None
    if abs(x / z) > np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[0])) or abs(y / z) > np.tan(
        np.radians(HALF_FIELD_OF_VIEW_DEG[1])
    ):
        return None
    pixel, _ = cv2.projectPoints(
        point_camera.reshape(1, 3), np.zeros(3), np.zeros(3), NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS
    )
    u, v = pixel.ravel()
    width, height = frame_size
    if not (0 <= u < width and 0 <= v < height):
        return None
    return int(round(u)), int(round(v))


def main():
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, RAW_OPTITRACK_FILE_PATTERN)
    recording_dir = prompt_recording_selection(recording_dirs)
    section_length_seconds = prompt_section_length()
    csv_path = next(recording_dir.glob(RAW_OPTITRACK_FILE_PATTERN))
    delta = next(value for key, value in DELTA_SECONDS.items() if recording_dir.name.endswith(key))
    print(f"raw OptiTrack file: {csv_path.name}, delta = {delta * 1000:.0f} ms (reading, this takes a while)")

    start_epoch, optitrack_time, bodies = load_raw_optitrack(csv_path)
    frame_timestamps = np.fromfile(recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8")

    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    frames_to_process = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_timestamps))
    if section_length_seconds is not None:
        section_end = frame_timestamps[0] + section_length_seconds * 1e9
        frames_to_process = min(int(np.count_nonzero(frame_timestamps <= section_end)), frames_to_process)
    frame_size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    output_video_path = (
        INTERMEDIATE_TESTS_DIR
        / recording_dir.name
        / section_file_name(f"{OUTPUT_VIDEO_STEM}.mp4", section_length_seconds)
    )
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_video = cv2.VideoWriter(
        str(output_video_path), cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS), frame_size
    )

    # 1. nearest OptiTrack frame for every video frame
    query_times = frame_timestamps[:frames_to_process] / 1e9 - start_epoch - delta
    nearest = np.clip(np.searchsorted(optitrack_time, query_times), 1, len(optitrack_time) - 1)
    nearest -= (query_times - optitrack_time[nearest - 1]) < (optitrack_time[nearest] - query_times)
    in_take = (query_times >= optitrack_time[0]) & (query_times <= optitrack_time[-1])

    # 2. + 3. heads in the local frame of Rigid Body 004, then OpenCV axes
    camera_valid, camera_quaternions, camera_positions = bodies[CAMERA_BODY]
    camera_valid = camera_valid[nearest] & in_take
    camera_quaternions = camera_quaternions[nearest]
    camera_quaternions[~camera_valid] = [0.0, 0.0, 0.0, 1.0]  # placeholder, never drawn
    world_from_camera_body = Rotation.from_quat(camera_quaternions).as_matrix()
    points_camera = {}
    for name in HEAD_BODIES:
        valid, _, positions = bodies[name]
        local = np.einsum("nji,nj->ni", world_from_camera_body, positions[nearest] - camera_positions[nearest])
        points_camera[name] = (valid[nearest] & camera_valid, local @ C)

    try:
        frame_index = 0
        for frame_index in tqdm(range(frames_to_process), unit=" frame"):
            frame_was_read, image = video.read()
            if not frame_was_read:
                break
            for name, (valid, points) in points_camera.items():
                if not valid[frame_index]:
                    continue
                pixel = project(points[frame_index], frame_size)
                if pixel is None:
                    continue
                cv2.circle(image, pixel, 6, POINT_COLORS[name], -1)
                cv2.putText(
                    image, f"RB{name[-1]}", (pixel[0] + 8, pixel[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, POINT_COLORS[name], 2,
                )
            output_video.write(image)
        print(f"frames 0..{frame_index} -> {output_video_path}")
    finally:
        video.release()
        output_video.release()


if __name__ == "__main__":
    main()
