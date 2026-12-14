"""
Draws the OptiTrack ground truth of the heads (Rigid Body 001..003) onto the Neon scene video,
the same way draw_poses_on_video.py draws the solvePnP poses: axes on the nose (rigid body pivot)
(nose point + axes only, no text). Heads behind the camera or outside the field of view
are left out. Nothing from InspireFace or solvePnP is used, so the video shows
how well the OptiTrack calibration (pivot on the nose, body axes) fits the real faces.

Per video frame
  1. frame timestamp (Neon) -> OptiTrack time (wall clock + cross correlation of |omega|,
     find_time_offset from compare_solvepnp_with_optitrack.py)
  2. Rigid Body 004 (glasses) -> scene camera: rotation from the gyro fit
     (IMU -> Rigid Body 004, Kabsch on gyro vs OptiTrack angular velocity) times IMU_CAM_ROTATION
     (Neon: IMU -> scene camera). Also independent of the face detection.
     The offset between the Rigid Body 004 pivot and the camera (a few cm) is not known and ignored.
  3. heads into the camera frame (OpenCV: x right, y down, z forward),
     head axes via HEAD_BODY_FROM_FACE (OptiTrack x forward, y left, z up -> face x right, y forward, z up)

Saved to out/<recording name>/optitrack_poses.mp4 (or optitrack_poses_<N>s.mp4 for a section).
The original video and the OptiTrack CSV are only read, never written.

Run from anywhere:
    python "ESEKF/claude tests/draw_optitrack_poses_on_video.py"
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
from compare_solvepnp_with_optitrack import (
    CAMERA_BODY,
    HEAD_BODIES,
    HEAD_BODY_FROM_FACE,
    OPTITRACK_FILE_PATTERN,
    body_pose_at,
    find_time_offset,
    kabsch,
    load_optitrack,
)
from esekf_config import (
    IMU_FILE_NAME,
    OUTPUT_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    IMU_CAM_ROTATION,
    NEON_CAMERA_MATRIX,
    NEON_DISTORTION_COEFFICIENTS,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)
from modules.visualization.draw_pose_on_video import draw_solvePnP_axes

OUTPUT_VIDEO_FILE_NAME = "optitrack_poses.mp4"
MINIMUM_DEPTH_METERS = (
    0.1  # heads closer than this (or behind the camera) are not drawn
)
# half of the Neon scene camera field of view (horizontal, vertical), heads outside are not drawn
HALF_FIELD_OF_VIEW_DEG = (103 / 2, 77 / 2)
NOSE_POINT_COLOR = (0, 255, 255)
# body rates above this count as "moving" for the gyro fit, below 0.03 rad/s as "resting" (gyro bias)
GYRO_FIT_MOVING_THRESHOLD = 0.2
GYRO_BIAS_RESTING_THRESHOLD = 0.03


def camera_body_from_opencv(imu_data, time_offset, camera_body):
    """
    rotation matrix, columns = OpenCV camera axes in Rigid Body 004 axes:
    (Rigid Body 004 <- IMU, gyro fit) @ (IMU <- camera, IMU_CAM_ROTATION)
    """
    imu_times = (
        imu_data["timestamp [ns]"].to_numpy() / 1e9 - time_offset
    )  # in OptiTrack time
    gyro = np.deg2rad(
        imu_data[["gyro x [deg/s]", "gyro y [deg/s]", "gyro z [deg/s]"]].to_numpy()
    )

    time, _, rotations = camera_body
    body_rates = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / np.diff(time)[
        :, None
    ]
    middle_time = (time[:-1] + time[1:]) / 2
    body_rates_at_imu = np.column_stack(
        [np.interp(imu_times, middle_time, body_rates[:, axis]) for axis in range(3)]
    )
    body_speed = np.linalg.norm(body_rates_at_imu, axis=1)
    gyro_bias = np.median(gyro[body_speed < GYRO_BIAS_RESTING_THRESHOLD], axis=0)
    moving = body_speed > GYRO_FIT_MOVING_THRESHOLD
    body_from_imu = kabsch(gyro[moving] - gyro_bias, body_rates_at_imu[moving])

    imu_from_camera = Rotation.from_quat(
        IMU_CAM_ROTATION, scalar_first=True
    ).as_matrix()
    return body_from_imu @ imu_from_camera


def heads_in_camera_frame(bodies, query_times, body_from_camera):
    """
    for all query times at once (one Slerp per body instead of one per frame):
    {head name: (inside (N,), nose positions (N, 3), camera_from_face (N, 3, 3))}
    """
    camera_inside, camera_positions, camera_rotations = body_pose_at(
        bodies[CAMERA_BODY], query_times
    )
    world_from_camera = camera_rotations.as_matrix() @ body_from_camera
    heads = {}
    for name in HEAD_BODIES:
        inside, positions, rotations = body_pose_at(bodies[name], query_times)
        nose_positions = np.einsum(
            "nji,nj->ni", world_from_camera, positions - camera_positions
        )
        camera_from_face = (
            np.einsum("nji,njk->nik", world_from_camera, rotations.as_matrix())
            @ HEAD_BODY_FROM_FACE
        )
        heads[name] = (inside & camera_inside, nose_positions, camera_from_face)
    return heads


def is_visible(nose_position, camera_matrix, distortion_coefficients, frame_size):
    """
    head is drawn only if it is in front of the camera and inside the field of view:
      1. z (OpenCV forward = dot product with the viewing direction of the camera) > MINIMUM_DEPTH_METERS
      2. angle to the optical axis below the half field of view (Neon scene camera ~103 x 77 deg)
         (needed because the distortion model folds points far outside the image back into it)
      3. projected nose point inside the image
    """
    x, y, z = nose_position
    if z < MINIMUM_DEPTH_METERS:
        return False
    if abs(x / z) > np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[0])) or abs(
        y / z
    ) > np.tan(np.radians(HALF_FIELD_OF_VIEW_DEG[1])):
        return False
    nose_pixel, _ = cv2.projectPoints(
        nose_position.reshape(1, 3),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        distortion_coefficients,
    )
    u, v = nose_pixel.ravel()
    width, height = frame_size
    return 0 <= u < width and 0 <= v < height


def draw_nose_point(image, nose_position, camera_matrix, distortion_coefficients):
    nose_pixel, _ = cv2.projectPoints(
        nose_position.reshape(1, 3),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        distortion_coefficients,
    )
    x, y = nose_pixel.ravel().astype(int)
    cv2.circle(image, (x, y), 6, NOSE_POINT_COLOR, -1)


def main():
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, OPTITRACK_FILE_PATTERN)
    recording_dir = prompt_recording_selection(recording_dirs)
    section_length_seconds = prompt_section_length()

    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    optitrack_start_epoch, bodies = load_optitrack(
        sorted(recording_dir.glob(OPTITRACK_FILE_PATTERN))[0]
    )
    imu_data = pd.read_csv(recording_dir / IMU_FILE_NAME)

    time_offset, shift, correlation = find_time_offset(
        imu_data, optitrack_start_epoch, bodies[CAMERA_BODY]
    )
    print(
        f"time sync: wall clock {1000 * shift:+.0f} ms (cross correlation r = {correlation:.3f})"
    )
    body_from_camera = camera_body_from_opencv(
        imu_data, time_offset, bodies[CAMERA_BODY]
    )
    print(
        "Rigid Body 004 <- camera (rotvec deg):",
        np.degrees(Rotation.from_matrix(body_from_camera).as_rotvec()).round(1),
    )

    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    frames_to_process = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if section_length_seconds is not None:
        section_end = frame_timestamps[0] + section_length_seconds * 1e9
        frames_to_process = min(
            int(np.count_nonzero(frame_timestamps <= section_end)), frames_to_process
        )

    output_video_path = (
        OUTPUT_DIR
        / recording_dir.name
        / section_file_name(OUTPUT_VIDEO_FILE_NAME, section_length_seconds)
    )
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    frame_size = (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    output_video = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video.get(cv2.CAP_PROP_FPS),
        frame_size,
    )

    # all OptiTrack poses for all frames of the section, computed once before drawing
    optitrack_times = frame_timestamps[:frames_to_process] / 1e9 - time_offset
    heads = heads_in_camera_frame(bodies, optitrack_times, body_from_camera)

    try:
        progress_bar = tqdm(total=frames_to_process, unit=" frame")
        frame_index = 0
        while frame_index < frames_to_process:
            frame_was_read, image = video.read()
            if not frame_was_read:
                break

            for name, (inside, nose_positions, camera_from_face_all) in heads.items():
                nose_position = nose_positions[frame_index]
                camera_from_face = camera_from_face_all[frame_index]
                # body not tracked at this time, or not visible in the video
                if not inside[frame_index] or not is_visible(
                    nose_position,
                    NEON_CAMERA_MATRIX,
                    NEON_DISTORTION_COEFFICIENTS,
                    frame_size,
                ):
                    continue
                rotation_vector, _ = cv2.Rodrigues(camera_from_face)
                draw_solvePnP_axes(
                    image,
                    rotation_vector,
                    nose_position.reshape(3, 1),
                    NEON_CAMERA_MATRIX,
                    NEON_DISTORTION_COEFFICIENTS,
                )
                draw_nose_point(
                    image,
                    nose_position,
                    NEON_CAMERA_MATRIX,
                    NEON_DISTORTION_COEFFICIENTS,
                )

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
