"""
Throwaway check (not reviewed): clock offset Neon <-> OptiTrack and rotation between the IMU axes and the RB4 axes.
The shifts are CLOCK_OFFSET_SECONDS in modules/evaluation/optitrack_to_neon_clock_sync.py. The rotation was used for
IMU_TO_RIGID_BODY_ROTATION_VECTOR_DEG in scripts/evaluation/data_pre_and_post_processing/preprocess_ground_truth.py,
which now comes from the marker click fit (fit_rigid_body_to_camera_rotation_from_marker_clicks.py).

Both sensors sit rigidly on the glasses, so they measure the same rotation, only in differently aligned axes:
    omega_RB4 = R_corr omega_IMU
1. time offset Neon <-> OptiTrack: wall clock (Capture Start Time) + cross correlation of |omega|
   (the magnitude does not depend on the axes, so it works before R_corr is known)
2. R_corr: Kabsch (SVD) over all synchronized omega pairs with |omega| > 0.3 rad/s

Results 17.12. (rotation vector in degrees, shift in ms):
    Kartenspiel   shift 126  [-4.99, -6.33, 5.06]
    Infostand     shift 136  [-5.09, -6.50, 4.87]
    Museum        shift 134  [-4.88, -6.32, 5.26]
    Bahnhofshalle shift 112  [-4.86, -6.42, 4.91]

Run from ESEKF/:
    python claude_tests/calibration_rb4_imu_camera_and_clock_offset/fit_clock_offset_and_imu_to_rigid_body_rotation_from_gyro.py
"""

import importlib.util

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from esekf_config import IMU_FILE_NAME, PROJECT_ROOT, RECORDINGS_DIR
from modules.definitions.helper_funcs import left_quat_matrix, quat_inv
from modules.evaluation.optitrack_to_neon_clock_sync import capture_start_seconds
from modules.filter_runtime.recording_selection import find_recording_dirs

# scripts/ is no package, so preprocess_ground_truth.py is loaded by its path
_preprocessing_spec = importlib.util.spec_from_file_location(
    "ground_truth_preprocessing", PROJECT_ROOT / "scripts" / "evaluation" / "data_pre_and_post_processing" / "preprocess_ground_truth.py"
)
ground_truth_preprocessing = importlib.util.module_from_spec(_preprocessing_spec)
_preprocessing_spec.loader.exec_module(ground_truth_preprocessing)
IMU_RIGID_BODY_NAME = ground_truth_preprocessing.IMU_RIGID_BODY_NAME
convert_to_base_conventions = ground_truth_preprocessing.convert_to_base_conventions
find_optitrack_file = ground_truth_preprocessing.find_optitrack_file
read_rigid_bodies = ground_truth_preprocessing.read_rigid_bodies

GRID_STEP_SECONDS = 0.01
SHIFTS_SECONDS = np.arange(-0.5, 0.5, 0.002)
MIN_ANGULAR_SPEED = 0.3  # rad/s, slower samples are mostly noise


def rigid_body_angular_velocity(time, quaternions):
    """body frame omega between two samples: q_k^* ⊗ q_k+1 = [1, omega dt / 2], NaN across tracking gaps"""
    omegas = []
    for k in range(len(quaternions) - 1):
        delta = left_quat_matrix(quat_inv(quaternions[k])) @ quaternions[k + 1]
        delta *= np.sign(delta[0])  # q and -q are the same rotation
        omegas.append(2 * delta[1:] / (time[k + 1] - time[k]))
    midpoints = time[:-1] + 0.5 * np.diff(time)
    return midpoints, np.array(omegas)


def fit_recording(recording_dir):
    header, _, time, rigid_bodies = read_rigid_bodies(find_optitrack_file(recording_dir))
    quaternions, _ = convert_to_base_conventions(rigid_bodies)[IMU_RIGID_BODY_NAME]
    optitrack_time, optitrack_omega = rigid_body_angular_velocity(
        capture_start_seconds(header) + time, quaternions
    )
    tracked = ~np.isnan(optitrack_omega).any(axis=1)
    optitrack_time, optitrack_omega = optitrack_time[tracked], optitrack_omega[tracked]

    imu_data = pd.read_csv(recording_dir / IMU_FILE_NAME)
    imu_time = imu_data["timestamp [ns]"].to_numpy() / 1e9
    imu_omega = np.deg2rad(imu_data[["gyro x [deg/s]", "gyro y [deg/s]", "gyro z [deg/s]"]].to_numpy())

    grid = np.arange(
        max(imu_time[0], optitrack_time[0]) + 1, min(imu_time[-1], optitrack_time[-1]) - 1, GRID_STEP_SECONDS
    )
    imu_speed = np.interp(grid, imu_time, np.linalg.norm(imu_omega, axis=1))
    correlations = [
        np.corrcoef(imu_speed, np.interp(grid, optitrack_time + shift, np.linalg.norm(optitrack_omega, axis=1)))[0, 1]
        for shift in SHIFTS_SECONDS
    ]
    shift = SHIFTS_SECONDS[int(np.argmax(correlations))]

    imu_on_grid = np.column_stack([np.interp(grid, imu_time, imu_omega[:, i]) for i in range(3)])
    optitrack_on_grid = np.column_stack(
        [np.interp(grid, optitrack_time + shift, optitrack_omega[:, i]) for i in range(3)]
    )
    moving = np.linalg.norm(imu_on_grid, axis=1) > MIN_ANGULAR_SPEED
    U, _, Vt = np.linalg.svd(imu_on_grid[moving].T @ optitrack_on_grid[moving])
    reflection_fix = np.diag([1, 1, np.linalg.det(Vt.T @ U.T)])
    R_corr = Vt.T @ reflection_fix @ U.T

    rotation_vector_deg = Rotation.from_matrix(R_corr).as_rotvec(degrees=True)
    print(
        f"{recording_dir.name}: shift {shift * 1000:+.0f} ms (r = {max(correlations):.3f}), "
        f"rotation vector [deg] {np.round(rotation_vector_deg, 2)}"
    )


def main():
    for recording_dir in find_recording_dirs(RECORDINGS_DIR, "OptiTrack Take *.csv"):
        fit_recording(recording_dir)


if __name__ == "__main__":
    main()
