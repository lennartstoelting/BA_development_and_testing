"""
Error of the filter IMU state against the ground truth (RB4 = IMU), per video frame, global frame only.
For every recording of one version (prompted):

    read_only_data/pred_global_30hz.csv      imu rows (one per video frame)
    read_only_data/gt_global_aligned.csv     RB4, sample with the nearest "Timestamp (ns)" (Neon clock)
        -> evaluation/imu_dist_and_angle_error.csv, one row per video frame
        -> evaluation/imu_dist_and_angle_error.html, all errors over time (4 x 2 grid, interactive, opens in the browser)

Position: e = p_pred - p_gt (x, y, z) and its length ||e||.
Orientation:
    yaw, pitch, roll error: difference of the absolute Euler angles (Z-X'-Y'', R = R_z(yaw) R_x(pitch) R_y(roll)),
                            pred - gt, wrapped to [-180, 180) deg
    angle error:            Δq = q_gt^* ⊗ q_pred,   α = 2 atan2(||Δq_vec||, |Δq_w|)
Frames where RB4 is not tracked (tracking gap) get NaN errors.
No RMSE or other summary here, only the per frame errors.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from esekf_config import (
    GT_GLOBAL_ALIGNED_FILE_NAME,
    PRED_GLOBAL_FILE_NAME,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import left_quat_matrix, quat_inv
from modules.evaluation.extract_optitrack_data_ignoring_header_info import (
    MOTIVE_HEADER_ROWS,
    column_values,
    read_motive_file,
    rigid_body_columns,
)
from modules.evaluation.find_and_read_filter_runs_of_version import (
    IMU_STATE_PART,
    data_file,
    filter_runs,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

EVALUATION_DIR_NAME = "evaluation"
IMU_ERROR_FILE_NAME = "imu_dist_and_angle_error.csv"
IMU_ERROR_PLOT_FILE_NAME = "imu_dist_and_angle_error.html"
# left: position, right: the rotation about the same axis (x -> pitch, y -> roll, z -> yaw), bottom: total
PLOT_GRID = [
    ["x_error [m]", "pitch_error [deg]"],
    ["y_error [m]", "roll_error [deg]"],
    ["z_error [m]", "yaw_error [deg]"],
    ["euclid_distance_error [m]", "angle_error [deg]"],
]
IMU_RIGID_BODY_NAME = "Rigid Body 004"
TIMESTAMP_COLUMN_NAME = "Timestamp (ns)"


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def read_imu_prediction(pred_global_file):
    """timestamps [ns] (N,), positions (N x 3), quaternions (N x 4, w x y z) of the imu rows"""
    pred_global = read_filter_history(pred_global_file)
    imu_rows = pred_global[pred_global["state_part"] == IMU_STATE_PART]
    return (
        imu_rows["timestamp_ns"].to_numpy(dtype=np.int64),
        imu_rows[get_def("imu position")["dims"]].to_numpy(dtype=float),
        imu_rows[get_def("imu orientation")["dims"]].to_numpy(dtype=float),
    )


def read_imu_ground_truth(gt_global_aligned_file):
    """timestamps [ns] (M,), positions (M x 3), quaternions (M x 4, w x y z) of RB4, NaN in tracking gaps"""
    rows = read_motive_file(gt_global_aligned_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    timestamp_column = header[7].index(TIMESTAMP_COLUMN_NAME)
    quaternion_columns, position_columns = rigid_body_columns(header)[
        IMU_RIGID_BODY_NAME
    ]
    return (
        np.array([int(row[timestamp_column]) for row in data_rows], dtype=np.int64),
        column_values(data_rows, position_columns),
        column_values(data_rows, quaternion_columns),
    )


def nearest_samples(gt_timestamps, pred_timestamps):
    """for every pred timestamp the index of the gt sample before or after it, whichever is closer"""
    after = np.clip(np.searchsorted(gt_timestamps, pred_timestamps), 1, len(gt_timestamps) - 1)
    before = after - 1
    before_is_closer = (pred_timestamps - gt_timestamps[before]) <= (
        gt_timestamps[after] - pred_timestamps
    )
    return np.where(before_is_closer, before, after)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


def euler_zxy(q):
    """
    yaw, pitch, roll [rad] with R = R_z(yaw) R_x(pitch) R_y(roll), base axes (x right, y forward, z up):
        yaw   = atan2(2(q_w q_z - q_x q_y), 1 - 2(q_x^2 + q_z^2))    azimuth of the viewing direction (y)
        pitch = arcsin(2(q_w q_x + q_y q_z))                         elevation of the viewing direction
        roll  = atan2(2(q_w q_y - q_x q_z), 1 - 2(q_x^2 + q_y^2))    tilt about the viewing direction
    """
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    yaw = np.arctan2(2 * (qw * qz - qx * qy), 1 - 2 * (qx**2 + qz**2))
    pitch = np.arcsin(np.clip(2 * (qw * qx + qy * qz), -1, 1))
    roll = np.arctan2(2 * (qw * qy - qx * qz), 1 - 2 * (qx**2 + qy**2))
    return np.array([yaw, pitch, roll])


def wrap_angle(angle):
    """[rad] -> [-pi, pi)"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation_angle_between(q_gt, q_pred):
    """Δq = q_gt^* ⊗ q_pred,   α = 2 atan2(||Δq_vec||, |Δq_w|)   [rad]"""
    delta_q = left_quat_matrix(quat_inv(q_gt)) @ q_pred
    return 2 * np.arctan2(np.linalg.norm(delta_q[1:]), np.abs(delta_q[0]))


def imu_errors(pred_timestamps, pred_positions, pred_quaternions, gt_timestamps, gt_positions, gt_quaternions):
    samples = nearest_samples(gt_timestamps, pred_timestamps)
    matched_positions = gt_positions[samples]
    matched_quaternions = gt_quaternions[samples]

    position_errors = pred_positions - matched_positions
    euler_errors = np.array(
        [
            wrap_angle(euler_zxy(q_pred) - euler_zxy(q_gt))
            for q_pred, q_gt in zip(pred_quaternions, matched_quaternions)
        ]
    )
    angle_errors = np.array(
        [
            rotation_angle_between(q_gt, q_pred)
            for q_pred, q_gt in zip(pred_quaternions, matched_quaternions)
        ]
    )

    return pd.DataFrame(
        {
            "frame": np.arange(len(pred_timestamps)),
            "timestamp_ns": pred_timestamps,
            # failsafe for the matching, at 120 Hz at most ~4.2 ms
            "gt_time_difference [ms]": (gt_timestamps[samples] - pred_timestamps) / 1e6,
            "x_error [m]": position_errors[:, 0],
            "y_error [m]": position_errors[:, 1],
            "z_error [m]": position_errors[:, 2],
            "euclid_distance_error [m]": np.linalg.norm(position_errors, axis=1),
            "yaw_error [deg]": np.rad2deg(euler_errors[:, 0]),
            "pitch_error [deg]": np.rad2deg(euler_errors[:, 1]),
            "roll_error [deg]": np.rad2deg(euler_errors[:, 2]),
            "angle_error [deg]": np.rad2deg(angle_errors),
        }
    )


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------


def plot_imu_errors(errors, title, plot_file):
    """
    every error column over the time since the first video frame after the calibration,
    one self-contained html file (plotly included, works offline): drag to zoom, double click to reset,
    all subplots share the time axis
    """
    time_seconds = (errors["timestamp_ns"] - errors["timestamp_ns"].iloc[0]) / 1e9
    figure = make_subplots(
        rows=len(PLOT_GRID),
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.04,
        horizontal_spacing=0.08,
    )
    for row_index, row_columns in enumerate(PLOT_GRID):
        for column_index, column in enumerate(row_columns):
            figure.add_trace(
                go.Scatter(
                    x=time_seconds,
                    y=errors[column],
                    mode="lines",
                    line={"width": 1},
                    name=column,
                ),
                row=row_index + 1,
                col=column_index + 1,
            )
            figure.update_yaxes(
                title_text=column, row=row_index + 1, col=column_index + 1
            )
    for column_index in range(2):
        figure.update_xaxes(
            title_text="time since filter start [s]",
            row=len(PLOT_GRID),
            col=column_index + 1,
        )
    figure.update_xaxes(matches="x")  # zooming in one subplot zooms all
    figure.update_layout(title=title, height=1200, showlegend=False)
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(plot_file, include_plotlyjs=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    for recording_dir in filter_runs(version_dir):
        errors = imu_errors(
            *read_imu_prediction(data_file(recording_dir, PRED_GLOBAL_FILE_NAME)),
            *read_imu_ground_truth(data_file(recording_dir, GT_GLOBAL_ALIGNED_FILE_NAME)),
        )
        output_file = recording_dir / EVALUATION_DIR_NAME / IMU_ERROR_FILE_NAME
        output_file.parent.mkdir(parents=True, exist_ok=True)
        errors.to_csv(output_file, index=False)
        plot_imu_errors(
            errors,
            f"IMU error, {version_dir.name}, {recording_dir.name}",
            recording_dir / EVALUATION_DIR_NAME / IMU_ERROR_PLOT_FILE_NAME,
        )
        print(
            f"{recording_dir.name}: {len(errors)} frames, "
            f"median distance error {errors['euclid_distance_error [m]'].median():.3f} m, "
            f"median angle error {errors['angle_error [deg]'].median():.2f} deg"
        )
    print(CONSOLE_DIVIDER)


if __name__ == "__main__":
    main()
