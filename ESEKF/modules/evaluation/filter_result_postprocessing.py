"""
Postprocessing of the filter history (one block per video frame: one imu row, then one row per speaker),
called by scripts/evaluation/data_postprocessing.py.

Both outputs keep the layout of the filter history (same columns, one block per video frame),
the tentative speakers are removed, they never count as a prediction:
    pred_global   the filter history without the tentative speakers
    pred_local    the same, but every row in the IMU frame of its video frame (IMU at the origin)
"""

import numpy as np
import pandas as pd

from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import R, left_quat_matrix, quat_inv

# state_part values, see Filter._log_full_state_30Hz, tentative speakers are "speaker (tentative)"
IMU_STATE_PART = "imu"
CONFIRMED_SPEAKER_STATE_PART = "speaker"

# speaker rows use the same columns as the imu row (p, v, q), the bias columns stay empty
POSITION_COLUMNS = get_def("imu position")["dims"]
VELOCITY_COLUMNS = get_def("imu velocity")["dims"]
ORIENTATION_COLUMNS = get_def("imu orientation")["dims"]


def read_filter_history(filter_history_file):
    """speaker_id stays an integer column (empty for imu rows), the floats are read back exactly"""
    return pd.read_csv(
        filter_history_file,
        dtype={"speaker_id": "Int64"},
        float_precision="round_trip",
    )


def remove_tentative_speakers(filter_history):
    is_kept = filter_history["state_part"].isin(
        [IMU_STATE_PART, CONFIRMED_SPEAKER_STATE_PART]
    )
    return filter_history[is_kept].reset_index(drop=True)


def transform_to_imu_frame(filter_history):
    """
    every row with the imu row of the same video frame (same timestamp_ns):
        p_local = R(q_IMU)^T (p - p_IMU)
        v_local = R(q_IMU)^T (v - v_IMU)
        q_local = q_IMU^* ⊗ q
    the imu row itself becomes p = 0, v = 0, q = identity, the bias columns stay as they are
    """
    imu_rows = filter_history[filter_history["state_part"] == IMU_STATE_PART]
    imu_row_index_per_frame = pd.Series(
        imu_rows.index, index=imu_rows["timestamp_ns"]
    )
    # for every row the index of the imu row of its frame
    imu_row_indices = imu_row_index_per_frame.loc[
        filter_history["timestamp_ns"]
    ].to_numpy()

    positions = filter_history[POSITION_COLUMNS].to_numpy()
    velocities = filter_history[VELOCITY_COLUMNS].to_numpy()
    quaternions = filter_history[ORIENTATION_COLUMNS].to_numpy()
    imu_positions = positions[imu_row_indices]
    imu_velocities = velocities[imu_row_indices]
    imu_quaternions = quaternions[imu_row_indices]

    local_positions = np.array(
        [
            R(imu_quaternion).T @ (position - imu_position)
            for imu_quaternion, imu_position, position in zip(
                imu_quaternions, imu_positions, positions
            )
        ]
    )
    local_velocities = np.array(
        [
            R(imu_quaternion).T @ (velocity - imu_velocity)
            for imu_quaternion, imu_velocity, velocity in zip(
                imu_quaternions, imu_velocities, velocities
            )
        ]
    )
    local_quaternions = np.array(
        [
            left_quat_matrix(quat_inv(imu_quaternion)) @ quaternion
            for imu_quaternion, quaternion in zip(imu_quaternions, quaternions)
        ]
    )

    local = filter_history.copy()
    local[POSITION_COLUMNS] = local_positions
    local[VELOCITY_COLUMNS] = local_velocities
    local[ORIENTATION_COLUMNS] = local_quaternions
    return local


def postprocess_filter_history(filter_history_file, pred_global_file, pred_local_file):
    filter_history = read_filter_history(filter_history_file)
    pred_global = remove_tentative_speakers(filter_history)
    pred_local = transform_to_imu_frame(pred_global)
    # same writing as save_filter_history (run_filter_on_recording.py)
    pred_global.to_csv(pred_global_file, index=False)
    pred_local.to_csv(pred_local_file, index=False)
    return pred_global
