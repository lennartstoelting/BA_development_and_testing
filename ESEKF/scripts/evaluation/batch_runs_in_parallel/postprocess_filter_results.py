"""
Filter result postprocessing: runs after scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py,
only the version is asked for, the filter history of every recording of that version is postprocessed.

The filter history has one block per video frame: one imu row, then one row per speaker.
Both outputs keep its layout (same columns, one block per video frame),
the tentative speakers are removed, they never count as a prediction:

out/version results/<version>/<recording name>/read_only_data/
    filter_history_30hz.csv     from the batch run (input)
    pred_global_30hz.csv        filter history without the tentative speakers
    pred_local_30hz.csv         the same, but every row in the IMU frame of its video frame
                                (IMU at the origin)

Independent of postprocess_ground_truth.py, the two can run in any order.
"""

import numpy as np
import pandas as pd

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    PRED_GLOBAL_FILE_NAME,
    PRED_LOCAL_FILE_NAME,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import R, left_quat_matrix, quat_inv
from modules.evaluation.find_and_read_filter_runs_of_version import (
    CONFIRMED_SPEAKER_STATE_PART,
    IMU_STATE_PART,
    data_file,
    filter_runs,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

# speaker rows use the same columns as the imu row (p, v, q), the bias columns stay empty
POSITION_COLUMNS = get_def("imu position")["dims"]
VELOCITY_COLUMNS = get_def("imu velocity")["dims"]
ORIENTATION_COLUMNS = get_def("imu orientation")["dims"]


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


def postprocess_filter_run(recording_dir):
    filter_history_file = data_file(recording_dir, FILTER_HISTORY_FILE_NAME)
    print(f"{recording_dir.name}, {filter_history_file.name}")
    pred_global = remove_tentative_speakers(read_filter_history(filter_history_file))
    pred_local = transform_to_imu_frame(pred_global)
    # same writing as save_filter_history (run_filter_on_recording.py)
    pred_global.to_csv(
        data_file(recording_dir, PRED_GLOBAL_FILE_NAME),
        index=False,
    )
    pred_local.to_csv(
        data_file(recording_dir, PRED_LOCAL_FILE_NAME),
        index=False,
    )
    print("  saved pred_global and pred_local")


def postprocess_filter_results(version_dir):
    """every filter run of version_dir, no prompts, can be called from a script that bundles all steps"""
    recording_dirs = filter_runs(version_dir)
    if not recording_dirs:
        print(f"no {FILTER_HISTORY_FILE_NAME} in any recording folder of this version")
        return
    for recording_dir in recording_dirs:
        postprocess_filter_run(recording_dir)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    postprocess_filter_results(version_dir)


if __name__ == "__main__":
    main()
