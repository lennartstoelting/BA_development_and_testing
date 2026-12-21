"""
Errors of every ground truth entity (IMU = RB4 and the heads RB1-3) per video frame, global and local,
the table the RMSE is computed from later. For every recording of one version (prompted):

    evaluation/<global|local>/speaker_cost_matrix.csv   (create_cost_matrix_in_long_form.py, run that first)
    read_only_data/pred_global_30hz.csv + gt_global_aligned.csv  -> evaluation/global/error_per_entity.csv
    read_only_data/pred_local_30hz.csv  + gt_local.csv           -> evaluation/local/error_per_entity.csv

Four rows per video frame (RB1, RB2, RB3, RB4), gt sample: nearest "Timestamp (ns)" to the video frame.

    RB4 (IMU)       filter_id -1, matched, errors against the filter IMU state
                    (local: always ~0, a failsafe for the transformations)
    RB1-3 (heads)   matching per frame: Hungarian (scipy linear_sum_assignment) on the cost matrix,
                    gating before the assignment with Big-M: costs d > MATCH_DISTANCE_MAX_METERS are set to BIG_M,
                    pairs that still end up with BIG_M are dropped (as the face assignment in the filter),
                    MATCH_DISTANCE_MAX_METERS = d_max of the HOTA similarity S = max(0, 1 - d / d_max)

    match_status    filter_id                      errors (pred - gt)
    matched         matched speaker (-1: IMU)      all, only these rows are true positives (RMSE)
    unmatched       nearest speaker of the frame   x, y, z, euclid distance against the nearest speaker
                    (empty if the frame has none)  and azimuth / elevation against the nearest speaker
                                                   (to see the drift), orientation angles NaN
    gt_not_tracked  empty                          NaN (RB in a tracking gap)

Errors as in eval_helper_funcs.py: e = p_pred - p_gt, ||e||, yaw / pitch / roll (Z-X'-Y'', wrapped),
the total rotation angle α of Δq = q_gt^* ⊗ q_pred
and azimuth / elevation error of the speaker seen from the IMU (heads only, RB4 NaN,
pred in the estimated IMU frame, gt in the RB4 frame).
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.evaluation.eval_helper_funcs import (
    direction_error,
    nearest_samples,
    orientation_error,
    position_error,
)
from modules.evaluation.extract_optitrack_data_ignoring_header_info import (
    MOTIVE_HEADER_ROWS,
    column_values,
    read_motive_file,
    rigid_body_columns,
)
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

SPEAKER_COST_MATRIX_FILE_NAME = "speaker_cost_matrix.csv"
ERROR_PER_ENTITY_FILE_NAME = "error_per_entity.csv"
MATCH_DISTANCE_MAX_METERS = 0.5
BIG_M = 1e6
# rigid body name -> gt_id
GT_ENTITIES = {
    "Rigid Body 001": "RB1",
    "Rigid Body 002": "RB2",
    "Rigid Body 003": "RB3",
    "Rigid Body 004": "RB4",
}
IMU_GT_ID = "RB4"
IMU_FILTER_ID = -1  # speaker ids start at 0
TIMESTAMP_COLUMN_NAME = "Timestamp (ns)"


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def read_prediction(pred_file):
    """
    frame timestamps [ns] (one per video frame, from the imu rows, frame = index)
    and {(timestamp_ns, filter_id): (position (3,), quaternion (4,))} of the IMU (filter_id -1)
    and the confirmed speakers
    """
    pred = read_filter_history(pred_file)
    pred = pred[pred["state_part"].isin([IMU_STATE_PART, CONFIRMED_SPEAKER_STATE_PART])]
    frame_timestamps = pred.loc[
        pred["state_part"] == IMU_STATE_PART, "timestamp_ns"
    ].to_numpy(dtype=np.int64)
    filter_ids = pred["speaker_id"].fillna(IMU_FILTER_ID).astype(int)
    positions = pred[get_def("imu position")["dims"]].to_numpy(dtype=float)
    quaternions = pred[get_def("imu orientation")["dims"]].to_numpy(dtype=float)
    states = {
        (int(timestamp), filter_id): (position, quaternion)
        for timestamp, filter_id, position, quaternion in zip(
            pred["timestamp_ns"], filter_ids, positions, quaternions
        )
    }
    return frame_timestamps, states


def read_ground_truth(gt_file):
    """timestamps [ns] (M,) and {gt_id: (positions (M x 3), quaternions (M x 4))}, NaN in tracking gaps"""
    rows = read_motive_file(gt_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    timestamp_column = header[7].index(TIMESTAMP_COLUMN_NAME)
    columns = rigid_body_columns(header)
    timestamps = np.array([int(row[timestamp_column]) for row in data_rows], dtype=np.int64)
    poses = {}
    for name, gt_id in GT_ENTITIES.items():
        quaternion_columns, position_columns = columns[name]
        poses[gt_id] = (
            column_values(data_rows, position_columns),
            column_values(data_rows, quaternion_columns),
        )
    return timestamps, poses


# ---------------------------------------------------------------------------
# matching (heads only)
# ---------------------------------------------------------------------------


def match_frame(frame_costs):
    """
    frame_costs: rows of the cost table of one frame
    :return: {gt_id: matched speaker_id}, {gt_id: nearest speaker_id}
    """
    # long form -> matrix (rows gt_ids, columns speaker_ids), pairs missing in the table stay inf
    gt_ids, gt_indices = np.unique(frame_costs["gt_id"].to_numpy(), return_inverse=True)
    speaker_ids, speaker_indices = np.unique(frame_costs["speaker_id"].to_numpy(), return_inverse=True)
    distances = np.full((len(gt_ids), len(speaker_ids)), np.inf)
    distances[gt_indices, speaker_indices] = frame_costs["distance [m]"].to_numpy()

    nearest = {
        gt_id: int(speaker_ids[np.argmin(row)]) for gt_id, row in zip(gt_ids, distances)
    }

    gated_costs = np.where(distances > MATCH_DISTANCE_MAX_METERS, BIG_M, distances)
    row_indices, column_indices = linear_sum_assignment(gated_costs)
    matched = {
        gt_ids[row]: int(speaker_ids[column])
        for row, column in zip(row_indices, column_indices)
        if gated_costs[row, column] < BIG_M
    }
    return matched, nearest


# ---------------------------------------------------------------------------
# error table
# ---------------------------------------------------------------------------


def error_per_entity_table(cost_table, frame_timestamps, states, gt_timestamps, gt_poses):
    samples = nearest_samples(gt_timestamps, frame_timestamps)
    costs_per_frame = dict(tuple(cost_table.groupby("frame")))
    no_state = (np.full(3, np.nan), np.full(4, np.nan))

    # rows without errors, the pred and gt pose of every row are collected for the errors afterwards
    rows, pred_positions, pred_quaternions, gt_positions_of_rows, gt_quaternions_of_rows = [], [], [], [], []
    # IMU pose of the frame of every row (pred: filter IMU state, gt: RB4), for azimuth and elevation
    imu_pred_poses, imu_gt_poses = [], []
    for frame, (timestamp, sample) in enumerate(zip(frame_timestamps, samples)):
        if frame in costs_per_frame:
            matched, nearest = match_frame(costs_per_frame[frame])
        else:
            matched, nearest = {}, {}
        matched[IMU_GT_ID] = IMU_FILTER_ID
        imu_pred_pose = states[(int(timestamp), IMU_FILTER_ID)]
        imu_gt_pose = (gt_poses[IMU_GT_ID][0][sample], gt_poses[IMU_GT_ID][1][sample])

        for gt_id, (gt_positions, gt_quaternions) in gt_poses.items():
            p_gt, q_gt = gt_positions[sample], gt_quaternions[sample]
            if np.isnan(p_gt).any():
                match_status, filter_id = "gt_not_tracked", None
            elif gt_id in matched:
                match_status, filter_id = "matched", matched[gt_id]
            else:
                match_status, filter_id = "unmatched", nearest.get(gt_id)
            p_pred, q_pred = no_state if filter_id is None else states[(int(timestamp), filter_id)]

            rows.append(
                {
                    "frame": frame,
                    "timestamp_ns": timestamp,
                    "gt_time_difference [ms]": (gt_timestamps[sample] - timestamp) / 1e6,
                    "gt_id": gt_id,
                    "filter_id": filter_id,
                    "match_status": match_status,
                }
            )
            pred_positions.append(p_pred)
            pred_quaternions.append(q_pred)
            gt_positions_of_rows.append(p_gt)
            gt_quaternions_of_rows.append(q_gt)
            imu_pred_poses.append(imu_pred_pose)
            imu_gt_poses.append(imu_gt_pose)

    table = pd.DataFrame(rows)
    table["filter_id"] = table["filter_id"].astype("Int64")

    # errors of all rows at once, NaN where pred or gt is NaN (gt_not_tracked, unmatched without speaker)
    position_errors, distance_errors = position_error(
        np.array(pred_positions), np.array(gt_positions_of_rows)
    )
    euler_errors, angle_errors = orientation_error(
        np.array(pred_quaternions), np.array(gt_quaternions_of_rows)
    )
    table["x_error [m]"] = position_errors[:, 0]
    table["y_error [m]"] = position_errors[:, 1]
    table["z_error [m]"] = position_errors[:, 2]
    table["euclid_distance_error [m]"] = distance_errors
    table["yaw_error [deg]"] = np.rad2deg(euler_errors[:, 0])
    table["pitch_error [deg]"] = np.rad2deg(euler_errors[:, 1])
    table["roll_error [deg]"] = np.rad2deg(euler_errors[:, 2])
    table["angle_error [deg]"] = np.rad2deg(angle_errors)
    azimuth_errors, elevation_errors = direction_error(
        np.array(pred_positions),
        np.array([position for position, _ in imu_pred_poses]),
        np.array([quaternion for _, quaternion in imu_pred_poses]),
        np.array(gt_positions_of_rows),
        np.array([position for position, _ in imu_gt_poses]),
        np.array([quaternion for _, quaternion in imu_gt_poses]),
    )
    table["azimuth_error [deg]"] = np.rad2deg(azimuth_errors)
    table["elevation_error [deg]"] = np.rad2deg(elevation_errors)

    # unmatched: only the position errors against the nearest speaker (drift), no angles
    # (azimuth and elevation come from positions, so they stay, like x, y, z)
    angle_columns = ["yaw_error [deg]", "pitch_error [deg]", "roll_error [deg]", "angle_error [deg]"]
    table.loc[table["match_status"] == "unmatched", angle_columns] = np.nan
    # IMU (RB4): no direction from the IMU to itself
    table.loc[table["gt_id"] == IMU_GT_ID, ["azimuth_error [deg]", "elevation_error [deg]"]] = np.nan
    return table


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def write_error_per_entity_table(recording_dir, frame_of_reference):
    """one recording, one frame of reference, :return: summary line for the console"""
    pred_file_name, gt_file_name = PRED_AND_GT_FILES[frame_of_reference]
    evaluation_dir = recording_dir / EVALUATION_DIR_NAME / frame_of_reference
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    cost_file = evaluation_dir / SPEAKER_COST_MATRIX_FILE_NAME
    if not cost_file.is_file():
        return (
            f"{recording_dir.name} {frame_of_reference}: no {SPEAKER_COST_MATRIX_FILE_NAME}, "
            "run create_cost_matrix_in_long_form.py first"
        )
    table = error_per_entity_table(
        pd.read_csv(cost_file),
        *read_prediction(data_file(recording_dir, pred_file_name)),
        *read_ground_truth(data_file(recording_dir, gt_file_name)),
    )
    table.to_csv(evaluation_dir / ERROR_PER_ENTITY_FILE_NAME, index=False)
    return (
        f"{recording_dir.name} {frame_of_reference}: "
        f"{table.groupby('gt_id')['match_status'].value_counts().unstack(fill_value=0).to_dict('index')}"
    )


def write_error_per_entity_tables_of_version(version_dir):
    """every recording of version_dir, global and local, one process each, no prompts"""
    # one process per recording and frame of reference
    jobs = [
        (recording_dir, frame_of_reference)
        for recording_dir in filter_runs(version_dir)
        for frame_of_reference in PRED_AND_GT_FILES
    ]
    with ProcessPoolExecutor(max_workers=len(jobs)) as executor:
        running_jobs = [executor.submit(write_error_per_entity_table, *job) for job in jobs]
        # same order as jobs, waits until every process is finished
        for running in running_jobs:
            print(running.result())
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_error_per_entity_tables_of_version(version_dir)


if __name__ == "__main__":
    main()
