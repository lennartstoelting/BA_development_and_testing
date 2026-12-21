"""
Cost matrix between the ground truth heads and the predicted speakers, in long form (one row per pair),
global and local. For every recording of one version (prompted):

    read_only_data/pred_global_30hz.csv + gt_global_aligned.csv   -> evaluation/global/speaker_cost_matrix.csv
    read_only_data/pred_local_30hz.csv  + gt_local.csv            -> evaluation/local/speaker_cost_matrix.csv

One row per video frame, gt head (RB1-3, RB4 = IMU is left out) and confirmed speaker (pred files have no
tentative ones):
    frame, timestamp_ns, gt_time_difference [ms], gt_id, speaker_id, distance [m]
gt sample: the one with the nearest "Timestamp (ns)" to the video frame (nearest_samples in eval_helper_funcs.py),
distance = ||p_pred - p_gt|| (euclidean, the only cost for now).

Not in the table (no pair): frames without any confirmed speaker and gt heads in a tracking gap.
The matrix of one frame:   rows.pivot(index="gt_id", columns="speaker_id", values="distance [m]")
Local distances differ from the global ones: pred_local is relative to the estimated IMU pose,
gt_local to the true one.
"""

import numpy as np
import pandas as pd

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.evaluation.eval_helper_funcs import nearest_samples, position_error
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
# rigid body name -> gt_id, RB4 is the IMU, not a speaker
GT_HEADS = {
    "Rigid Body 001": "RB1",
    "Rigid Body 002": "RB2",
    "Rigid Body 003": "RB3",
}
TIMESTAMP_COLUMN_NAME = "Timestamp (ns)"


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def read_speaker_prediction(pred_file):
    """
    frame timestamps [ns] (one per video frame, from the imu rows, frame = index)
    and the speaker rows (timestamp_ns, speaker_id, position columns)
    """
    pred = read_filter_history(pred_file)
    frame_timestamps = pred.loc[
        pred["state_part"] == IMU_STATE_PART, "timestamp_ns"
    ].to_numpy(dtype=np.int64)
    speaker_rows = pred[pred["state_part"] == CONFIRMED_SPEAKER_STATE_PART]
    return frame_timestamps, speaker_rows


def read_gt_heads(gt_file):
    """timestamps [ns] (M,) and {gt_id: positions (M x 3), NaN in tracking gaps}"""
    rows = read_motive_file(gt_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    timestamp_column = header[7].index(TIMESTAMP_COLUMN_NAME)
    columns = rigid_body_columns(header)
    timestamps = np.array([int(row[timestamp_column]) for row in data_rows], dtype=np.int64)
    head_positions = {
        gt_id: column_values(data_rows, columns[name][1])  # [1]: position columns
        for name, gt_id in GT_HEADS.items()
    }
    return timestamps, head_positions


# ---------------------------------------------------------------------------
# cost table
# ---------------------------------------------------------------------------


def cost_table(frame_timestamps, speaker_rows, gt_timestamps, head_positions):
    """one row per (frame, gt head, speaker), pairs with a gt head in a tracking gap are dropped"""
    samples = nearest_samples(gt_timestamps, frame_timestamps)
    frame_of_timestamp = pd.Series(
        np.arange(len(frame_timestamps)), index=frame_timestamps
    )
    frames = frame_of_timestamp.loc[speaker_rows["timestamp_ns"]].to_numpy()
    speaker_positions = speaker_rows[get_def("imu position")["dims"]].to_numpy(dtype=float)

    tables = []
    for gt_id, gt_positions in head_positions.items():
        _, distances = position_error(speaker_positions, gt_positions[samples[frames]])
        tables.append(
            pd.DataFrame(
                {
                    "frame": frames,
                    "timestamp_ns": speaker_rows["timestamp_ns"].to_numpy(),
                    "gt_time_difference [ms]": (
                        gt_timestamps[samples[frames]] - speaker_rows["timestamp_ns"].to_numpy()
                    )
                    / 1e6,
                    "gt_id": gt_id,
                    "speaker_id": speaker_rows["speaker_id"].to_numpy(),
                    "distance [m]": distances,
                }
            )
        )
    table = pd.concat(tables).dropna(subset=["distance [m]"])
    return table.sort_values(["frame", "gt_id", "speaker_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def write_cost_matrix(recording_dir, frame_of_reference):
    """one recording, one frame of reference, :return: summary line for the console"""
    pred_file_name, gt_file_name = PRED_AND_GT_FILES[frame_of_reference]
    table = cost_table(
        *read_speaker_prediction(data_file(recording_dir, pred_file_name)),
        *read_gt_heads(data_file(recording_dir, gt_file_name)),
    )
    output_file = (
        recording_dir
        / EVALUATION_DIR_NAME
        / frame_of_reference
        / SPEAKER_COST_MATRIX_FILE_NAME
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file, index=False)
    return (
        f"{recording_dir.name} {frame_of_reference}: {len(table)} pairs in "
        f"{table['frame'].nunique()} frames"
    )


def write_cost_matrices_of_version(version_dir):
    """every recording of version_dir, global and local, one after the other, no prompts"""
    for recording_dir in filter_runs(version_dir):
        for frame_of_reference in PRED_AND_GT_FILES:
            print(write_cost_matrix(recording_dir, frame_of_reference))
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_cost_matrices_of_version(version_dir)


if __name__ == "__main__":
    main()
