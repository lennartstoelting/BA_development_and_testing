"""
Ground truth postprocessing: brings the preprocessed ground truth (preprocess_ground_truth.py) into the
time span, the clock and the global frame of every filter run of one version.
Runs after scripts/batch_runs_in_parallel/batch_run_filter.py, only the version is asked for.

out/version results/<version>/<recording name>/data/
    filter_history_30hz_<length>s.csv     from the batch run (input, only its imu rows are used:
                                          time span and IMU state at the first video frame after the calibration)
    gt_global_aligned_<length>s.csv       gt_global moved and turned about z, so that at the first video frame
                                          after the calibration the IMU (RB4) has the position and the yaw of the
                                          filter IMU state (roll and pitch need no alignment, both frames are z up)
    gt_local_<length>s.csv                gt_local, otherwise unchanged (the IMU frame does not depend on the
                                          global frame)

    p_aligned = R_z(Δψ) (p - p_GT,0) + p_filter,0,   q_aligned = q_z(Δψ) ⊗ q,   Δψ = ψ_filter,0 - ψ_GT,0

Both outputs keep the layout of the Motive export (all header rows, same column order, same number format), and
- only keep the OptiTrack samples from the first to the last video frame of the filter run
  ("Total Exported Frames" in the header is set to the new number of samples)
- get one extra column "Timestamp (ns)" right after "Time (Seconds)": the Neon timestamp of every sample
  (clock offset of the recording, modules/evaluation/optitrack_to_neon_clock_sync.py), so later scripts can match ground truth and
  predictions by timestamp_ns without knowing about the clocks. Frame, Time and Capture Start Time stay as they are.

Independent of postprocess_filter_results.py (the imu rows of the filter history and of pred_global are the same),
the two can run in any order.
"""

import numpy as np

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    GT_GLOBAL_ALIGNED_FILE_NAME,
    GT_GLOBAL_FILE_NAME,
    GT_LOCAL_FILE_NAME,
    PREPROCESSED_GROUND_TRUTH_DIR,
    VERSION_RESULTS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import R, left_quat_matrix
from modules.evaluation.optitrack_to_neon_clock_sync import neon_timestamp_ns, time_in_optitrack
from modules.evaluation.extract_optitrack_data_ignoring_header_info import (
    MOTIVE_HEADER_ROWS,
    column_values,
    read_motive_file,
    rigid_body_columns,
    set_column_values,
    write_motive_file,
)
from modules.evaluation.find_and_read_filter_runs_of_version import (
    FILTER_HISTORY_STEM,
    IMU_STATE_PART,
    data_file,
    filter_runs,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

QUATERNION_FORMAT = "{:.6f}"
POSITION_FORMAT = "{:.9f}"
IMU_RIGID_BODY_NAME = "Rigid Body 004"
ALIGNED_COORDINATE_SPACE = "Global aligned to filter start"
TIME_COLUMN_NAME = "Time (Seconds)"
TIMESTAMP_COLUMN_NAME = "Timestamp (ns)"
# OptiTrack runs at 120 Hz, the nearest sample is at most half a sample away
MAX_SAMPLE_TIME_DIFFERENCE_SECONDS = 1 / 120


# ---------------------------------------------------------------------------
# time and yaw
# ---------------------------------------------------------------------------


def nearest_tracked_sample(optitrack_time, imu_positions, target_time):
    """index of the OptiTrack sample closest to target_time [s] in which the IMU (RB4) is tracked"""
    time_differences = np.abs(optitrack_time - target_time)
    time_differences[np.isnan(imu_positions).any(axis=1)] = np.inf
    sample = int(np.argmin(time_differences))
    assert (
        time_differences[sample] <= MAX_SAMPLE_TIME_DIFFERENCE_SECONDS
    ), f"no tracked OptiTrack sample within {MAX_SAMPLE_TIME_DIFFERENCE_SECONDS:.4f} s of the first video frame"
    return sample


def yaw(q):
    """
    heading of the viewing direction (body y axis) in the horizontal plane,
    same sign as a rotation about z: R_z(ψ) [0, 1, 0] = [-sin ψ, cos ψ, 0]
    """
    forward = R(q)[:, 1]
    return np.arctan2(-forward[0], forward[1])


def rotation_about_z(angle):
    rotation_matrix = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    quaternion = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    return rotation_matrix, quaternion


def set_sample_count(header, sample_count):
    metadata_row = header[0]
    metadata_row[metadata_row.index("Total Exported Frames") + 1] = str(sample_count)


# ---------------------------------------------------------------------------
# postprocessing steps
# ---------------------------------------------------------------------------


def cut_to_filter_run(header, data_rows, first_time, last_time):
    """only the samples from the one nearest to first_time to the one nearest to last_time (OptiTrack time [s])"""
    time_column = header[7].index(TIME_COLUMN_NAME)
    optitrack_time = column_values(data_rows, [time_column])[:, 0]
    first_sample = int(np.argmin(np.abs(optitrack_time - first_time)))
    last_sample = int(np.argmin(np.abs(optitrack_time - last_time)))
    cut_rows = data_rows[first_sample : last_sample + 1]
    set_sample_count(header, len(cut_rows))
    return cut_rows


def align_to_filter_start(header, data_rows, filter_start):
    """
    filter_start: (OptiTrack time [s], p, q) of the filter IMU state at the first video frame after the calibration,
    changes data_rows in place, returns Δψ [rad]
    """
    columns = rigid_body_columns(header)
    time_column = header[7].index(TIME_COLUMN_NAME)
    optitrack_time = column_values(data_rows, [time_column])[:, 0]

    filter_start_time, filter_position, filter_quaternion = filter_start
    imu_quaternion_columns, imu_position_columns = columns[IMU_RIGID_BODY_NAME]
    imu_positions = column_values(data_rows, imu_position_columns)
    start_sample = nearest_tracked_sample(
        optitrack_time, imu_positions, filter_start_time
    )
    gt_start_position = imu_positions[start_sample]
    gt_start_quaternion = column_values(
        [data_rows[start_sample]], imu_quaternion_columns
    )[0]

    yaw_difference = yaw(filter_quaternion) - yaw(gt_start_quaternion)
    yaw_rotation_matrix, yaw_quaternion = rotation_about_z(yaw_difference)

    for quaternion_columns, position_columns in columns.values():
        positions = column_values(data_rows, position_columns)
        quaternions = column_values(data_rows, quaternion_columns)
        aligned_positions = (
            positions - gt_start_position
        ) @ yaw_rotation_matrix.T + filter_position
        aligned_quaternions = quaternions @ left_quat_matrix(yaw_quaternion).T
        set_column_values(
            data_rows, position_columns, aligned_positions, POSITION_FORMAT
        )
        set_column_values(
            data_rows, quaternion_columns, aligned_quaternions, QUATERNION_FORMAT
        )

    header[0][header[0].index("Coordinate Space") + 1] = ALIGNED_COORDINATE_SPACE
    return yaw_difference


def add_timestamp_column(header, data_rows, recording_name):
    """
    inserts TIMESTAMP_COLUMN_NAME right after the Time column (in place): Neon timestamp [ns] of every sample,
    header rows 2-6 get an empty cell there, the empty header row 1 and the metadata row 0 stay as they are
    """
    time_column = header[7].index(TIME_COLUMN_NAME)
    optitrack_time = column_values(data_rows, [time_column])[:, 0]
    timestamps = neon_timestamp_ns(header, optitrack_time, recording_name)
    for row in header[2:7]:
        if row:
            row.insert(time_column + 1, "")
    header[7].insert(time_column + 1, TIMESTAMP_COLUMN_NAME)
    for row, timestamp in zip(data_rows, timestamps):
        row.insert(time_column + 1, str(timestamp))


def postprocess_ground_truth_run(recording_dir, section_length_seconds):
    recording_name = recording_dir.name
    filter_history_file = data_file(
        recording_dir, FILTER_HISTORY_FILE_NAME, section_length_seconds
    )
    print(f"{recording_name}, {filter_history_file.name}")

    # time span and start state of the filter run, from its imu rows
    filter_history = read_filter_history(filter_history_file)
    imu_rows = filter_history[filter_history["state_part"] == IMU_STATE_PART]
    first_imu_row, last_imu_row = imu_rows.iloc[0], imu_rows.iloc[-1]

    ground_truth_dir = PREPROCESSED_GROUND_TRUTH_DIR / recording_name

    # global: cut, align, timestamps
    rows = read_motive_file(ground_truth_dir / GT_GLOBAL_FILE_NAME)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    first_time = time_in_optitrack(
        header, int(first_imu_row["timestamp_ns"]), recording_name
    )
    last_time = time_in_optitrack(
        header, int(last_imu_row["timestamp_ns"]), recording_name
    )
    filter_start = (
        first_time,
        first_imu_row[get_def("imu position")["dims"]].to_numpy(dtype=float),
        first_imu_row[get_def("imu orientation")["dims"]].to_numpy(dtype=float),
    )
    data_rows = cut_to_filter_run(header, data_rows, first_time, last_time)
    yaw_difference = align_to_filter_start(header, data_rows, filter_start)
    add_timestamp_column(header, data_rows, recording_name)
    write_motive_file(
        header + data_rows,
        data_file(recording_dir, GT_GLOBAL_ALIGNED_FILE_NAME, section_length_seconds),
    )

    # local: cut, timestamps
    rows = read_motive_file(ground_truth_dir / GT_LOCAL_FILE_NAME)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    data_rows = cut_to_filter_run(header, data_rows, first_time, last_time)
    add_timestamp_column(header, data_rows, recording_name)
    write_motive_file(
        header + data_rows,
        data_file(recording_dir, GT_LOCAL_FILE_NAME, section_length_seconds),
    )

    print(
        f"  saved gt_global_aligned and gt_local ({len(data_rows)} OptiTrack samples, "
        f"yaw turned by {np.rad2deg(yaw_difference):.1f} deg)"
    )


def postprocess_ground_truth_of_version(version_dir):
    """every filter run of version_dir, no prompts, can be called from a script that bundles all steps"""
    runs = filter_runs(version_dir)
    if not runs:
        print(f"no {FILTER_HISTORY_STEM}*.csv in any data folder of this version")
        return
    for recording_dir, section_length_seconds in runs:
        postprocess_ground_truth_run(recording_dir, section_length_seconds)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    postprocess_ground_truth_of_version(version_dir)


if __name__ == "__main__":
    main()
