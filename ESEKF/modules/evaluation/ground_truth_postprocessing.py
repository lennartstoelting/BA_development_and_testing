"""
Postprocessing of the preprocessed ground truth (scripts/ground_truth_preprocessing.py) for one filter run,
called by scripts/evaluation/data_postprocessing.py.

Both outputs keep the layout of the Motive export (all header rows, same column order, same number format),
and only keep the OptiTrack samples from the first to the last video frame of the filter run
("Total Exported Frames" in the header is set to the new number of samples):
    gt_global_aligned   gt_global moved and turned about z, so that at the first video frame after the
                        calibration the IMU (RB4) has the position and the yaw of the filter IMU state,
                        roll and pitch need no alignment, both frames are z up (gravity)
    gt_local            gt_local, otherwise unchanged (the IMU frame does not depend on the global frame)

    p_aligned = R_z(Δψ) (p - p_GT,0) + p_filter,0,   q_aligned = q_z(Δψ) ⊗ q,   Δψ = ψ_filter,0 - ψ_GT,0

The Frame and Time columns and the Capture Start Time stay as they are, the clock offset is only used here
to find the OptiTrack samples of the video frames.
"""

import csv
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import R, left_quat_matrix
from modules.evaluation.filter_result_postprocessing import IMU_STATE_PART

# Motive export: rows 0-7 are header rows, the data starts in row 8
# row 2: Type, row 3: Name, row 6: Rotation / Position, row 7: Frame, Time, X, Y, Z, W
MOTIVE_HEADER_ROWS = 8
MOTIVE_LINE_TERMINATOR = "\r\n"
QUATERNION_FORMAT = "{:.6f}"
POSITION_FORMAT = "{:.9f}"
IMU_RIGID_BODY_NAME = "Rigid Body 004"
ALIGNED_COORDINATE_SPACE = "Global aligned to filter start"

# Capture Start Time is the local time of the OptiTrack PC (24 h)
OPTITRACK_TIME_ZONE = ZoneInfo("Europe/Berlin")
# Neon clock - OptiTrack clock after the wall clock alignment [s],
# cross correlation of |omega| (gyro vs. RB4), fit_imu_to_rigid_body_rotation.py (17.12.)
CLOCK_OFFSET_SECONDS = {
    "2026-11-24-11-46-40_Kartenspiel": 0.126,
    "2026-11-24-12-08-11_Infostand": 0.136,
    "2026-11-24-12-15-41_Museum": 0.134,
    "2026-11-24-12-25-13_Bahnhofshalle": 0.112,
}
# OptiTrack runs at 120 Hz, the nearest sample is at most half a sample away
MAX_SAMPLE_TIME_DIFFERENCE_SECONDS = 1 / 120


# ---------------------------------------------------------------------------
# reading and writing, the file is kept as rows of strings, only the rigid body numbers change
# ---------------------------------------------------------------------------


def read_motive_file(file_path):
    with open(file_path, newline="") as file:
        return list(csv.reader(file))


def write_motive_file(rows, file_path):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", newline="") as file:
        csv.writer(file, lineterminator=MOTIVE_LINE_TERMINATOR).writerows(rows)


def rigid_body_columns(header):
    """rigid body name -> (quaternion columns w x y z, position columns x y z)"""
    types, names, kinds, axes = header[2], header[3], header[6], header[7]
    columns = {}
    for column_index, (column_type, name, kind, axis) in enumerate(
        zip(types, names, kinds, axes)
    ):
        if column_type == "Rigid Body":
            columns.setdefault(name, {})[(kind, axis)] = column_index
    return {
        name: (
            [rigid_body[("Rotation", axis)] for axis in "WXYZ"],
            [rigid_body[("Position", axis)] for axis in "XYZ"],
        )
        for name, rigid_body in columns.items()
    }


def column_values(data_rows, column_indices):
    """N x len(column_indices), empty cells (tracking gaps) -> NaN"""
    return np.array(
        [
            [float(row[index]) if row[index] else np.nan for index in column_indices]
            for row in data_rows
        ]
    )


def set_column_values(data_rows, column_indices, values, number_format):
    for row, row_values in zip(data_rows, values):
        for index, value in zip(column_indices, row_values):
            row[index] = "" if np.isnan(value) else number_format.format(value)


# ---------------------------------------------------------------------------
# time and yaw
# ---------------------------------------------------------------------------


def capture_start_seconds(header):
    """Capture Start Time as unix time [s]"""
    start_text = header[0][header[0].index("Capture Start Time") + 1].strip()
    start = datetime.strptime(start_text, "%Y-%m-%d %H.%M.%S.%f")
    return start.replace(tzinfo=OPTITRACK_TIME_ZONE).timestamp()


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


def time_in_optitrack(header, timestamp_ns, recording_name):
    """Neon timestamp [ns] -> OptiTrack Time [s] (seconds since the Capture Start Time)"""
    return timestamp_ns / 1e9 - (
        capture_start_seconds(header) + CLOCK_OFFSET_SECONDS[recording_name]
    )


def set_sample_count(header, sample_count):
    metadata_row = header[0]
    metadata_row[metadata_row.index("Total Exported Frames") + 1] = str(sample_count)


# ---------------------------------------------------------------------------
# postprocessing
# ---------------------------------------------------------------------------


def align_to_filter_start(header, data_rows, filter_start):
    """
    filter_start: (OptiTrack time [s], p, q) of the filter IMU state at the first video frame after the calibration,
    changes data_rows in place, returns Δψ [rad]
    """
    columns = rigid_body_columns(header)
    time_column = header[7].index("Time (Seconds)")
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
        set_column_values(data_rows, position_columns, aligned_positions, POSITION_FORMAT)
        set_column_values(
            data_rows, quaternion_columns, aligned_quaternions, QUATERNION_FORMAT
        )

    header[0][header[0].index("Coordinate Space") + 1] = ALIGNED_COORDINATE_SPACE
    return yaw_difference


def cut_to_filter_run(header, data_rows, first_time, last_time):
    """only the samples from the one nearest to first_time to the one nearest to last_time (OptiTrack time [s])"""
    time_column = header[7].index("Time (Seconds)")
    optitrack_time = column_values(data_rows, [time_column])[:, 0]
    first_sample = int(np.argmin(np.abs(optitrack_time - first_time)))
    last_sample = int(np.argmin(np.abs(optitrack_time - last_time)))
    cut_rows = data_rows[first_sample : last_sample + 1]
    set_sample_count(header, len(cut_rows))
    return cut_rows


def postprocess_ground_truth(
    gt_global_file,
    gt_local_file,
    gt_global_aligned_file,
    gt_local_cut_file,
    recording_name,
    pred_global,
):
    """pred_global: filter history without tentative speakers, its first and last imu row give the time span"""
    imu_rows = pred_global[pred_global["state_part"] == IMU_STATE_PART]
    first_imu_row, last_imu_row = imu_rows.iloc[0], imu_rows.iloc[-1]

    rows = read_motive_file(gt_global_file)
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
    write_motive_file(header + data_rows, gt_global_aligned_file)

    rows = read_motive_file(gt_local_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    data_rows = cut_to_filter_run(header, data_rows, first_time, last_time)
    write_motive_file(header + data_rows, gt_local_cut_file)

    return len(data_rows), np.rad2deg(yaw_difference)
