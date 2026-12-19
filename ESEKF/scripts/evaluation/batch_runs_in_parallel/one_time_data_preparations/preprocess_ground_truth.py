"""
summary:
cleans up the optitrack ground truth data
- remove unlabeled markers
- millimeter to meters
- axis convention
- tiny measurerment offset and rotation correction
- create gt_local

long version

Ground truth preprocessing: turns the raw OptiTrack (Motive) exports into the ground truth
that all evaluation scripts work with.
Ideally this only has to run once, the results do not depend on the filter version.

Reads the unmodified export "OptiTrack Take <date> <time> AM/PM.csv" of every recording in RECORDINGS_DIR
and writes PREPROCESSED_GROUND_TRUTH_DIR/<recording name>/ with two files:
    gt_global.csv   all rigid bodies in the global (OptiTrack) frame
    gt_local.csv    all rigid bodies in the IMU frame of the same sample (RB4 = IMU at the origin)

Both files keep the layout of the Motive export (all header rows, same column order, Rotation X Y Z W,
Position X Y Z, empty cells for tracking gaps), only the numbers change:
- only RB1-4 are kept, the unlabeled markers and the single rigid body markers are dropped
- millimeters -> meters ("Length Units" in the header row says Meters)
- axis conventions: Motive is y up, the base convention is x right, y forward, z up,
  for the global frame and for the body axes of every rigid body (y = viewing direction of the face)
- RB4 pose -> actual IMU pose, one constant rotation and one constant offset (in RB4 / IMU body axes),
  fitted to OptiTrack head markers clicked in the scene video (claude tests/marker_click_fit.py),
  independent of the IMU data and of the face detection, see RIGID_BODY_TO_IMU_OFFSET
  the head pivots (RB1-3) are left as they are (they sit ~2-6 cm in front of the nose tip)
- gt_local.csv: every sample transformed so that the IMU is the origin
- p_local = R(q_IMU)^T (p - p_IMU),   q_local = q_IMU^* ⊗ q

Not done here: the clock offset between Neon and OptiTrack (~110-140 ms, different per recording),
that happens in the evaluation.
"""

import csv
import re

import numpy as np
import pandas as pd

from esekf_config import PREPROCESSED_GROUND_TRUTH_DIR, RECORDINGS_DIR
from modules.definitions.helper_funcs import (
    Timer,
    left_quat_matrix,
    quat_from_axis_angle,
    quat_inv,
    R,
)
from modules.filter_runtime.recording_selection import find_recording_dirs

# e.g. "OptiTrack Take 2026-11-24 11.46.40 AM.csv"
OPTITRACK_FILE_PATTERN = re.compile(r"^OptiTrack Take .* (AM|PM)\.csv$")

# Motive export: rows 0-7 are header rows, the data starts in row 8
# row 2: Type ("Rigid Body", "Marker", ...), row 3: Name, row 6: Rotation / Position, row 7: Frame, Time, X, Y, Z, W
MOTIVE_HEADER_ROWS = 8
RIGID_BODY_NAMES = [
    "Rigid Body 001",
    "Rigid Body 002",
    "Rigid Body 003",
    "Rigid Body 004",
]

# ---------------------------------------------------------------------------
# fetching and reading tables from recording folder
# ---------------------------------------------------------------------------


def find_optitrack_file(recording_dir):
    matches = [
        path
        for path in recording_dir.iterdir()
        if OPTITRACK_FILE_PATTERN.match(path.name)
    ]
    assert (
        len(matches) == 1
    ), f"expected exactly one unmodified OptiTrack export in {recording_dir}, found {len(matches)}"
    return matches[0]


def read_motive_header(optitrack_path):
    """the first MOTIVE_HEADER_ROWS rows of the export, each as a list of strings"""
    with open(optitrack_path, newline="") as file:
        reader = csv.reader(file)
        return [next(reader) for _ in range(MOTIVE_HEADER_ROWS)]


def rigid_body_columns(header):
    """(rigid body name, "Rotation" / "Position", axis) -> column index, only RB1-4 (no unlabeled markers)"""
    types, names, kinds, axes = header[2], header[3], header[6], header[7]
    return {
        (name, kind, axis): column_index
        for column_index, (column_type, name, kind, axis) in enumerate(
            zip(types, names, kinds, axes)
        )
        if column_type == "Rigid Body" and name in RIGID_BODY_NAMES
    }


def read_rigid_bodies(optitrack_path):
    """
    reads only the frame, time and rigid body columns, the unlabeled markers are never loaded
    (the raw export is ~700 MB, almost all of it markers)

    :return: header (list of rows), frames (N,), time [s] (N,),
             {rigid body name: (quaternions in Motive frame (N x 4, w x y z), positions in Motive frame [mm] (N x 3))}
    """
    header = read_motive_header(optitrack_path)
    columns = rigid_body_columns(header)
    frame_column = header[7].index("Frame")
    time_column = header[7].index("Time (Seconds)")

    data = pd.read_csv(
        optitrack_path,
        skiprows=MOTIVE_HEADER_ROWS,
        header=None,
        usecols=[frame_column, time_column, *columns.values()],
    )
    frames = data[frame_column].to_numpy(dtype=np.int64)
    time = data[time_column].to_numpy(dtype=float)

    rigid_bodies = {}
    for name in RIGID_BODY_NAMES:
        quaternion_columns = [columns[(name, "Rotation", axis)] for axis in "WXYZ"]
        position_columns = [columns[(name, "Position", axis)] for axis in "XYZ"]
        rigid_bodies[name] = (
            data[quaternion_columns].to_numpy(dtype=float),
            data[position_columns].to_numpy(dtype=float),
        )
    return header, frames, time, rigid_bodies


# ---------------------------------------------------------------------------
# unit and convention conversion
# ---------------------------------------------------------------------------


MILLIMETERS_TO_METERS = 1e-3

# world: Motive is y up, base is z up (x right, y forward)
# p_base = C p_Motive, C = rotation of +90 deg about x
MOTIVE_TO_BASE_WORLD = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
Q_MOTIVE_TO_BASE_WORLD = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])

# body axes: Motive rigid bodies are x forward, y up, z right, base are x right, y forward, z up
# columns of B = base body axes expressed in Motive body axes, rotation of -120 deg about (1, 1, 1)
BASE_BODY_TO_MOTIVE_BODY = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
Q_BASE_BODY_TO_MOTIVE_BODY = np.array([0.5, -0.5, -0.5, -0.5])


def convert_to_base_conventions(rigid_bodies):
    """
    positions: mm -> m and Motive world -> base world
        p_base = C p_Motive
    orientations: world and body axes both change
        R_base = C R_Motive B   <=>   q_base = q_C ⊗ q_Motive ⊗ q_B
    rows with tracking gaps (NaN) stay NaN
    """
    converted = {}
    for name, (quaternions_motive, positions_motive_mm) in rigid_bodies.items():
        positions = MILLIMETERS_TO_METERS * positions_motive_mm @ MOTIVE_TO_BASE_WORLD.T
        quaternions = np.array(
            [
                left_quat_matrix(left_quat_matrix(Q_MOTIVE_TO_BASE_WORLD) @ quaternion)
                @ Q_BASE_BODY_TO_MOTIVE_BODY
                for quaternion in quaternions_motive
            ]
        )
        converted[name] = (quaternions, positions)
    return converted


# ---------------------------------------------------------------------------
# correct the falsey orientation of RB4
# ---------------------------------------------------------------------------

IMU_RIGID_BODY_NAME = "Rigid Body 004"

# RB4 is not aligned with the IMU: constant rotation IMU body -> RB4 body (base conventions), R_IMU = R_RB4 R_corr.
# Fitted to clicked OptiTrack head markers in the scene video (claude tests/marker_click_fit.py, 39 frames from
# Kartenspiel, Infostand and Museum, spread between the recordings < 0.5 deg), no IMU data and no face detection:
# the fit gives the OpenCV camera orientation and position relative to RB4 (R_m, t), the filter's IMU -> camera
# transform (IMU_CAM_ROTATION 102 deg, IMU_CAM_TRANSLATION) turns that into the IMU:
#     R_corr = P^T R_m^T R(Δq)^T,   P = base body axes -> OpenCV axes (90 deg permutation)
# (before: gyro Kabsch fit [-4.93, -6.39, 5.03] + face direction fit [2.93, -0.36, -0.18] = [-1.98, -6.62, 5.03],
#  0.5 deg away from this one)
IMU_TO_RIGID_BODY_ROTATION_VECTOR_DEG = np.array([-2.47, -6.67, 4.73])
Q_IMU_TO_RIGID_BODY = quat_from_axis_angle(
    np.deg2rad(IMU_TO_RIGID_BODY_ROTATION_VECTOR_DEG), small_angle=False
)

# IMU position relative to the RB4 pivot, in IMU body axes [m], same fit:
#     p_IMU = p_RB4 + R(q_IMU) d,   d = -(Δp + R(Δq) t)
# (the camera sits ~2 cm in front of and ~1 cm above the RB4 pivot; spread between the recordings ~1 cm)
RIGID_BODY_TO_IMU_OFFSET = np.array([-0.003, 0.023, 0.011])


def correct_rigid_body_to_imu(rigid_bodies):
    """
    q_IMU = q_RB4 ⊗ q_corr
    p_IMU = p_RB4 + R(q_IMU) d
    rows with tracking gaps (NaN) stay NaN
    """
    quaternions, positions = rigid_bodies[IMU_RIGID_BODY_NAME]
    imu_quaternions = np.array(
        [
            left_quat_matrix(quaternion) @ Q_IMU_TO_RIGID_BODY
            for quaternion in quaternions
        ]
    )
    imu_positions = np.array(
        [
            position + R(imu_quaternion) @ RIGID_BODY_TO_IMU_OFFSET
            for imu_quaternion, position in zip(imu_quaternions, positions)
        ]
    )
    rigid_bodies[IMU_RIGID_BODY_NAME] = (imu_quaternions, imu_positions)
    return rigid_bodies


# ---------------------------------------------------------------------------
# local: everything expressed in the IMU frame of the same sample
# ---------------------------------------------------------------------------


def transform_to_imu_frame(rigid_bodies):
    """
    p_local = R(q_IMU)^T (p - p_IMU)
    q_local = q_IMU^* ⊗ q
    the IMU itself becomes p = 0, q = identity, rows where the IMU is not tracked become NaN
    """
    imu_quaternions, imu_positions = rigid_bodies[IMU_RIGID_BODY_NAME]
    local = {}
    for name, (quaternions, positions) in rigid_bodies.items():
        local_positions = np.array(
            [
                R(imu_quaternion).T @ (position - imu_position)
                for imu_quaternion, imu_position, position in zip(
                    imu_quaternions, imu_positions, positions
                )
            ]
        )
        local_quaternions = np.array(
            [
                left_quat_matrix(quat_inv(imu_quaternion)) @ quaternion
                for imu_quaternion, quaternion in zip(imu_quaternions, quaternions)
            ]
        )
        local[name] = (local_quaternions, local_positions)
    return local


# ---------------------------------------------------------------------------
# saving, in the same layout as the Motive export
# ---------------------------------------------------------------------------

# the Motive export uses windows line endings and 6 decimals,
# positions get 9 decimals, so that meters keep the precision of the millimeters
MOTIVE_LINE_TERMINATOR = "\r\n"
QUATERNION_AND_TIME_FORMAT = "{:.6f}"
POSITION_FORMAT = "{:.9f}"


def save_like_motive_export(
    header, frames, time, rigid_bodies, file_path, coordinate_space
):
    """
    same header rows and same column order as the Motive export, only the unlabeled marker columns are gone,
    header row 0: "Length Units" -> Meters, "Coordinate Space" -> coordinate_space,
    tracking gaps stay empty cells, like in the export
    """
    columns = rigid_body_columns(header)
    kept_column_indices = [
        header[7].index("Frame"),
        header[7].index("Time (Seconds)"),
        *sorted(columns.values()),
    ]

    # Motive order inside a rigid body: Rotation X Y Z W, Position X Y Z
    quaternion_index = {"W": 0, "X": 1, "Y": 2, "Z": 3}
    position_index = {"X": 0, "Y": 1, "Z": 2}
    column_values = {
        kept_column_indices[0]: [str(frame) for frame in frames],
        kept_column_indices[1]: [
            QUATERNION_AND_TIME_FORMAT.format(value) for value in time
        ],
    }
    for (name, kind, axis), column_index in columns.items():
        quaternions, positions = rigid_bodies[name]
        if kind == "Rotation":
            values, number_format = (
                quaternions[:, quaternion_index[axis]],
                QUATERNION_AND_TIME_FORMAT,
            )
        else:
            values, number_format = positions[:, position_index[axis]], POSITION_FORMAT
        column_values[column_index] = [
            "" if np.isnan(value) else number_format.format(value) for value in values
        ]

    metadata_row = list(header[0])
    metadata_row[metadata_row.index("Length Units") + 1] = "Meters"
    metadata_row[metadata_row.index("Coordinate Space") + 1] = coordinate_space

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator=MOTIVE_LINE_TERMINATOR)
        writer.writerow(metadata_row)
        for row in header[1:]:
            writer.writerow(
                [row[index] for index in kept_column_indices] if row else row
            )
        for row_index in range(len(frames)):
            writer.writerow(
                [column_values[index][row_index] for index in kept_column_indices]
            )


def preprocess_recording(recording_dir):
    """one recording: raw Motive export -> PREPROCESSED_GROUND_TRUTH_DIR/<recording name>/gt_global.csv, gt_local.csv"""
    timer = Timer()
    optitrack_path = find_optitrack_file(recording_dir)

    print(f"\n{recording_dir.name}\n  reading {optitrack_path.name}")
    header, frames, time, rigid_bodies = read_rigid_bodies(optitrack_path)
    print(f"  read {len(frames)} samples {timer.check()}")

    rigid_bodies = convert_to_base_conventions(rigid_bodies)
    rigid_bodies = correct_rigid_body_to_imu(rigid_bodies)
    output_dir = PREPROCESSED_GROUND_TRUTH_DIR / recording_dir.name
    save_like_motive_export(
        header,
        frames,
        time,
        rigid_bodies,
        output_dir / "gt_global.csv",
        coordinate_space="Global",
    )
    print(f"  saved gt_global.csv {timer.check()}")

    local_rigid_bodies = transform_to_imu_frame(rigid_bodies)
    save_like_motive_export(
        header,
        frames,
        time,
        local_rigid_bodies,
        output_dir / "gt_local.csv",
        coordinate_space="Local IMU",
    )
    print(f"  saved gt_local.csv {timer.check()}")


def preprocess_ground_truth():
    """all recordings in RECORDINGS_DIR, no prompts, can be called from a script that bundles all steps"""
    for recording_dir in find_recording_dirs(RECORDINGS_DIR, "OptiTrack Take *.csv"):
        preprocess_recording(recording_dir)


def main():
    preprocess_ground_truth()


if __name__ == "__main__":
    main()
