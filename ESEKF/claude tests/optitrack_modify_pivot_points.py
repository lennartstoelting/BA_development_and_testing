"""
Writes a copy of the OptiTrack rigid body CSV of all four test_6 recordings with corrected pivot points:

    OptiTrack Take <date>_unlabeled_markers_removed.csv  ->  OptiTrack Take <date>_pivot_points_modified.csv

Axes, world frame and units stay exactly the ones of OptiTrack (bodies: x forward, y up, z right, world: Y-up, mm),
so both files can be used by the same code. Only these constant corrections are applied, in the axes of each body:
    Rigid Body 001..003 (heads)  pivot moved back into the face by HEAD_BACK_SHIFT, orientation unchanged
    Rigid Body 004 (glasses)     turned by CAMERA_TILT_DEG, so that x is the real viewing direction of the scene camera,
                                 y its up and z its right direction. Pivot unchanged, taken as the camera lens
                                 (a shift of 1-3 cm could not be told apart from zero in the fit)

CAMERA_TILT_DEG and HEAD_BACK_SHIFT were fitted to the face detections of all four recordings (2026-12-15,
every 5th frame, viewing directions only), so these files are not independent of the face detection.

Header, Frame, Time, column order, number format (6 decimals), line endings and gaps stay exactly as they are.
The source files are only read. Existing _pivot_points_modified files are skipped.

Run from anywhere:
    python "ESEKF/claude tests/optitrack_modify_pivot_points.py"
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from esekf_config import RECORDINGS_DIR

SOURCE_SUFFIX = "_unlabeled_markers_removed"
TARGET_SUFFIX = "_pivot_points_modified"
HEADER_ROW_COUNT = 8  # metadata, empty, Type, Name, ID, Parent, Rotation/Position, X/Y/Z/W
VALUES_PER_BODY = ["Rotation X", "Rotation Y", "Rotation Z", "Rotation W", "Position X", "Position Y", "Position Z"]

CAMERA_BODY = "Rigid Body 004"
# distance from the old pivot back into the face [m]
HEAD_BACK_SHIFT = {"Rigid Body 001": 0.023, "Rigid Body 002": 0.031, "Rigid Body 003": 0.063}

# columns = OpenCV camera axes (x right, y down, z forward), written in OptiTrack body axes
BODY_FROM_OPENCV = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
# real scene camera relative to Rigid Body 004: rotation vector in OpenCV camera axes
CAMERA_TILT_DEG = np.array([-14.06, -4.05, -6.74])
CAMERA_ROTATION = Rotation.from_rotvec(BODY_FROM_OPENCV @ np.radians(CAMERA_TILT_DEG))  # in OptiTrack body axes
BODY_FORWARD = np.array([1.0, 0.0, 0.0])


def find_body_columns(header_lines):
    """{body name: index of its first column}, every body has the 7 columns VALUES_PER_BODY next to each other"""
    types, names, kinds, axes = (header_lines[row].rstrip("\r\n").split(",") for row in (2, 3, 6, 7))
    first_columns = {}
    for column, (column_type, name) in enumerate(zip(types, names)):
        if column_type == "Rigid Body":
            first_columns.setdefault(name, column)
    for name, first in first_columns.items():
        found = [f"{kinds[column]} {axes[column]}" for column in range(first, first + 7)]
        if found != VALUES_PER_BODY:
            raise ValueError(f"unexpected columns of {name}: {found}")
    if set(first_columns) != {*HEAD_BACK_SHIFT, CAMERA_BODY}:
        raise ValueError(f"unexpected rigid bodies: {sorted(first_columns)}")
    return first_columns


def multiply_quaternions(q1, q2):
    """Hamilton product, x y z w, q1 (N, 4), q2 (4,), keeps the sign continuous over time"""
    x1, y1, z1, w1 = q1.T
    x2, y2, z2, w2 = q2
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=1,
    )


def modify_file(source_path, target_path):
    with open(source_path, newline="") as source_file:
        lines = source_file.readlines()
    header_lines, data_lines = lines[:HEADER_ROW_COUNT], lines[HEADER_ROW_COUNT:]
    line_ending = "\r\n" if header_lines[0].endswith("\r\n") else "\n"
    rows = [line.rstrip("\r\n").split(",") for line in data_lines]

    for name, first in find_body_columns(header_lines).items():
        # frames where Motive lost the body have empty cells and stay empty
        tracked_rows = [row for row in rows if all(row[first : first + 7])]
        values = np.array([row[first : first + 7] for row in tracked_rows], dtype=float)
        quaternions, positions = values[:, :4], values[:, 4:]
        if name == CAMERA_BODY:
            new_values = multiply_quaternions(quaternions, CAMERA_ROTATION.as_quat())
            first_changed = first
        else:
            shift = 1000.0 * HEAD_BACK_SHIFT[name] * Rotation.from_quat(quaternions).apply(BODY_FORWARD)
            new_values = positions - shift
            first_changed = first + 4
        for index, row in enumerate(tracked_rows):
            changed = slice(first_changed, first_changed + new_values.shape[1])
            row[changed] = [f"{value:.6f}" for value in new_values[index]]
        print(f"  {name}: {len(tracked_rows)} of {len(rows)} frames modified")

    with open(target_path, "x", newline="") as target_file:  # "x": never overwrites
        target_file.writelines(header_lines)
        target_file.writelines(",".join(row) + line_ending for row in rows)


def main():
    source_paths = sorted(RECORDINGS_DIR.glob(f"*/OptiTrack Take *{SOURCE_SUFFIX}.csv"))
    print(f"{len(source_paths)} recordings in {RECORDINGS_DIR.name}")
    for source_path in source_paths:
        target_path = source_path.with_name(source_path.name.replace(SOURCE_SUFFIX, TARGET_SUFFIX))
        print(f"\n{source_path.parent.name}/{target_path.name}")
        if target_path.exists():
            print("  skipped, file already exists")
            continue
        modify_file(source_path, target_path)


if __name__ == "__main__":
    main()
