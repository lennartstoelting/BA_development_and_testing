"""
Reading and writing files in the layout of the Motive (OptiTrack) export, as the preprocessed and postprocessed
ground truth keeps it. The file is kept as rows of strings, only the rigid body numbers are read or changed.

Rows 0-7 are header rows, the data starts in row 8:
row 0: metadata (Capture Start Time, ...), row 2: Type, row 3: Name, row 6: Rotation / Position,
row 7: Frame, Time (Seconds), X, Y, Z, W
"""

import csv

import numpy as np

MOTIVE_HEADER_ROWS = 8
MOTIVE_LINE_TERMINATOR = "\r\n"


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
