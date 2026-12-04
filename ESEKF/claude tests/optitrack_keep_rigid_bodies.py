"""
Writes a slim copy of every OptiTrack (Motive) CSV in one test folder that keeps only the
Frame and Time columns plus the "Rigid Body" columns (quaternion + position), all marker
columns (rigid body markers, measured markers, unlabeled markers) are dropped.

    <recording folder>/OptiTrack Take ....csv  ->  <recording folder>/OptiTrack Take ...._modified.csv

The header rows (metadata, Type, Name, ID, Parent, Rotation/Position, X/Y/Z/W) keep their layout,
so the slim file can be read exactly like the original. The original CSV is only read, never written.
Already existing _modified files are skipped.

Run from anywhere:
    python "ESEKF/claude tests/optitrack_keep_rigid_bodies.py"
"""

import csv
import sys
from pathlib import Path

# ESEKF/claude tests/ -> repository root -> lab_recordings/
LAB_RECORDINGS_DIR = Path(__file__).resolve().parent.parent.parent / "lab_recordings"
OPTITRACK_FILE_PATTERN = "OptiTrack*.csv"
MODIFIED_SUFFIX = "_modified"
HEADER_ROW_COUNT = 8  # metadata, empty, Type, Name, ID, Parent, Rotation/Position, X/Y/Z/W
TYPE_ROW_INDEX = 2
KEPT_TYPES = {"Rigid Body"}


def find_optitrack_files(test_dir):
    return sorted(
        path
        for path in test_dir.glob(f"*/{OPTITRACK_FILE_PATTERN}")
        if not path.stem.endswith(MODIFIED_SUFFIX)
    )


def prompt_test_dir():
    test_dirs = sorted(
        directory for directory in LAB_RECORDINGS_DIR.iterdir() if directory.is_dir() and find_optitrack_files(directory)
    )
    if not test_dirs:
        sys.exit(f"no folder in '{LAB_RECORDINGS_DIR}' contains recordings with an OptiTrack CSV")
    print("\nThe following test folders contain OptiTrack CSVs:\n")
    for index, directory in enumerate(test_dirs):
        print(f" {index}     - {directory.name}")
    print(" q     - abort script")
    answer = input("\nPlease select the folder by typing its index: ")
    if answer == "q":
        sys.exit("\naborted script execution\n")
    try:
        return test_dirs[int(answer)]
    except (ValueError, IndexError):
        sys.exit("\ninvalid selection, aborted script execution\n")


def keep_rigid_bodies(source_path, target_path):
    with open(source_path, newline="") as source_file:
        reader = csv.reader(source_file)
        header_rows = [next(reader) for _ in range(HEADER_ROW_COUNT)]
        column_types = header_rows[TYPE_ROW_INDEX]
        # column 0 = Frame, column 1 = Time (Seconds)
        kept_columns = [0, 1] + [column for column, column_type in enumerate(column_types) if column_type in KEPT_TYPES]

        with open(target_path, "w", newline="") as target_file:
            writer = csv.writer(target_file)
            for row_index, row in enumerate(header_rows):
                if row_index == 0 or not row:  # metadata row and empty row stay as they are
                    writer.writerow(row)
                else:
                    writer.writerow([row[column] for column in kept_columns])
            frame_count = 0
            for row in reader:  # streamed line by line, the big file is never fully in memory
                writer.writerow([row[column] if column < len(row) else "" for column in kept_columns])
                frame_count += 1
    return len(column_types), len(kept_columns), frame_count


def main():
    test_dir = prompt_test_dir()
    for source_path in find_optitrack_files(test_dir):
        target_path = source_path.with_name(f"{source_path.stem}{MODIFIED_SUFFIX}{source_path.suffix}")
        print(f"\n{source_path.parent.name}/{source_path.name}")
        if target_path.exists():
            print("  skipped, _modified file already exists")
            continue
        column_count, kept_count, frame_count = keep_rigid_bodies(source_path, target_path)
        source_megabytes = source_path.stat().st_size / 1e6
        target_megabytes = target_path.stat().st_size / 1e6
        print(
            f"  {column_count} -> {kept_count} columns, {frame_count} frames, "
            f"{source_megabytes:.0f} MB -> {target_megabytes:.1f} MB"
        )


if __name__ == "__main__":
    main()
