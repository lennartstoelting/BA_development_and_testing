"""
The bridge between
- the user
- the recording files
- the filter instance
- implemented theory
- plotting tools

This file should not contain any of the actual mathematical operations being performed by the filter,
it's only the connection between processes
"""

import pandas as pd

from esekf_config import (
    DISCRETE_FILTER_FUNCS_FILE,
    FILTER_FUNCS_SOURCES,
    FILTER_HISTORY_FILE_NAME,
    OUTPUT_DIR,
    IMU_FILE_NAME,
    RECORDINGS_DIR,
)
from modules.definitions.filter_defs import get_def
from modules.filter_runtime.filter_class import Filter
from modules.filter_runtime.matrix_assembly import (
    OutdatedFilterFuncsError,
    load_filter_funcs,
)
from modules.definitions.helper_funcs import Timer
from modules.filter_runtime.plot_filter_results import (
    orientation_panel,
    panel,
    plot_grid,
)

COLUMNS_TO_KEEP_FROM_RAW_DATA = [
    # "recording id",
    "timestamp [ns]",
    "acceleration x [g]",
    "acceleration y [g]",
    "acceleration z [g]",
    "gyro x [deg/s]",
    "gyro y [deg/s]",
    "gyro z [deg/s]",
    "roll [deg]",
    "pitch [deg]",
    "yaw [deg]",
    # "quaternion x",
    # "quaternion y",
    # "quaternion z",
    # "quaternion w",
]


def main():
    # find recordings, ask user which one to run and prune unused data columns
    try:
        recording_dirs = find_recording_dirs()
        selected_recording_dir = prompt_recording_selection(recording_dirs)
        all_imu_data = load_imu_file(selected_recording_dir / IMU_FILE_NAME)
        imu_data = all_imu_data[COLUMNS_TO_KEEP_FROM_RAW_DATA]
    except (FileNotFoundError, ValueError) as error:
        print(error)
        return

    timer = Timer()
    filter_funcs = load_or_redill_filter_funcs()
    esekf = Filter(filter_funcs)

    print("running filter...")
    for index, row in imu_data.iterrows():
        esekf.process_imu_sample(row, index)
    print(f"filter finished {timer.check()}")
    del timer

    # plot results
    filter_history_file = OUTPUT_DIR / selected_recording_dir.name / FILTER_HISTORY_FILE_NAME
    save_filter_history(esekf.filter_history, filter_history_file)
    plot_filter_history(filter_history_file, selected_recording_dir.name)


# ---------------------------------------------------------------------------
# loading the dilled filter functions (re-dilling them if missing or outdated)
# ---------------------------------------------------------------------------


def load_or_redill_filter_funcs():
    try:
        return load_filter_funcs(DISCRETE_FILTER_FUNCS_FILE, FILTER_FUNCS_SOURCES)
    except (FileNotFoundError, OutdatedFilterFuncsError) as error:
        print(f"\n{error}\n -> re-dilling the filter functions, this takes a moment...\n")
        # imported only here, so sympy is only loaded when re-dilling is needed
        from dill_kinematics_and_matrices import main as dill_filter_funcs

        dill_filter_funcs()
        return load_filter_funcs(DISCRETE_FILTER_FUNCS_FILE, FILTER_FUNCS_SOURCES)


# ---------------------------------------------------------------------------
# finding, selecting and loading a recording (one folder per recording)
# ---------------------------------------------------------------------------


def find_recording_dirs() -> list:
    if not RECORDINGS_DIR.is_dir():
        raise FileNotFoundError(f"The directory '{RECORDINGS_DIR}' does not exist.")

    recording_dirs = sorted(
        directory
        for directory in RECORDINGS_DIR.iterdir()
        if (directory / IMU_FILE_NAME).is_file()
    )
    if not recording_dirs:
        raise FileNotFoundError(
            f"The directory '{RECORDINGS_DIR}' contains no recording folders with an {IMU_FILE_NAME}."
        )
    return recording_dirs


def prompt_recording_selection(recording_dirs):
    print("\nThe following recordings are available:\n")
    for index, directory in enumerate(recording_dirs):
        print(f" {index} - {directory.name}")
    print(" q - abort script")
    answer = input("\nPlease select the recording by typing its index: ")

    if answer == "q":
        raise ValueError("\naborted script execution\n")

    try:
        selected_dir = recording_dirs[int(answer)]
        print("reading recording:")
    except (ValueError, IndexError):
        selected_dir = recording_dirs[0]
        print("Invalid selection! Defaulting to index 0, reading recording:")

    print(f'\n > "{selected_dir.name}"\n\n ============\n')
    return selected_dir


def load_imu_file(file):
    try:
        return pd.read_csv(file, engine="python")
    except FileNotFoundError:
        raise FileNotFoundError(f"Reading '{file}' as CSV failed.")


# ---------------------------------------------------------------------------
# saving and plotting finished filter
# ---------------------------------------------------------------------------


def save_filter_history(history_array, filter_history_file):

    print("\n ============\n")
    print(" saving filter results to csv...")

    if not history_array:
        print("Combined history of inputs and states is empty, can't be plotted")
        return

    df = pd.DataFrame(
        history_array,
        columns=[
            *[
                dim
                for comp in get_def("imu nominal state")["components"]
                for dim in get_def(comp["name"])["dims"]
            ],  # state
            *[
                dim
                for comp in get_def("imu input")["components"]
                for dim in get_def(comp["name"])["dims"]
            ],  # raw imu sensor measurements (units converted)
            *["accel_norm", "accel_threshold"],  # accel static check
            *["gyro_norm", "gyro_threshold"],  # gyro static check
            "covariance_test",  # det P
            *["neon_roll", "neon_pitch", "neon_yaw"],
            "time",
        ],
    )
    filter_history_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filter_history_file, index=False)


def plot_filter_history(filter_history_file, title):

    print("\n ============\n")
    print(" plotting filter results from csv (press q in plot window to exit)...")

    plots = {
        # fmt: off
        "input and states with covariance": [
            ["imu accelerometer", "imu gyroscope"],
            ["imu velocity", orientation_panel()],
            ["imu position", panel(("covariance_test", "det P"), ylabel="log scale"),],
            ["imu accel bias", "imu gyro bias"],
        ],
        # fmt: on
        "correction trigger accel and gyro norm": [
            ["imu accelerometer", "imu gyroscope"],
            [
                panel(
                    ("accel_threshold", "accel_threshold"),
                    ("accel_norm", r"$|(\|a\| - g)|$"),
                ),
                panel(
                    ("gyro_threshold", "gyro_threshold"),
                    ("gyro_norm", r"$\|\omega\|$"),
                ),
            ],
        ],
        "orientation closeup": [
            [orientation_panel(angles=("roll", "pitch"))],
            [orientation_panel(angles=("neon_roll", "neon_pitch"))],
        ],
    }

    for name, layout in plots.items():
        if name in (
            "input and states with covariance",
            "correction trigger accel and gyro norm",
            "orientation closeup",
        ):
            plot_grid(filter_history_file, layout, f"file: {title}\n{name}")


if __name__ == "__main__":
    main()
