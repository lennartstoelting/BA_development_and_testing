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
from modules.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)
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
    # find recordings, ask user which one to run and how long the section should be
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, IMU_FILE_NAME)

    selected_recording_dir = prompt_recording_selection(recording_dirs)
    all_imu_data = pd.read_csv(selected_recording_dir / IMU_FILE_NAME, engine="python")

    section_length_seconds = prompt_section_length()
    imu_data_section = cut_to_section(all_imu_data, section_length_seconds)

    # prune unused data columns and cut to the selected section
    imu_data = imu_data_section[COLUMNS_TO_KEEP_FROM_RAW_DATA]

    timer = Timer()
    filter_funcs = load_or_redill_filter_funcs()
    esekf = Filter(filter_funcs)

    print("running filter...")
    for index, row in imu_data.iterrows():
        esekf.process_imu_sample(row, index)
    print(f"filter finished {timer.check()}")
    del timer

    # plot results
    filter_history_file = (
        OUTPUT_DIR
        / selected_recording_dir.name
        / section_file_name(FILTER_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_filter_history(esekf.filter_history, filter_history_file)
    plot_filter_history(filter_history_file, selected_recording_dir.name)


# ---------------------------------------------------------------------------
# loading the dilled filter functions (re-dilling them if missing or outdated)
# ---------------------------------------------------------------------------


def load_or_redill_filter_funcs():
    try:
        return load_filter_funcs(DISCRETE_FILTER_FUNCS_FILE, FILTER_FUNCS_SOURCES)
    except (FileNotFoundError, OutdatedFilterFuncsError) as error:
        print(
            f"\n{error}\n -> re-dilling the filter functions, this takes a moment...\n"
        )
        # imported only here, so sympy is only loaded when re-dilling is needed
        from dill_kinematics_and_matrices import main as dill_filter_funcs

        dill_filter_funcs()
        return load_filter_funcs(DISCRETE_FILTER_FUNCS_FILE, FILTER_FUNCS_SOURCES)


# ---------------------------------------------------------------------------
# cutting a recording to the selected section
# ---------------------------------------------------------------------------


def cut_to_section(imu_data, section_length_seconds):
    """keep only the samples within the first section_length_seconds, None = whole recording"""
    if section_length_seconds is None:
        return imu_data
    timestamps = imu_data["timestamp [ns]"]
    section_end = timestamps.iloc[0] + section_length_seconds * 1e9
    return imu_data[timestamps <= section_end]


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
