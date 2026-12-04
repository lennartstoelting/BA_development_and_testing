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

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    DISCRETE_FILTER_FUNCS_FILE,
    FILTER_FUNCS_SOURCES,
    IMU_HISTORY_FILE_NAME,
    OUTPUT_DIR,
    IMU_FILE_NAME,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.filter_defs import get_def
from modules.filter_runtime.detect_faces_from_frame import FaceDetector
from modules.filter_runtime.filter_class import Filter
from modules.filter_runtime.matrix_assembly import (
    OutdatedFilterFuncsError,
    load_filter_funcs,
)
from modules.definitions.helper_funcs import Timer
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)
from modules.visualization.plot_filter_results_imu import (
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

    frame_timestamps = np.fromfile(
        selected_recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    video = cv2.VideoCapture(str(selected_recording_dir / SCENE_VIDEO_FILE_NAME))
    if not video.isOpened():
        raise FileNotFoundError(selected_recording_dir / SCENE_VIDEO_FILE_NAME)
    # int64 ns, iterrows would turn them into floats and round them
    imu_timestamps = imu_data["timestamp [ns]"].to_numpy()

    print("running filter...")
    # two pointers: next imu sample and next video frame,
    # the filter runs once per imu sample, a frame is applied with the next imu sample after it
    imu_sample_index = 0
    frame_index = 0
    # loaded once: InspireFace session, camera calibration, 3D face model
    detector = FaceDetector(selected_recording_dir / CALIBRATION_FILE_NAME)
    progress_bar = tqdm(total=len(imu_data), unit=" sample")
    try:
        while imu_sample_index < len(imu_data):
            frame_is_due = (
                frame_index < len(frame_timestamps)
                and frame_timestamps[frame_index] <= imu_timestamps[imu_sample_index]
            )

            # None: no frame since the last imu sample, []: frame without faces
            faces = None
            if frame_is_due:
                video.grab()  # next frame, decoded only when needed
                # frames during the imu calibration are not usable yet
                if esekf.calibration_complete:
                    frame_was_decoded, image = video.retrieve()
                    if frame_was_decoded:
                        faces = detector.detect(image)
                frame_index += 1

                # a second frame before the same imu sample means a gap in the imu data
                if (
                    frame_index < len(frame_timestamps)
                    and frame_timestamps[frame_index] <= imu_timestamps[imu_sample_index]
                ):
                    raise RuntimeError(
                        f"more than one video frame before imu sample {imu_sample_index} "
                        f"(frames {frame_index - 1} and {frame_index}), check the imu data for gaps"
                    )

            esekf.process_imu_sample(
                imu_data.iloc[imu_sample_index],
                imu_sample_index,
                faces,
            )
            imu_sample_index += 1
            progress_bar.update(1)
    finally:
        progress_bar.close()
        video.release()
        detector.close()
    print(f"filter finished {timer.check()}")
    del timer

    # plot results
    imu_history_file = (
        OUTPUT_DIR
        / selected_recording_dir.name
        / section_file_name(IMU_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_imu_history(
        esekf.imu_history, imu_data["timestamp [ns]"].to_numpy(), imu_history_file
    )
    plot_imu_history(imu_history_file, selected_recording_dir.name)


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


def save_imu_history(history_array, imu_timestamps, imu_history_file):

    print("\n ============\n")
    print(" saving filter results to csv...")

    if not history_array:
        print("Combined history of inputs and states is empty, can't be plotted")
        return

    state_columns = [
        dim
        for comp in get_def("imu nominal state")["components"]
        for dim in get_def(comp["name"])["dims"]
    ]
    imu_input_columns = [
        dim
        for comp in get_def("imu input")["components"]
        for dim in get_def(comp["name"])["dims"]
    ]  # raw imu sensor measurements (units converted)
    neon_orientation_columns = ["neon_roll", "neon_pitch", "neon_yaw"]
    gravity_match_check_columns = [
        "accel_norm",
        "accel_threshold",
        "gyro_norm",
        "gyro_threshold",
    ]

    # column order of the history rows, as appended in Filter.process_imu_sample
    df = pd.DataFrame(
        history_array,
        columns=[
            *state_columns,
            *imu_input_columns,
            *gravity_match_check_columns,
            "covariance_test",  # det P
            *neon_orientation_columns,
            "elapsed_time",
        ],
    )
    # added here and not in the filter history: the float history would round the ns timestamps,
    # one history row per imu sample, so the rows match imu_data
    df.insert(0, "timestamp_ns", imu_timestamps)

    # column order in the CSV: time, raw data and checks first, state last
    df = df[
        [
            "timestamp_ns",
            "elapsed_time",
            *imu_input_columns,
            *neon_orientation_columns,
            *gravity_match_check_columns,
            "covariance_test",
            *state_columns,
        ]
    ]
    imu_history_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(imu_history_file, index=False)


def plot_imu_history(imu_history_file, title):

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
            plot_grid(imu_history_file, layout, f"file: {title}\n{name}")


if __name__ == "__main__":
    main()
