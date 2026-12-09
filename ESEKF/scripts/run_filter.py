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
    FILTER_HISTORY_FILE_NAME,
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
from modules.filter_runtime.func_and_matrix_assembly import (
    OutdatedFilterFuncsError,
    load_filter_funcs,
)
from modules.definitions.helper_funcs import Timer
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
    CONSOLE_DIVIDER,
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
    # -----------------------------------------------------------------------
    # input preparation
    # -----------------------------------------------------------------------

    recording_dirs = find_recording_dirs(RECORDINGS_DIR, IMU_FILE_NAME)
    selected_recording_dir = prompt_recording_selection(recording_dirs)
    section_length_seconds = prompt_section_length()

    all_imu_data = pd.read_csv(selected_recording_dir / IMU_FILE_NAME, engine="python")
    imu_data_section = cut_to_section(all_imu_data, section_length_seconds)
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
    if section_length_seconds is not None:
        # the video is cut at the end of the imu section, so only the few imu samples
        # after the last video frame are left over, not the rest of the video
        frame_timestamps = frame_timestamps[frame_timestamps <= imu_timestamps[-1]]

    # -----------------------------------------------------------------------
    # filter loop
    # -----------------------------------------------------------------------

    detector = FaceDetector(selected_recording_dir / CALIBRATION_FILE_NAME)
    # two pointers: next imu sample and next video frame, whichever was recorded first is processed next,
    # at the same timestamp the imu sample goes first, the loop stops when either stream runs out
    imu_sample_index = 0
    video_frame_index = 0
    # loaded once: InspireFace session, camera calibration, 3D face model
    print("running filter...")
    progress_bar = tqdm(total=len(imu_data), unit=" sample")
    try:
        while imu_sample_index < len(imu_data) and video_frame_index < len(
            frame_timestamps
        ):
            imu_sample_is_next = (
                imu_timestamps[imu_sample_index] <= frame_timestamps[video_frame_index]
            )

            # process imu sample

            if imu_sample_is_next:
                esekf.process_imu_sample(
                    imu_data.iloc[imu_sample_index], imu_timestamps[imu_sample_index]
                )
                imu_sample_index += 1
                progress_bar.update(1)
                continue

            # process video frame

            if not esekf.calibration_complete:
                video.grab()  # skipped, but the video reader has to stay at the same frame
                video_frame_index += 1
                continue

            frame_was_read, image = video.read()
            if not frame_was_read:
                raise RuntimeError(f"video frame {video_frame_index} could not be read")
            faces = detector.detect(image)
            esekf.process_face_measurement(faces, frame_timestamps[video_frame_index])
            video_frame_index += 1

    finally:
        progress_bar.close()
        video.release()
        detector.close()
        print(CONSOLE_DIVIDER)
        print(f"filter finished {timer.check()}")
        del timer

    print_unused_data_summary(
        imu_timestamps, imu_sample_index, frame_timestamps, video_frame_index
    )
    print(
        f"There were a total of {esekf._next_speaker_id} faces detected after the assignment matched each detection"
    )

    # -----------------------------------------------------------------------
    # filter resultes
    # -----------------------------------------------------------------------

    imu_history_file = (
        OUTPUT_DIR
        / selected_recording_dir.name
        / section_file_name(IMU_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_imu_history(esekf.imu_history, imu_history_file)

    filter_history_file = (
        OUTPUT_DIR
        / selected_recording_dir.name
        / section_file_name(FILTER_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_filter_history(esekf.filter_history, filter_history_file)

    # plot_imu_history(imu_history_file, selected_recording_dir.name)


# ---------------------------------------------------------------------------
# prepare filter functions and recordings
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


def print_unused_data_summary(
    imu_timestamps, imu_sample_index, frame_timestamps, video_frame_index
):
    """
    the loop stops when one of the two streams runs out, the rest of the other one is left over,
    the ratio of processed imu samples to video frames hints at gaps in either stream
    """
    imu_samples_left_over = len(imu_timestamps) - imu_sample_index
    if imu_samples_left_over > 0:
        imu_seconds_left_over = (
            imu_timestamps[-1] - imu_timestamps[imu_sample_index]
        ) / 1e9
        print(
            f"the filter ended with {imu_samples_left_over} imu samples left over, "
            f"{imu_seconds_left_over:.2f} s of imu data were not processed"
        )

    video_frames_left_over = len(frame_timestamps) - video_frame_index
    if video_frames_left_over > 0:
        video_seconds_left_over = (
            frame_timestamps[-1] - frame_timestamps[video_frame_index]
        ) / 1e9
        print(
            f"the filter ended with {video_frames_left_over} video frames left over, "
            f"{video_seconds_left_over:.2f} s of video were not processed"
        )

    # rough sanity check for big gaps: the imu starts ~1.3 to 1.9 s (~150 to 220 samples) before the
    # first video frame, these samples are still processed (calibration), only left out of the ratio here
    imu_samples_before_first_frame_estimate = 160
    if video_frame_index > 0:
        imu_samples_per_frame = (
            imu_sample_index - imu_samples_before_first_frame_estimate
        ) / video_frame_index
        print(
            f"for every video frame processed, there were roughly {imu_samples_per_frame:.2f} imu samples "
            f"processed ({imu_sample_index} imu samples, {video_frame_index} video frames)"
        )


def save_imu_history(history_array, imu_history_file):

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
            "timestamp_ns",
            "elapsed_time",
            *state_columns,
            *imu_input_columns,
            *gravity_match_check_columns,
            "covariance_test",  # det P
            *neon_orientation_columns,
        ],
    )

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


def save_filter_history(history_rows, filter_history_file):
    """one block per processed video frame: one imu row, then one row per speaker"""

    print("\n ============\n")
    print(" saving filter history (imu and speakers per video frame) to csv...")

    if not history_rows:
        print("filter history is empty (no video frame processed), nothing saved")
        return

    # speaker rows use the first columns (p_s, v_s, q_s), the bias columns stay empty
    state_columns = [
        dim
        for comp in get_def("imu nominal state")["components"]
        for dim in get_def(comp["name"])["dims"]
    ]
    df = pd.DataFrame(
        history_rows,
        columns=[
            "timestamp_ns",
            "elapsed_time",
            "state_part",
            "speaker_id",
            *state_columns,
        ],
    )
    df["speaker_id"] = df["speaker_id"].astype(
        "Int64"
    )  # empty for imu rows, no float ids
    filter_history_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filter_history_file, index=False)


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
