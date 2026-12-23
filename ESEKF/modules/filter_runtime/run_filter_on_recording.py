"""
Running the filter over one recording (live face detection on the video) and saving its results,
used by scripts/single_runs/full esekf/run_filter.py (one recording),
the batch runs (scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py) use the copy with the cached
face detections instead: modules/evaluation/run_filter_on_recording_using_cached_face_detections.py

This file should not contain any of the actual mathematical operations being performed by the filter,
it's only the connection between the recording files and the filter instance
"""

import runpy
import time

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    DISCRETE_FILTER_FUNCS_FILE,
    FILTER_FUNCS_SOURCES,
    IMU_FILE_NAME,
    PROJECT_ROOT,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import check_neon_calibration
from modules.definitions.filter_defs import get_def
from modules.filter_runtime.detect_faces_from_frame import FaceDetector
from modules.filter_runtime.filter_class import Filter
from modules.filter_runtime.func_and_matrix_assembly import (
    OutdatedFilterFuncsError,
    load_filter_funcs,
)
from modules.filter_runtime.recording_selection import CONSOLE_DIVIDER

DILL_SCRIPT_FILE = PROJECT_ROOT / "scripts" / "dill_kinematics_and_matrices.py"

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


# ---------------------------------------------------------------------------
# filter run over one recording
# ---------------------------------------------------------------------------


def run_filter_on_recording(
    selected_recording_dir,
    section_length_seconds,
    progress_bar_position=0,
    print_status=False,
):
    """
    runs the filter over the first section_length_seconds of one recording (None = whole recording),
    returns the finished filter and the time (time.perf_counter, in s) at which each video frame
    after the calibration was finished, batch_run_filter.py computes the fps from them,
    progress_bar_position: line of the progress bar, so parallel runs do not draw over each other,
    print_status: status prints and the summary of the imu samples and video frames the filter
    did not use (single runs), off for batch runs, where they would break the progress bars
    """
    all_imu_data = pd.read_csv(selected_recording_dir / IMU_FILE_NAME, engine="python")
    imu_data_section = cut_to_section(all_imu_data, section_length_seconds)
    imu_data = imu_data_section[COLUMNS_TO_KEEP_FROM_RAW_DATA]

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

    check_neon_calibration(selected_recording_dir / CALIBRATION_FILE_NAME)
    detector = FaceDetector()
    # two pointers: next imu sample and next video frame, whichever was recorded first is processed next,
    # at the same timestamp the imu sample goes first, the loop stops when either stream runs out
    imu_sample_index = 0
    video_frame_index = 0
    # only frames after the calibration, the others are only skipped
    frame_finished_times = []
    # loaded once: InspireFace session, camera calibration, 3D face model
    if print_status:
        print("running filter...")
    progress_bar = tqdm(
        total=len(frame_timestamps),
        unit=" frame",
        desc=selected_recording_dir.name,
        position=progress_bar_position,
    )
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
                continue

            # process video frame

            if not esekf.calibration_complete:
                video.grab()  # skipped, but the video reader has to stay at the same frame
                video_frame_index += 1
                progress_bar.update(1)
                continue

            frame_was_read, image = video.read()
            if not frame_was_read:
                raise RuntimeError(f"video frame {video_frame_index} could not be read")
            faces = detector.detect(image)
            esekf.process_face_measurement(faces, frame_timestamps[video_frame_index])
            frame_finished_times.append(time.perf_counter())
            video_frame_index += 1
            progress_bar.update(1)

    finally:
        progress_bar.close()
        video.release()
        detector.close()

    if print_status:
        print(CONSOLE_DIVIDER)
        print_unused_data_summary(
            imu_timestamps, imu_sample_index, frame_timestamps, video_frame_index
        )
    return esekf, frame_finished_times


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
        # run as a script, so sympy is only loaded when re-dilling is needed
        runpy.run_path(str(DILL_SCRIPT_FILE), run_name="__main__")
        return load_filter_funcs(DISCRETE_FILTER_FUNCS_FILE, FILTER_FUNCS_SOURCES)


def cut_to_section(imu_data, section_length_seconds):
    """keep only the samples within the first section_length_seconds, None = whole recording"""
    if section_length_seconds is None:
        return imu_data
    timestamps = imu_data["timestamp [ns]"]
    section_end = timestamps.iloc[0] + section_length_seconds * 1e9
    return imu_data[timestamps <= section_end]


# ---------------------------------------------------------------------------
# saving finished filter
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


def save_imu_history(history_array, imu_history_file, print_status=False):

    if print_status:
        print(CONSOLE_DIVIDER)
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


def save_filter_history(history_rows, filter_history_file, print_status=False):
    """one block per processed video frame: one imu row, then one row per speaker"""

    if print_status:
        print(CONSOLE_DIVIDER)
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


def save_velocity_correction_log(log_rows, velocity_correction_log_file, print_status=False):
    """one row per imu sample that passed the gravity gate: what the velocity correction would get"""

    if print_status:
        print(CONSOLE_DIVIDER)
        print(" saving velocity correction log to csv...")

    if not log_rows:
        print("velocity correction log is empty (no imu sample passed the gate), nothing saved")
        return

    # column order of the log rows, as appended in Filter.process_imu_sample
    df = pd.DataFrame(
        log_rows,
        columns=[
            "imu_sample_index",
            "timestamp_ns",
            "elapsed_time",
            "mean_velocity_x",
            "mean_velocity_y",
            "mean_velocity_z",
            "kappa",
            "alpha",
        ],
    )
    velocity_correction_log_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(velocity_correction_log_file, index=False)
