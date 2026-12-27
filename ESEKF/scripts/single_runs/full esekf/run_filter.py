"""
Runs the filter over one recording (prompted) and saves the results to
out/intermediate tests/<recording name>/, for all recordings at once see
scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py
"""

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    IMU_FILE_NAME,
    IMU_HISTORY_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)
from modules.filter_runtime.run_filter_on_recording import (
    run_filter_on_recording,
    save_filter_history,
    save_imu_history,
)


def main():
    # -----------------------------------------------------------------------
    # input preparation
    # -----------------------------------------------------------------------

    recording_dirs = find_recording_dirs(RECORDINGS_DIR, IMU_FILE_NAME)
    selected_recording_dir = prompt_recording_selection(recording_dirs)
    section_length_seconds = prompt_section_length()

    esekf, _ = run_filter_on_recording(
        selected_recording_dir, section_length_seconds, print_status=True
    )

    print(
        f"There were a total of {esekf._next_speaker_id} faces detected (counting tentative)\nafter the assignment matched each detection"
    )

    # -----------------------------------------------------------------------
    # filter resultes
    # -----------------------------------------------------------------------

    imu_history_file = (
        INTERMEDIATE_TESTS_DIR
        / selected_recording_dir.name
        / section_file_name(IMU_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_imu_history(esekf.imu_history, imu_history_file, print_status=True)

    filter_history_file = (
        INTERMEDIATE_TESTS_DIR
        / selected_recording_dir.name
        / section_file_name(FILTER_HISTORY_FILE_NAME, section_length_seconds)
    )
    save_filter_history(esekf.filter_history, filter_history_file, print_status=True)


if __name__ == "__main__":
    main()
