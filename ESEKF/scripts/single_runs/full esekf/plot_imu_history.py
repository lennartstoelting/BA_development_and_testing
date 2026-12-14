"""
Plots an imu history CSV that run_filter.py wrote before, the filter itself is not run here.
"""

from esekf_config import IMU_HISTORY_FILE_NAME, INTERMEDIATE_TESTS_DIR
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)
from modules.visualization.plot_2D_graph_of_imu_results import plot_imu_history

# imu_history_110hz.csv -> imu_history_110hz*.csv, also finds the sections like imu_history_110hz_120s.csv
IMU_HISTORY_FILE_PATTERN = IMU_HISTORY_FILE_NAME.replace(".csv", "*.csv")


def main():
    # only recordings in out/intermediate tests/ that already have an imu history, then one of their CSVs
    output_recording_dirs = find_recording_dirs(
        INTERMEDIATE_TESTS_DIR, IMU_HISTORY_FILE_PATTERN
    )
    selected_output_dir = prompt_recording_selection(output_recording_dirs)
    imu_history_files = sorted(selected_output_dir.glob(IMU_HISTORY_FILE_PATTERN))
    imu_history_file = prompt_file_selection(imu_history_files)

    plot_imu_history(imu_history_file, selected_output_dir.name)


if __name__ == "__main__":
    main()
