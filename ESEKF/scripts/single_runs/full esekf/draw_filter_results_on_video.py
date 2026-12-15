"""
Draws the filter output of one recording (filter_history_30hz*.csv, written by run_filter.py)
onto its scene video, saved next to the CSV:

out/intermediate tests/<recording name>/filter_history_30hz_<length>s.csv
    -> out/intermediate tests/<recording name>/filter_poses_<length>s.mp4

For all recordings of one version at once see scripts/batch_runs_in_parallel/batch_draw_filter_results_on_video.py
The original video and the CSV are only read.
"""

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)
from modules.visualization.draw_pose_on_video import (
    draw_filter_video,
    filter_poses_video_name,
)

# filter_history_30hz.csv -> filter_history_30hz*.csv, also finds the sections like filter_history_30hz_120s.csv
FILTER_HISTORY_FILE_PATTERN = FILTER_HISTORY_FILE_NAME.replace(".csv", "*.csv")


def main():
    # only recordings in out/intermediate tests/ that already have a filter history, then one of their CSVs
    output_recording_dirs = find_recording_dirs(
        INTERMEDIATE_TESTS_DIR, FILTER_HISTORY_FILE_PATTERN
    )
    selected_output_dir = prompt_recording_selection(output_recording_dirs)
    filter_history_files = sorted(selected_output_dir.glob(FILTER_HISTORY_FILE_PATTERN))
    filter_history_file = prompt_file_selection(filter_history_files)

    output_video_path = selected_output_dir / filter_poses_video_name(
        filter_history_file.name
    )
    draw_filter_video(
        RECORDINGS_DIR / selected_output_dir.name,  # original recording
        filter_history_file,
        output_video_path,
    )
    print(f"\n > {output_video_path}")


if __name__ == "__main__":
    main()
