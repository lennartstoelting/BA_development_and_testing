"""
Draws the filter output of one version (written by batch_run_filter.py) onto the scene videos
of all its recordings at once (one process per recording):

out/version results/<version>/<recording name>/filter_history_30hz_<length>s.csv
    -> out/version results/<version>/<recording name>/evaluation/filter_poses_<length>s.mp4

The original videos and the CSVs are only read.
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    RECORDINGS_DIR,
    VERSION_RESULTS_DIR,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
    prompt_file_selection,
)
from modules.visualization.draw_pose_on_video import (
    draw_filter_video,
    filter_poses_video_name,
)

# filter_history_30hz.csv -> filter_history_30hz*.csv, also finds the sections like filter_history_30hz_120s.csv
FILTER_HISTORY_FILE_PATTERN = FILTER_HISTORY_FILE_NAME.replace(".csv", "*.csv")
EVALUATION_DIR_NAME = "evaluation"


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)

    # every filter history name that exists in at least one recording of this version,
    # one per section length (filter_history_30hz_60s.csv, filter_history_30hz_120s.csv, ...)
    filter_history_names = sorted(
        {file.name for file in version_dir.glob(f"*/{FILTER_HISTORY_FILE_PATTERN}")}
    )
    if not filter_history_names:
        sys.exit(f"\n{version_dir.name} contains no {FILTER_HISTORY_FILE_PATTERN}\n")
    filter_history_name = prompt_file_selection(
        [version_dir / name for name in filter_history_names]
    ).name

    output_video_name = filter_poses_video_name(filter_history_name)

    filter_history_files = sorted(version_dir.glob(f"*/{filter_history_name}"))
    print(
        f"drawing the filter poses of {len(filter_history_files)} recordings in parallel...\n"
    )
    with ProcessPoolExecutor(max_workers=len(filter_history_files)) as executor:
        running_recordings = [
            executor.submit(
                draw_filter_video,
                RECORDINGS_DIR / filter_history_file.parent.name,  # original recording
                filter_history_file,
                filter_history_file.parent / EVALUATION_DIR_NAME / output_video_name,
                progress_bar_position,
            )
            for progress_bar_position, filter_history_file in enumerate(
                filter_history_files
            )
        ]
        # raises the error of a process here, if one failed
        for running in running_recordings:
            running.result()

    print(CONSOLE_DIVIDER)
    for filter_history_file in filter_history_files:
        print(
            f" > {filter_history_file.parent / EVALUATION_DIR_NAME / output_video_name}"
        )

    # desktop notification, so the end of the batch run is noticed without watching the console
    subprocess.run(
        ["notify-send", "batch_draw_filter_results_on_video", f"{version_dir.name} done"]
    )


if __name__ == "__main__":
    main()
