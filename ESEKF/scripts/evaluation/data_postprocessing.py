"""
Data postprocessing: brings the results of one batch run and the preprocessed ground truth into the same
form, everything the evaluation needs then lies in the data folder of every recording of the version.
Runs after scripts/batch_runs_in_parallel/batch_run_filter.py, only the version is asked for:
every filter history in the data folders is postprocessed, with the section length of its file name.
The work itself is done in modules/evaluation/filter_result_postprocessing.py and
modules/evaluation/ground_truth_postprocessing.py.

out/version results/<version>/<recording name>/data/
    filter_history_30hz_<length>s.csv     from the batch run (input)
    imu_history_110hz_<length>s.csv       from the batch run (not used here)
    pred_global_30hz_<length>s.csv        filter history without the tentative speakers
    pred_local_30hz_<length>s.csv         the same, every video frame in its IMU frame (IMU at the origin)
    gt_global_aligned_<length>s.csv       gt_global, origin and yaw aligned with the filter IMU state
                                          at the first video frame after the calibration
    gt_local_<length>s.csv                gt_local (does not depend on the filter run)
both gt files only keep the OptiTrack samples from the first to the last video frame of the filter history

The outputs keep the layout of their inputs: the pred files look like the filter history,
the gt files like the Motive export (out/preprocessed_gt/<recording name>/).
"""

import re

from esekf_config import (
    DATA_DIR_NAME,
    FILTER_HISTORY_FILE_NAME,
    GT_GLOBAL_ALIGNED_FILE_NAME,
    GT_GLOBAL_FILE_NAME,
    GT_LOCAL_FILE_NAME,
    PRED_GLOBAL_FILE_NAME,
    PRED_LOCAL_FILE_NAME,
    PREPROCESSED_GROUND_TRUTH_DIR,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.filter_result_postprocessing import postprocess_filter_history
from modules.evaluation.ground_truth_postprocessing import postprocess_ground_truth
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
    section_file_name,
)

# filter_history_30hz.csv (whole recording) or filter_history_30hz_<length>s.csv
FILTER_HISTORY_STEM = FILTER_HISTORY_FILE_NAME.removesuffix(".csv")
FILTER_HISTORY_PATTERN = re.compile(
    rf"^{re.escape(FILTER_HISTORY_STEM)}(?:_(\d+)s)?\.csv$"
)


def section_lengths_of_filter_runs(data_dir):
    """section length of every filter history in data_dir (None = whole recording), read from the file names"""
    section_lengths = []
    for path in sorted(data_dir.glob(f"{FILTER_HISTORY_STEM}*.csv")):
        match = FILTER_HISTORY_PATTERN.match(path.name)
        if match:
            section_lengths.append(int(match[1]) if match[1] else None)
    return section_lengths


def postprocess_run(recording_dir, section_length_seconds):
    def data_file(file_name):
        return (
            recording_dir
            / DATA_DIR_NAME
            / section_file_name(file_name, section_length_seconds)
        )

    print(f"{recording_dir.name}, {data_file(FILTER_HISTORY_FILE_NAME).name}")
    pred_global = postprocess_filter_history(
        data_file(FILTER_HISTORY_FILE_NAME),
        data_file(PRED_GLOBAL_FILE_NAME),
        data_file(PRED_LOCAL_FILE_NAME),
    )
    print("  saved pred_global and pred_local")

    ground_truth_dir = PREPROCESSED_GROUND_TRUTH_DIR / recording_dir.name
    sample_count, yaw_difference_deg = postprocess_ground_truth(
        ground_truth_dir / GT_GLOBAL_FILE_NAME,
        ground_truth_dir / GT_LOCAL_FILE_NAME,
        data_file(GT_GLOBAL_ALIGNED_FILE_NAME),
        data_file(GT_LOCAL_FILE_NAME),
        recording_dir.name,
        pred_global,
    )
    print(
        f"  saved gt_global_aligned and gt_local ({sample_count} OptiTrack samples, yaw turned by {yaw_difference_deg:.1f} deg)"
    )


def postprocess_version(version_dir):
    """every filter history in the data folders of version_dir, no prompts, can be called from a script that bundles all steps"""
    runs = [
        (recording_dir, section_length_seconds)
        for recording_dir in sorted(version_dir.iterdir())
        if recording_dir.is_dir()
        for section_length_seconds in section_lengths_of_filter_runs(
            recording_dir / DATA_DIR_NAME
        )
    ]
    if not runs:
        print(f"no {FILTER_HISTORY_STEM}*.csv in any data folder of this version")
        return

    for recording_dir, section_length_seconds in runs:
        postprocess_run(recording_dir, section_length_seconds)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    postprocess_version(version_dir)


if __name__ == "__main__":
    main()
