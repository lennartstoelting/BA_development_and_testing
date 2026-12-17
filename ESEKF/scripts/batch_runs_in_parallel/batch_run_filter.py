"""
Runs the filter with the current code over all recordings at once (one process per recording)
and saves everything into one version folder:

out/version results/<version>/
    report_<length>s.csv        one row per recording: frames processed, fps
    <recording name>/
        data/                   only read by the evaluation
            imu_history_110hz_<length>s.csv
            filter_history_30hz_<length>s.csv
            (after postprocessing: filter history 30 Hz local, gt_global, gt_local)
        evaluation/             later: visualizations and evaluation of this recording

The version name is typed in by the user, an existing version folder is used again
(files with the same section length are overwritten).
The recordings run in parallel, so the fps are only a rough value, for exact fps run them one after another.
"""

import csv
import subprocess
import textwrap
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from esekf_config import (
    FILTER_HISTORY_FILE_NAME,
    IMU_FILE_NAME,
    IMU_HISTORY_FILE_NAME,
    RECORDINGS_DIR,
    VERSION_RESULTS_DIR,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    find_recording_dirs,
    prompt_new_or_existing_version,
    prompt_section_length,
    section_file_name,
)
from modules.filter_runtime.run_filter_on_recording import (
    load_or_redill_filter_funcs,
    run_filter_on_recording,
    save_filter_history,
    save_imu_history,
)

DEFAULT_SECTION_LENGTH_SECONDS = 120
REPORT_FILE_NAME = "report.csv"
EVALUATION_DIR_NAME = "evaluation"
# filter histories and the ground truth of one recording, the evaluation only reads from here
DATA_DIR_NAME = "data"
DESCRIPTION_FILE_NAME = "description.txt"
# longer header lines of the report are wrapped onto several lines
REPORT_HEADER_LINE_LENGTH = 100


def main():
    # -----------------------------------------------------------------------
    # prompts
    # -----------------------------------------------------------------------

    version_dir = prompt_new_or_existing_version(VERSION_RESULTS_DIR)
    section_length_seconds = prompt_section_length(DEFAULT_SECTION_LENGTH_SECONDS)
    # the description is typed in only once per version, later runs read it from the version folder
    description_file = version_dir / DESCRIPTION_FILE_NAME
    if description_file.is_file():
        description = description_file.read_text().strip()
        print(f"description: {description}")
    else:
        description = input("What changed in this version? (a few words): ").strip()
    print(CONSOLE_DIVIDER)

    recording_dirs = find_recording_dirs(RECORDINGS_DIR, IMU_FILE_NAME)

    # load once here, so the parallel processes do not all re-dill at the same time
    # when the filter functions are outdated, afterwards every process only loads the pkl
    load_or_redill_filter_funcs()

    # -----------------------------------------------------------------------
    # one process per recording
    # -----------------------------------------------------------------------

    print(f"running the filter on {len(recording_dirs)} recordings in parallel...\n")
    with ProcessPoolExecutor(max_workers=len(recording_dirs)) as executor:
        running_recordings = [
            executor.submit(
                run_and_save_recording,
                recording_dir,
                section_length_seconds,
                version_dir,
                progress_bar_position,
            )
            for progress_bar_position, recording_dir in enumerate(recording_dirs)
        ]
        # same order as recording_dirs, waits until every process is finished
        report_rows = [running.result() for running in running_recordings]

    # -----------------------------------------------------------------------
    # report
    # -----------------------------------------------------------------------

    report_file = version_dir / section_file_name(
        REPORT_FILE_NAME, section_length_seconds
    )
    header_lines = [
        f"version: {version_dir.name}",
        f"description: {description}",
        f"section length: {f'{section_length_seconds} s' if section_length_seconds else 'whole recording'}",
        f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "run mode: parallel with face detections (fps only rough values)",
    ]
    save_report(report_rows, header_lines, report_file)
    description_file.write_text(f"{description}\n")

    print(CONSOLE_DIVIDER)
    print(pd.DataFrame(report_rows).to_string(index=False))
    print(f"\nreport saved to {report_file}")

    # desktop notification, so the end of the batch run is noticed without watching the console
    subprocess.run(["notify-send", "batch_run_filter", f"{version_dir.name} done"])


# ---------------------------------------------------------------------------
# one recording (runs in its own process)
# ---------------------------------------------------------------------------


def run_and_save_recording(
    recording_dir, section_length_seconds, version_dir, progress_bar_position
):
    """
    runs the filter on one recording, saves both histories and returns the report row,
    the filter itself stays in this process, only the report row (a dict) goes back
    """
    esekf, frame_finished_times = run_filter_on_recording(
        recording_dir, section_length_seconds, progress_bar_position
    )

    recording_output_dir = version_dir / recording_dir.name
    save_imu_history(
        esekf.imu_history,
        recording_output_dir
        / DATA_DIR_NAME
        / section_file_name(IMU_HISTORY_FILE_NAME, section_length_seconds),
    )
    save_filter_history(
        esekf.filter_history,
        recording_output_dir
        / DATA_DIR_NAME
        / section_file_name(FILTER_HISTORY_FILE_NAME, section_length_seconds),
    )
    (recording_output_dir / EVALUATION_DIR_NAME).mkdir(parents=True, exist_ok=True)

    return {
        "recording": recording_dir.name,
        **fps_per_third(frame_finished_times),
    }


# ---------------------------------------------------------------------------
# measurements for the report
# ---------------------------------------------------------------------------


def fps_per_third(frame_finished_times):
    """
    fps over the whole run and over each third of the processed frames (after the calibration),
    a third: frames between two boundaries divided by the time between them
    """
    times = np.asarray(frame_finished_times)
    last_index = len(times) - 1
    if last_index < 3:
        return {"frames processed": len(times)}

    boundary_indices = [0, last_index // 3, 2 * last_index // 3, last_index]
    fps = {
        "frames processed": len(times),
        "fps total": last_index / (times[last_index] - times[0]),
    }
    for third, third_name in enumerate(["first", "second", "last"]):
        start_index = boundary_indices[third]
        end_index = boundary_indices[third + 1]
        fps[f"fps {third_name} third"] = (end_index - start_index) / (
            times[end_index] - times[start_index]
        )
    return fps


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------


def save_report(report_rows, header_lines, report_file):
    """
    header lines start with #, long ones are wrapped onto several lines,
    each header line is one quoted cell, so commas in the description do not split it into columns
    (therefore pd.read_csv(comment="#") does not work, skip the header lines with skiprows instead)
    """
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", newline="") as file:
        header_writer = csv.writer(file, lineterminator="\n")
        for line in header_lines:
            for wrapped_line in textwrap.wrap(
                line, REPORT_HEADER_LINE_LENGTH, subsequent_indent="    "
            ):
                header_writer.writerow([f"# {wrapped_line}"])
        pd.DataFrame(report_rows).to_csv(file, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
