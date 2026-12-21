"""
Runs the filter with the current code over all recordings at once (one process per recording),
always with the cached face detections (out/cached_face_detections/<recording name>.npz, written by
batch_detect_and_cache_faces_of_all_recordings.py), and saves everything into one version folder:

out/version results/<version>/
    description.txt             what changed in this version, typed in once
    report.csv                  one row per recording: frames processed, fps
    <recording name>/
        read_only_data/         only read by the evaluation
            imu_history_110hz.csv
            filter_history_30hz.csv
            (after postprocessing: pred_global, pred_local, gt_global_aligned, gt_local)
        visualization/          later: videos and plots of this recording
        evaluation/
            global/             later: evaluation results of this recording, global frame
            local/              later: the same in the IMU frame

Every run covers the whole recordings.
The version name is typed in by the user, an existing version folder is used again
(existing files are overwritten).
The face detection is not part of this run (cached), so the fps in the report are not the real-time fps
of the full pipeline, for those use run_filter_on_recording() (scripts/single_runs/full esekf/run_filter.py).
"""

import csv
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    DATA_DIR_NAME,
    EVALUATION_DIR_NAME,
    GLOBAL_DIR_NAME,
    LOCAL_DIR_NAME,
    OUTPUT_DIR,
    FILTER_HISTORY_FILE_NAME,
    IMU_FILE_NAME,
    IMU_HISTORY_FILE_NAME,
    RECORDINGS_DIR,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.run_filter_on_recording_using_cached_face_detections import (
    run_filter_on_recording_using_cached_face_detections,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    find_recording_dirs,
    prompt_new_or_existing_version,
)
from modules.filter_runtime.run_filter_on_recording import (
    load_or_redill_filter_funcs,
    save_filter_history,
    save_imu_history,
)

# same folder as in batch_detect_and_cache_faces_of_all_recordings.py
CACHED_FACE_DETECTIONS_DIR = OUTPUT_DIR / "cached_face_detections"
REPORT_FILE_NAME = "report.csv"
VISUALIZATION_DIR_NAME = "visualization"
DESCRIPTION_FILE_NAME = "description.txt"
# longer header lines of the report are wrapped onto several lines
REPORT_HEADER_LINE_LENGTH = 100


def main():
    version_dir = prompt_new_or_existing_version(VERSION_RESULTS_DIR)
    description = prompt_description(version_dir)
    print(CONSOLE_DIVIDER)

    batch_run_filter_of_version(version_dir, description)

    # desktop notification, so the end of the batch run is noticed without watching the console
    subprocess.run(["notify-send", "batch_run_filter", f"{version_dir.name} done"])


def prompt_description(version_dir):
    """the description is typed in only once per version, later runs read it from the version folder"""
    description_file = version_dir / DESCRIPTION_FILE_NAME
    if description_file.is_file():
        description = description_file.read_text().strip()
        print(f"description: {description}")
        return description
    return input("What changed in this version? (a few words): ").strip()


def batch_run_filter_of_version(version_dir, description):
    """
    all recordings at once (one process each), report.csv and description.txt into version_dir, no prompts,
    stops with sys.exit before any process starts, if a cached face detection file is missing
    """
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, IMU_FILE_NAME)
    # check all caches before any process starts, so a missing one does not stop the run halfway
    missing_caches = [
        cached_face_detections_file(recording_dir)
        for recording_dir in recording_dirs
        if not cached_face_detections_file(recording_dir).is_file()
    ]
    if missing_caches:
        sys.exit(
            "\nno cached face detections for:\n"
            + "\n".join(f" - {file}" for file in missing_caches)
            + "\nrun batch_detect_and_cache_faces_of_all_recordings.py first\n"
        )

    # load once here, so the parallel processes do not all re-dill at the same time
    # when the filter functions are outdated, afterwards every process only loads the pkl
    load_or_redill_filter_funcs()

    # -----------------------------------------------------------------------
    # one process per recording
    # -----------------------------------------------------------------------

    print(f"running the filter on {len(recording_dirs)} recordings in parallel...\n")
    with ProcessPoolExecutor(
        max_workers=len(recording_dirs),
        # one lock shared by all processes, so their progress bars do not draw over each other
        initializer=tqdm.set_lock,
        initargs=(tqdm.get_lock(),),
    ) as executor:
        running_recordings = [
            executor.submit(
                run_and_save_recording,
                recording_dir,
                version_dir,
                progress_bar_position,
            )
            for progress_bar_position, recording_dir in enumerate(recording_dirs)
        ]
        # same order as recording_dirs, waits until every process is finished
        report_rows = [running.result() for running in running_recordings]
    # the cursor is still at the first progress bar, move it below all of them
    print("\n" * len(recording_dirs))

    # -----------------------------------------------------------------------
    # report
    # -----------------------------------------------------------------------

    report_file = version_dir / REPORT_FILE_NAME
    header_lines = [
        f"version: {version_dir.name}",
        f"description: {description}",
        f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "run mode: parallel, cached face detections (fps without face detection, not real-time fps)",
    ]
    save_report(report_rows, header_lines, report_file)
    (version_dir / DESCRIPTION_FILE_NAME).write_text(f"{description}\n")

    print(CONSOLE_DIVIDER)
    print(pd.DataFrame(report_rows).to_string(index=False))
    print(f"\nreport saved to {report_file}")


# ---------------------------------------------------------------------------
# one recording (runs in its own process)
# ---------------------------------------------------------------------------


def run_and_save_recording(recording_dir, version_dir, progress_bar_position):
    """
    runs the filter on one whole recording with its cached face detections,
    saves both histories and returns the report row,
    the filter itself stays in this process, only the report row (a dict) goes back
    """
    esekf, frame_finished_times = run_filter_on_recording_using_cached_face_detections(
        recording_dir, cached_face_detections_file(recording_dir), progress_bar_position
    )

    recording_output_dir = version_dir / recording_dir.name
    save_imu_history(
        esekf.imu_history,
        recording_output_dir
        / DATA_DIR_NAME
        / IMU_HISTORY_FILE_NAME,
    )
    save_filter_history(
        esekf.filter_history,
        recording_output_dir
        / DATA_DIR_NAME
        / FILTER_HISTORY_FILE_NAME,
    )
    (recording_output_dir / VISUALIZATION_DIR_NAME).mkdir(parents=True, exist_ok=True)
    for frame_of_reference_dir_name in [GLOBAL_DIR_NAME, LOCAL_DIR_NAME]:
        (recording_output_dir / EVALUATION_DIR_NAME / frame_of_reference_dir_name).mkdir(
            parents=True, exist_ok=True
        )

    return {
        "recording": recording_dir.name,
        **fps_per_third(frame_finished_times),
    }


def cached_face_detections_file(recording_dir):
    return CACHED_FACE_DETECTIONS_DIR / f"{recording_dir.name}.npz"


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
