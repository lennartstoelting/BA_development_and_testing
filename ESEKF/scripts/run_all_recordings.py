"""
Runs the filter with the current code over all recordings at once (one process per recording)
and saves everything into one version folder:

out/<version>/
    report_<length>s.csv        one row per recording: fps, number of speaker ids, ...
    <recording name>/
        imu_history_110hz_<length>s.csv
        filter_history_30hz_<length>s.csv
        evaluation/             later: visualizations and evaluation of this recording

The version name is typed in by the user, an existing version folder is used again
(files with the same section length are overwritten).
The recordings run in parallel, so the fps are only a rough value, for exact fps run them one after another.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from esekf_config import (
    FILTER_FUNCS_DIR,
    FILTER_HISTORY_FILE_NAME,
    IMU_FILE_NAME,
    IMU_HISTORY_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    OUTPUT_DIR,
    RECORDINGS_DIR,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    find_recording_dirs,
    prompt_section_length,
    section_file_name,
)
from run_filter import (
    load_or_redill_filter_funcs,
    run_filter_on_recording,
    save_filter_history,
    save_imu_history,
)

DEFAULT_SECTION_LENGTH_SECONDS = 120
REPORT_FILE_NAME = "report.csv"
EVALUATION_DIR_NAME = "evaluation"
# folders in out/ that are not versions
NOT_A_VERSION_DIR_NAMES = [FILTER_FUNCS_DIR.name, INTERMEDIATE_TESTS_DIR.name]


def main():
    # -----------------------------------------------------------------------
    # prompts
    # -----------------------------------------------------------------------

    version_dir = OUTPUT_DIR / prompt_version_name()
    section_length_seconds = prompt_section_length(DEFAULT_SECTION_LENGTH_SECONDS)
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

    report_file = version_dir / section_file_name(REPORT_FILE_NAME, section_length_seconds)
    header_lines = [
        f"version: {version_dir.name}",
        f"description: {description}",
        f"section length: {section_length_seconds or 'whole recording'} s",
        f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "run mode: parallel (fps only rough values)",
    ]
    save_report(report_rows, header_lines, report_file)

    print(CONSOLE_DIVIDER)
    print(pd.DataFrame(report_rows).to_string(index=False))
    print(f"\nreport saved to {report_file}")


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def prompt_version_name():
    """type a new version name or the name of an existing one, the folder is created later"""
    existing_versions = sorted(
        directory.name
        for directory in OUTPUT_DIR.iterdir()
        if directory.is_dir() and directory.name not in NOT_A_VERSION_DIR_NAMES
    )
    print("\nExisting versions:\n")
    for version_name in existing_versions:
        print(f"  {version_name}")
    if not existing_versions:
        print("  (none yet)")
    print("\n q     - abort script")
    version_name = input(
        "\nType a new version name (e.g. v1 increased variance for Q) or an existing one: "
    ).strip()

    if version_name == "q":
        sys.exit("\naborted script execution\n")
    if version_name == "" or version_name in NOT_A_VERSION_DIR_NAMES:
        sys.exit(f'\n"{version_name}" can not be used as a version name\n')

    if version_name in existing_versions:
        print(f'\n > existing version "{version_name}", files with the same length are overwritten')
    else:
        print(f'\n > new version "{version_name}"')
    print(CONSOLE_DIVIDER)
    return version_name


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
        recording_output_dir / section_file_name(IMU_HISTORY_FILE_NAME, section_length_seconds),
    )
    save_filter_history(
        esekf.filter_history,
        recording_output_dir
        / section_file_name(FILTER_HISTORY_FILE_NAME, section_length_seconds),
    )
    (recording_output_dir / EVALUATION_DIR_NAME).mkdir(parents=True, exist_ok=True)

    return {
        "recording": recording_dir.name,
        **fps_per_third(frame_finished_times),
        **speaker_id_counts(esekf),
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


def speaker_id_counts(esekf):
    """
    all ids ever given out (tentative ones included), all ids that were confirmed at least once,
    and the ids still in the state after the last processed frame
    """
    if not esekf.filter_history:
        return {"ids all": esekf._next_speaker_id}

    # columns: [timestamp_ns, elapsed_time, state_part, speaker_id, *state], see Filter._log_full_state
    history = pd.DataFrame(
        [row[:4] for row in esekf.filter_history],
        columns=["timestamp_ns", "elapsed_time", "state_part", "speaker_id"],
    )
    speaker_rows = history[history["state_part"] != "imu"]
    confirmed_rows = speaker_rows[speaker_rows["state_part"] == "speaker"]
    last_frame_rows = speaker_rows[
        speaker_rows["timestamp_ns"] == history["timestamp_ns"].iloc[-1]
    ]
    return {
        "ids all": esekf._next_speaker_id,
        "ids confirmed": confirmed_rows["speaker_id"].nunique(),
        "ids remaining at end": len(last_frame_rows),
        "ids confirmed remaining at end": (last_frame_rows["state_part"] == "speaker").sum(),
    }


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------


def save_report(report_rows, header_lines, report_file):
    """header lines start with #, read the report back with pd.read_csv(report_file, comment="#")"""
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w") as file:
        for line in header_lines:
            file.write(f"# {line}\n")
        pd.DataFrame(report_rows).to_csv(file, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
