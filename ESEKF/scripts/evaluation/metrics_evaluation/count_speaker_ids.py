"""
Counts the speaker ids of every recording of one version (prompted) and writes them into its report.csv,
no ground truth needed.

    out/version results/<version>/<recording name>/read_only_data/filter_history_30hz.csv
        -> four columns in out/version results/<version>/report.csv (row of that recording)

Only the columns timestamp_ns, state_part and speaker_id of the filter history are read
(the unprocessed batch run result, so the tentative speakers are still in it).
Every speaker row (state_part "speaker" or "speaker (tentative)") counts:
    ids all                 different speaker ids, tentative or confirmed
    ids confirmed           different speaker ids that were confirmed at least once
    ids confirmed at end    confirmed speakers in the block of the last video frame
    max ids in one frame    most speakers in one video frame block, tentative ones included,
                            because they are part of the filter state (and of P) as well
"""

import pandas as pd

from esekf_config import FILTER_HISTORY_FILE_NAME, VERSION_RESULTS_DIR
from modules.evaluation.find_and_read_filter_runs_of_version import (
    CONFIRMED_SPEAKER_STATE_PART,
    IMU_STATE_PART,
    data_file,
    filter_runs,
)
from modules.evaluation.read_and_update_report_of_version import (
    update_report_of_version,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

ID_COLUMNS = ["timestamp_ns", "state_part", "speaker_id"]


def count_speaker_ids(filter_history_file):
    """the four id counts of one filter history"""
    history = pd.read_csv(
        filter_history_file, usecols=ID_COLUMNS, dtype={"speaker_id": "Int64"}
    )
    last_timestamp = history["timestamp_ns"].iloc[-1]
    speaker_rows = history[history["state_part"] != IMU_STATE_PART]
    confirmed_rows = speaker_rows[
        speaker_rows["state_part"] == CONFIRMED_SPEAKER_STATE_PART
    ]
    return {
        "ids all": speaker_rows["speaker_id"].nunique(),
        "ids confirmed": confirmed_rows["speaker_id"].nunique(),
        "ids confirmed at end": int(
            (confirmed_rows["timestamp_ns"] == last_timestamp).sum()
        ),
        # frames without any speaker have no speaker rows, they would count 0
        "max ids in one frame": int(
            speaker_rows.groupby("timestamp_ns").size().max()
            if len(speaker_rows)
            else 0
        ),
    }


def count_speaker_ids_of_version(version_dir):
    """every recording of version_dir with a filter history, no prompts"""
    recording_dirs = filter_runs(version_dir)
    if not recording_dirs:
        print(f"no {FILTER_HISTORY_FILE_NAME} in any recording folder of this version")
        return
    id_counts = {}
    for recording_dir in recording_dirs:
        id_counts[recording_dir.name] = count_speaker_ids(
            data_file(recording_dir, FILTER_HISTORY_FILE_NAME)
        )
        print(f"{recording_dir.name}: {id_counts[recording_dir.name]}")
    update_report_of_version(version_dir, id_counts)
    print(CONSOLE_DIVIDER)
    print(f"id counts written to {version_dir / 'report.csv'}")


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    count_speaker_ids_of_version(version_dir)


if __name__ == "__main__":
    main()
