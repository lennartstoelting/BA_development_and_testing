"""
At a glance overview of one version (prompted), a few values collected from the other tables:

    report.csv   (batch_run_filter.py, count_speaker_ids.py) fps total, ids confirmed
    rmse.csv     (create_rmse_table.py)       euclid distance and angle RMSE of the IMU and all speakers
    hota.csv     (create_hota_table.py)       HOTA, DetA, AssA

    -> out/version results/<version>/metrics_summary.csv

Only for reading (never read it in code): rows global / local x recordings (scene name only),
3 decimals, empty rows between global and local, the column names say what is better:
    ↑ higher is better, ↓ lower is better, → 3 closest to 3 is best (3 persons)
fps and ids come from the filter run, so they are the same for global and local.
"""

import numpy as np
import pandas as pd

from esekf_config import PRED_AND_GT_FILES, VERSION_RESULTS_DIR
from modules.evaluation.read_and_update_report_of_version import (
    RECORDING_COLUMN,
    read_report_of_version,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

RMSE_FILE_NAME = "rmse.csv"
HOTA_FILE_NAME = "hota.csv"
METRICS_SUMMARY_FILE_NAME = "metrics_summary.csv"
SUMMARY_EMPTY_ROWS = 3  # between global and local
IMU_GT_ID = "RB4"
ALL_SPEAKERS = "all speakers"

# summary column -> (source table, gt_id of rmse.csv or None, source column)
SUMMARY_COLUMNS = {
    "fps ↑": ("report", None, "fps total"),
    "confirmed ids → 3": ("report", None, "ids confirmed"),
    "IMU distance RMSE [m] ↓": ("rmse", IMU_GT_ID, "euclid_distance_error [m]"),
    "speakers distance RMSE [m] ↓": ("rmse", ALL_SPEAKERS, "euclid_distance_error [m]"),
    "IMU angle RMSE [deg] ↓": ("rmse", IMU_GT_ID, "angle_error [deg]"),
    "speakers angle RMSE [deg] ↓": ("rmse", ALL_SPEAKERS, "angle_error [deg]"),
    "HOTA ↑": ("hota", None, "HOTA"),
    "DetA ↑": ("hota", None, "DetA"),
    "AssA ↑": ("hota", None, "AssA"),
}


def scene_name(recording_name):
    """ "2026-11-24-12-08-11_Infostand" -> "Infostand" """
    return recording_name.rsplit("_", 1)[-1]


def summary_value(tables, frame_of_reference, recording, source, gt_id, column):
    table = tables[source]
    rows = table[table[RECORDING_COLUMN] == recording]
    if source != "report":
        rows = rows[rows["frame_of_reference"] == frame_of_reference]
    if gt_id is not None:
        rows = rows[rows["gt_id"] == gt_id]
    return rows[column].item() if len(rows) == 1 else np.nan


def metrics_summary(version_dir):
    _, report = read_report_of_version(version_dir)
    tables = {
        "report": report,
        "rmse": pd.read_csv(version_dir / RMSE_FILE_NAME),
        "hota": pd.read_csv(version_dir / HOTA_FILE_NAME),
    }
    empty_rows = pd.DataFrame(
        [[None] * (2 + len(SUMMARY_COLUMNS))] * SUMMARY_EMPTY_ROWS,
        columns=["frame of reference", "recording", *SUMMARY_COLUMNS],
    )
    parts = []
    for frame_of_reference in PRED_AND_GT_FILES:
        rows = []
        for recording in report[RECORDING_COLUMN]:
            row = {"frame of reference": frame_of_reference, "recording": scene_name(recording)}
            for summary_column, (source, gt_id, column) in SUMMARY_COLUMNS.items():
                row[summary_column] = summary_value(
                    tables, frame_of_reference, recording, source, gt_id, column
                )
            rows.append(row)
        if parts:
            parts.append(empty_rows)
        parts.append(pd.DataFrame(rows).round(3))
    return pd.concat(parts, ignore_index=True)


def write_metrics_summary_of_version(version_dir):
    """metrics_summary.csv of version_dir, no prompts"""
    metrics_summary(version_dir).to_csv(version_dir / METRICS_SUMMARY_FILE_NAME, index=False)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_metrics_summary_of_version(version_dir)


if __name__ == "__main__":
    main()
