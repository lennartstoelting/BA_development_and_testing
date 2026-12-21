"""
RMSE of every error column of all evaluation/<global|local>/error_per_entity.csv of one version (prompted)
(create_error_per_entity_table.py, run that first), one table for all recordings:

    out/version results/<version>/rmse.csv            (next to report.csv)
    out/version results/<version>/rmse_readable.csv   the same, only for reading (never read it in code):
        scene name only, RB4 -> IMU, 3 decimals, match rate in %, written out column names,
        empty rows between global and local

Only true positives (match_status matched). Every row, also the summarizing ones, is computed directly
from all its matched rows (never by averaging RMSEs):

    RMSE = sqrt( 1/N sum_k e_k^2 ),   N = tp_amount

Rows, per frame of reference (global, local):
    every recording, then "all recordings" (all recordings pooled)
        RB1, RB2, RB3, RB4 (IMU), "all speakers" (RB1-3 pooled, without the IMU)

    tp_amount    number of matched rows
    match_rate   matched rows / video frames (all speakers: / (3 x video frames))
"""

import numpy as np
import pandas as pd

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.find_and_read_filter_runs_of_version import filter_runs
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

ERROR_PER_ENTITY_FILE_NAME = "error_per_entity.csv"
RMSE_FILE_NAME = "rmse.csv"
RMSE_READABLE_FILE_NAME = "rmse_readable.csv"
READABLE_EMPTY_ROWS = 3  # between global and local
ERROR_COLUMNS = [
    "x_error [m]",
    "y_error [m]",
    "z_error [m]",
    "euclid_distance_error [m]",
    "yaw_error [deg]",
    "pitch_error [deg]",
    "roll_error [deg]",
    "angle_error [deg]",
    "azimuth_error [deg]",
    "elevation_error [deg]",
]
SPEAKER_GT_IDS = ["RB1", "RB2", "RB3"]
IMU_GT_ID = "RB4"
ALL_RECORDINGS = "all recordings"
ALL_SPEAKERS = "all speakers"


def rmse_row(frame_of_reference, recording, gt_id, rows, video_frames):
    """
    rows: error_per_entity rows of this group (all match states),
    video_frames: number of video frames the rows belong to (per rigid body)
    """
    matched = rows[rows["match_status"] == "matched"]
    entities = rows["gt_id"].nunique()
    row = {
        "frame_of_reference": frame_of_reference,
        "recording": recording,
        "gt_id": gt_id,
        "tp_amount": len(matched),
        "match_rate": len(matched) / (entities * video_frames),
    }
    for column in ERROR_COLUMNS:
        # NaN if there is no value (no match, or azimuth / elevation of the IMU)
        values = matched[column].dropna()
        row[column] = np.sqrt(np.mean(values**2)) if len(values) > 0 else np.nan
    return row


def rmse_rows_of_group(frame_of_reference, recording, table, video_frames):
    """RB1-4 and all speakers of one recording (or all recordings pooled)"""
    rows = [
        rmse_row(frame_of_reference, recording, gt_id, table[table["gt_id"] == gt_id], video_frames)
        for gt_id in SPEAKER_GT_IDS + [IMU_GT_ID]
    ]
    rows.append(
        rmse_row(
            frame_of_reference,
            recording,
            ALL_SPEAKERS,
            table[table["gt_id"].isin(SPEAKER_GT_IDS)],
            video_frames,
        )
    )
    return rows


def rmse_table(version_dir):
    rows = []
    for frame_of_reference in PRED_AND_GT_FILES:
        tables = []
        for recording_dir in filter_runs(version_dir):
            error_file = recording_dir / EVALUATION_DIR_NAME / frame_of_reference / ERROR_PER_ENTITY_FILE_NAME
            if not error_file.is_file():
                print(
                    f"{recording_dir.name} {frame_of_reference}: no {ERROR_PER_ENTITY_FILE_NAME}, "
                    "run create_error_per_entity_table.py first"
                )
                continue
            table = pd.read_csv(error_file)
            video_frames = table["frame"].nunique()
            rows += rmse_rows_of_group(frame_of_reference, recording_dir.name, table, video_frames)
            tables.append((table, video_frames))
        if tables:
            all_recordings = pd.concat([table for table, _ in tables], ignore_index=True)
            all_video_frames = sum(video_frames for _, video_frames in tables)
            rows += rmse_rows_of_group(frame_of_reference, ALL_RECORDINGS, all_recordings, all_video_frames)
    return pd.DataFrame(rows)


def readable_rmse_table(table):
    """copy of the rmse table only for reading, see module docstring"""
    readable = table.copy()
    # "2026-11-24-12-08-11_Infostand" -> "Infostand", "all recordings" stays
    readable["recording"] = readable["recording"].str.rsplit("_", n=1).str[-1]
    readable["gt_id"] = readable["gt_id"].replace({IMU_GT_ID: "IMU"})
    readable["match_rate"] = (100 * readable["match_rate"]).round(1)
    readable[ERROR_COLUMNS] = readable[ERROR_COLUMNS].round(3)
    readable = readable.rename(
        columns={
            "frame_of_reference": "frame of reference",
            "gt_id": "entity",
            "tp_amount": "TP amount",
            "match_rate": "match rate [%]",
            # "x_error [m]" -> "x RMSE [m]"
            **{column: column.replace("_error", " RMSE").replace("_", " ") for column in ERROR_COLUMNS},
        }
    )
    # empty rows between the frames of reference
    empty_rows = pd.DataFrame(
        [[None] * len(readable.columns)] * READABLE_EMPTY_ROWS, columns=readable.columns
    )
    parts = []
    for frame_of_reference, part in readable.groupby("frame of reference", sort=False):
        if parts:
            parts.append(empty_rows)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def write_rmse_table_of_version(version_dir):
    """rmse.csv and rmse_readable.csv of version_dir, no prompts"""
    table = rmse_table(version_dir)
    table.to_csv(version_dir / RMSE_FILE_NAME, index=False)
    readable_rmse_table(table).to_csv(version_dir / RMSE_READABLE_FILE_NAME, index=False)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_rmse_table_of_version(version_dir)


if __name__ == "__main__":
    main()
