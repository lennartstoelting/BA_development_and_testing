"""
HOTA summary of all evaluation/<global|local>/hota_per_alpha.csv of one version (prompted)
(create_hota_per_alpha_table.py, run that first), one table for all recordings:

    out/version results/<version>/hota.csv            (next to report.csv and rmse.csv)
    out/version results/<version>/hota_readable.csv   the same, only for reading (never read it in code):
        scene name only, 3 decimals (counts 1), empty rows between global and local

Rows, per frame of reference (global, local): every recording, then "all recordings".
Columns: the mean over the 19 α of every hota_per_alpha column (as trackeval reports HOTA),
LocA only over the α with HOTA_TP > 0 (trackeval sets LocA = 1 for an α without TP).

"all recordings": the recordings combined per α with trackeval HOTA().combine_sequences
(TP, FN, FP summed, AssA, AssRe, AssPr, LocA weighted by TP, the rest recomputed from these),
then the mean over α as for a single recording, never a mean of the recording values.
"""

import numpy as np
import pandas as pd
from trackeval.metrics import HOTA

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

HOTA_PER_ALPHA_FILE_NAME = "hota_per_alpha.csv"
HOTA_FILE_NAME = "hota.csv"
HOTA_READABLE_FILE_NAME = "hota_readable.csv"
READABLE_EMPTY_ROWS = 3  # between global and local
ALL_RECORDINGS = "all recordings"
HOTA_FIELDS = ["HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"]
COUNT_FIELDS = ["HOTA_TP", "HOTA_FN", "HOTA_FP"]


def mean_over_alpha(per_alpha):
    """per_alpha: {field: array over α}, :return: {field: mean over α}, LocA only over α with TP"""
    means = {field: float(np.mean(per_alpha[field])) for field in HOTA_FIELDS + COUNT_FIELDS}
    has_tp = np.asarray(per_alpha["HOTA_TP"]) > 0
    means["LocA"] = (
        float(np.mean(np.asarray(per_alpha["LocA"])[has_tp])) if has_tp.any() else np.nan
    )
    return means


def combine_recordings(per_alpha_tables):
    """all recordings per α, trackeval HOTA().combine_sequences, :return: {field: array over α}"""
    all_res = {
        name: {field: table[field].to_numpy(dtype=float) for field in HOTA_FIELDS + COUNT_FIELDS}
        for name, table in per_alpha_tables.items()
    }
    return HOTA().combine_sequences(all_res)


def hota_table(version_dir):
    rows = []
    for frame_of_reference in PRED_AND_GT_FILES:
        per_alpha_tables = {}
        for recording_dir in filter_runs(version_dir):
            hota_file = (
                recording_dir / EVALUATION_DIR_NAME / frame_of_reference / HOTA_PER_ALPHA_FILE_NAME
            )
            if not hota_file.is_file():
                print(
                    f"{recording_dir.name} {frame_of_reference}: no {HOTA_PER_ALPHA_FILE_NAME}, "
                    "run create_hota_per_alpha_table.py first"
                )
                continue
            per_alpha_tables[recording_dir.name] = pd.read_csv(hota_file)
        for recording, table in per_alpha_tables.items():
            rows.append(
                {
                    "frame_of_reference": frame_of_reference,
                    "recording": recording,
                    **mean_over_alpha(table),
                }
            )
        if per_alpha_tables:
            rows.append(
                {
                    "frame_of_reference": frame_of_reference,
                    "recording": ALL_RECORDINGS,
                    **mean_over_alpha(combine_recordings(per_alpha_tables)),
                }
            )
    return pd.DataFrame(rows)


def readable_hota_table(table):
    """copy of the hota table only for reading, see module docstring"""
    readable = table.copy()
    # "2026-11-24-12-08-11_Infostand" -> "Infostand", "all recordings" stays
    readable["recording"] = readable["recording"].str.rsplit("_", n=1).str[-1]
    readable[HOTA_FIELDS] = readable[HOTA_FIELDS].round(3)
    readable[COUNT_FIELDS] = readable[COUNT_FIELDS].round(1)
    readable = readable.rename(columns={"frame_of_reference": "frame of reference"})
    # empty rows between the frames of reference
    empty_rows = pd.DataFrame(
        [[None] * len(readable.columns)] * READABLE_EMPTY_ROWS, columns=readable.columns
    )
    parts = []
    for _, part in readable.groupby("frame of reference", sort=False):
        if parts:
            parts.append(empty_rows)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def write_hota_table_of_version(version_dir):
    """hota.csv and hota_readable.csv of version_dir, no prompts"""
    table = hota_table(version_dir)
    table.to_csv(version_dir / HOTA_FILE_NAME, index=False)
    readable_hota_table(table).to_csv(version_dir / HOTA_READABLE_FILE_NAME, index=False)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_hota_table_of_version(version_dir)


if __name__ == "__main__":
    main()
