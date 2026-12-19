"""
Reading the report.csv of one version (out/version results/<version>/report.csv, written by
scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py) and adding the columns of an evaluation metric.

The report starts with header lines that begin with # (some are quoted by the csv writer, because of commas,
long ones are wrapped onto several lines), then one row per recording with the column "recording".
The header lines are kept exactly as they are, only the table below them changes.
"""

import io

import pandas as pd

REPORT_FILE_NAME = "report.csv"
RECORDING_COLUMN = "recording"


def read_report_of_version(version_dir):
    """header lines (list of str, unchanged) and the table (DataFrame) of the report"""
    lines = (version_dir / REPORT_FILE_NAME).read_text().splitlines(keepends=True)
    header_line_count = 0
    for line in lines:
        if not line.lstrip('"').startswith("#"):
            break
        header_line_count += 1
    header_lines = lines[:header_line_count]
    table = pd.read_csv(io.StringIO("".join(lines[header_line_count:])))
    return header_lines, table


def update_report_of_version(version_dir, metric_rows):
    """
    metric_rows: {recording name: {column name: value}}, the values go into the row of that recording,
    columns that already exist are overwritten (the script ran again), new ones are added at the end
    """
    header_lines, table = read_report_of_version(version_dir)
    metrics = pd.DataFrame.from_dict(metric_rows, orient="index")
    table = table.drop(columns=[c for c in metrics.columns if c in table.columns])
    table = table.merge(
        metrics, left_on=RECORDING_COLUMN, right_index=True, how="left"
    )
    with open(version_dir / REPORT_FILE_NAME, "w", newline="") as file:
        file.writelines(header_lines)
        table.to_csv(file, index=False, float_format="%.2f")
