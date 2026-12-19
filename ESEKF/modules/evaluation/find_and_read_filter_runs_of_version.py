"""
The filter runs of one version (out/version results/<version>/), shared by the postprocessing scripts
in scripts/evaluation/batch_runs_in_parallel/ (postprocess_filter_results.py, postprocess_ground_truth.py).

A filter run is the filter history of one recording, written by
scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py (always the whole recording):
    <recording name>/read_only_data/filter_history_30hz.csv
Also reading a filter history, which both postprocessing scripts need.
"""

import pandas as pd

from esekf_config import DATA_DIR_NAME, FILTER_HISTORY_FILE_NAME

# state_part values, see Filter._log_full_state_30Hz, tentative speakers are "speaker (tentative)"
IMU_STATE_PART = "imu"
CONFIRMED_SPEAKER_STATE_PART = "speaker"


def filter_runs(version_dir):
    """every recording folder of version_dir that contains a read_only_data/filter_history_30hz.csv"""
    return [
        recording_dir
        for recording_dir in sorted(version_dir.iterdir())
        if data_file(recording_dir, FILTER_HISTORY_FILE_NAME).is_file()
    ]


def data_file(recording_dir, file_name):
    """<recording_dir>/read_only_data/<file_name>"""
    return recording_dir / DATA_DIR_NAME / file_name


def read_filter_history(filter_history_file):
    """speaker_id stays an integer column (empty for imu rows), the floats are read back exactly"""
    return pd.read_csv(
        filter_history_file,
        dtype={"speaker_id": "Int64"},
        float_precision="round_trip",
    )
