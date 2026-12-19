"""
The filter runs of one version (out/version results/<version>/), shared by the postprocessing scripts
in scripts/evaluation/data_pre_and_post_processing/.

A filter run is one filter history in the data folder of a recording:
    filter_history_30hz.csv (whole recording) or filter_history_30hz_<length>s.csv (first <length> s)
all files of the same run carry the same section suffix (section_file_name).
Also reading a filter history, which both postprocessing scripts need.
"""

import re

import pandas as pd

from esekf_config import DATA_DIR_NAME, FILTER_HISTORY_FILE_NAME
from modules.filter_runtime.recording_selection import section_file_name

# state_part values, see Filter._log_full_state_30Hz, tentative speakers are "speaker (tentative)"
IMU_STATE_PART = "imu"
CONFIRMED_SPEAKER_STATE_PART = "speaker"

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


def filter_runs(version_dir):
    """[(recording_dir, section_length_seconds)] of every filter history in the data folders of version_dir"""
    return [
        (recording_dir, section_length_seconds)
        for recording_dir in sorted(version_dir.iterdir())
        if recording_dir.is_dir()
        for section_length_seconds in section_lengths_of_filter_runs(
            recording_dir / DATA_DIR_NAME
        )
    ]


def data_file(recording_dir, file_name, section_length_seconds):
    """<recording_dir>/data/<file_name with the section suffix of the run>"""
    return (
        recording_dir / DATA_DIR_NAME / section_file_name(file_name, section_length_seconds)
    )


def read_filter_history(filter_history_file):
    """speaker_id stays an integer column (empty for imu rows), the floats are read back exactly"""
    return pd.read_csv(
        filter_history_file,
        dtype={"speaker_id": "Int64"},
        float_precision="round_trip",
    )
