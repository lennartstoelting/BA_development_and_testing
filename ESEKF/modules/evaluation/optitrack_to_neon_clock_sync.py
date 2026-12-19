"""
The one place for the clock synchronization between the Neon (scene video, IMU, filter) and OptiTrack.

OptiTrack time t_OT = "Time (Seconds)" column, seconds since the "Capture Start Time" in the header (local time).
Neon timestamps are unix time in ns. Per recording a constant offset Δ (Neon clock - OptiTrack clock):

    t_Neon = t_start + Δ + t_OT
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

# Capture Start Time is the local time of the OptiTrack PC (24 h)
OPTITRACK_TIME_ZONE = ZoneInfo("Europe/Berlin")
# Neon clock - OptiTrack clock after the wall clock alignment [s],
# cross correlation of |omega| (gyro vs. RB4), fit_imu_to_rigid_body_rotation.py (17.12.)
CLOCK_OFFSET_SECONDS = {
    "2026-11-24-11-46-40_Kartenspiel": 0.126,
    "2026-11-24-12-08-11_Infostand": 0.136,
    "2026-11-24-12-15-41_Museum": 0.134,
    "2026-11-24-12-25-13_Bahnhofshalle": 0.112,
}


def capture_start_seconds(header):
    """Capture Start Time of a Motive header (rows of strings) as unix time [s]"""
    start_text = header[0][header[0].index("Capture Start Time") + 1].strip()
    start = datetime.strptime(start_text, "%Y-%m-%d %H.%M.%S.%f")
    return start.replace(tzinfo=OPTITRACK_TIME_ZONE).timestamp()


def time_in_optitrack(header, timestamp_ns, recording_name):
    """Neon timestamp [ns] (scalar or array) -> OptiTrack Time [s]"""
    return np.asarray(timestamp_ns) / 1e9 - (
        capture_start_seconds(header) + CLOCK_OFFSET_SECONDS[recording_name]
    )


def neon_timestamp_ns(header, optitrack_time, recording_name):
    """OptiTrack Time [s] (scalar or array) -> Neon timestamp [ns] (int64), the start in integer ns so no precision is lost"""
    start_ns = int(round(capture_start_seconds(header) * 1e6)) * 1000  # Capture Start Time has ms resolution
    offset_and_time_ns = np.round(
        (CLOCK_OFFSET_SECONDS[recording_name] + np.asarray(optitrack_time)) * 1e9
    ).astype(np.int64)
    return start_ns + offset_and_time_ns
