"""
Physical, system and noise constants.
No dependencies on the definitions, filter_defs.py imports from here (not the other way around).
"""

import numpy as np

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


# physical constants
GRAVITY_CONSTANT = 9.80665
g2ms2 = lambda g: g * GRAVITY_CONSTANT

# system constants
# \Delta p_{I \to c}
IMU_CAM_TRANSLATION = [0, -0.0013, -0.00662]
# \Delta q_{I \to c}
IMU_CAM_ROTATION = [np.cos(-np.deg2rad(102) / 2), np.sin(-np.deg2rad(102) / 2), 0, 0]
# the camera frame is the OpenCV / Neon scene camera frame (x right, y down, z forward),
# Delta q above rotates it into the imu frame (x right, y forward, z up)
# OpenCV camera frame -> frame with imu axes (x right, y forward, z up), only used for FACING_CAMERA
C_FROM_OPENCV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
# orientation of a face looking straight back into the camera, expressed in the OpenCV camera frame
# (Rz(180°) in imu axes, turned into OpenCV axes)
FACING_CAMERA = C_FROM_OPENCV.T @ np.diag([-1.0, -1.0, 1.0])
# InspireFace face detection: faces with a confidence <= this are dropped by the detector
# (InspireFace default is 0.5, set explicitly in run_face_detection.py)
FACE_DETECTION_CONFIDENCE_THRESHOLD = 0.5
# data assignment: detected faces and speakers further apart than this are never paired (m)
ASSIGNMENT_DISTANCE_THRESHOLD = 0.5
# a new speaker has to be updated this often within this many video frames after being added,
# otherwise it is removed again
SPEAKER_CONFIRMATION = {
    "required updates": 3,
    "within frames": 5,
}

# length of timewindow at the start for imu calibration in seconds
CALIBRATION_DT = 3

# gravity update: only triggered while the accelerometer seems to measure nothing but gravity,
# i.e. no linear acceleration (constant velocity is fine), checked with these two thresholds
# |(||a|| - g)| < GRAVITY_MATCH_ACCEL_THRESHOLD  [m/s^2]
GRAVITY_MATCH_ACCEL_THRESHOLD = 0.3
# ||omega|| < GRAVITY_MATCH_GYRO_THRESHOLD  [rad/s], proxy: head rotations mostly come with linear acceleration
# GRAVITY_MATCH_GYRO_THRESHOLD = 0.1  # old
GRAVITY_MATCH_GYRO_THRESHOLD = 0.05  # tested against OptiTrack (test_6): fewer but cleaner gravity updates

# accelerometer / gyroscope noise spectral density from the datasheet
ACCEL_NSD_MU_G = 230  # mug/√Hz
GYRO_NSD_DEG = 0.015  # deg/s/√Hz


def imu_noise_impulse_variances(imu_sample_freq):
    """
    NSD -> sigma (times sqrt of bandwidth) -> variance -> times dt^2, with dt = 1 / f:
    (NSD * sqrt(f))^2 * (1 / f)^2 = NSD^2 / f
    imu_sample_freq is measured from the timestamps during the calibration (Filter._calibration_step)
    """
    return {
        "delta_v_n": ((g2ms2(ACCEL_NSD_MU_G * 1e-6) * np.sqrt(imu_sample_freq)) ** 2)
        * ((1 / imu_sample_freq) ** 2),
        "delta_theta_n": ((np.deg2rad(GYRO_NSD_DEG) * np.sqrt(imu_sample_freq)) ** 2)
        * ((1 / imu_sample_freq) ** 2),
    }


# ---------------------------------------------------------------------------
# noise variances and initial variances (added to the components in filter_defs.py)
# ---------------------------------------------------------------------------

# variance per component, keyed by the component "var"
NOISE_VARIANCES = {
    # imu noise impulses (discrete time) -> Q
    # "delta_v_n" and "delta_theta_n" depend on the imu sample frequency, see imu_noise_impulse_variances()
    "delta_a_b_n": 9e-9,  # guess
    "delta_omega_b_n": 4e-12,  # guess
    # speaker noise impulses (discrete time) -> Q
    "delta_v_s_n": 1e-8,  # guess
    "delta_theta_s_n": 1e-8,  # guess
    # measurement noise -> W
    # "w_g": 2.5e-3,  # guess (old)
    "w_g": 4.5e-3,  # tuned: NIS ~3 on static recordings (real accel noise ~3x datasheet)
    "w_p_s": 2.5e-4,  # guess
    "w_theta_s": 2.5e-4,  # guess
    "w_p": 2.5e-5,  # guess
    "w_psi": 5e-6,  # guess
}

# initial variance per error state component, keyed by the component "var" -> P
INITIAL_VARIANCES = {
    # imu error state
    "delta_p": 1e-3,  # guess
    "delta_v": 1e-3,  # guess
    "delta_theta": 5e-3,  # guess
    # "delta_a_b": 0.06,  # guess (old)
    "delta_a_b": 1e-3,  # tuned: bias settles in <2 s instead of 20-140 s (only together with delta_omega_b!)
    # "delta_omega_b": 2e-3,  # guess (old)
    "delta_omega_b": 1e-7,  # tuned: matches calibration mean accuracy, yaw drift 35-108 -> 1-4 deg/min
    # speaker error state
    "delta_p_s": 1e-4,  # guess
    "delta_v_s": 1e-5,  # guess
    "delta_theta_s": 1e-6,  # guess
}
