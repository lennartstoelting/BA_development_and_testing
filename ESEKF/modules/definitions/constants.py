"""Physical, system and noise constants."""

import numpy as np

# ---------------------------------------------------------------------------
# non-tunable constants
# ---------------------------------------------------------------------------

GRAVITY_CONSTANT = 9.80665
g2ms2 = lambda g: g * GRAVITY_CONSTANT

# camera calibration
# global frame (r right, y forward, z up)
# Neon scene camera frame (x right, y down, z forward)

# the IMU is not in the same place as the camera, this is their translation and rotation:
# \Delta p_{I \to c}
IMU_CAM_TRANSLATION = [0, -0.0013, -0.00662]
# \Delta q_{I \to c}
IMU_CAM_ROTATION = [np.cos(-np.deg2rad(102) / 2), np.sin(-np.deg2rad(102) / 2), 0, 0]

# orientation of a face looking straight back into the camera, expressed in the OpenCV /neon camera frame
# (Rz(180°) in imu axes, turned into OpenCV axes)
_c_from_openCV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
FACING_CAMERA = _c_from_openCV.T @ np.diag([-1.0, -1.0, 1.0])

# Neon scene camera intrinsics, factory calibration of our glasses
# (identical in the calibration.bin of every recording, checked by check_neon_calibration)
NEON_CAMERA_MATRIX = np.array(
    [
        [885.3211752603086, 0.0, 820.2907996995798],
        [0.0, 885.0208333819692, 582.95784200661],
        [0.0, 0.0, 1.0],
    ]
)
# k1 k2 p1 p2 k3 k4 k5 k6 (OpenCV rational model)
NEON_DISTORTION_COEFFICIENTS = np.array(
    [
        -0.12851284310099986,
        0.10888229057009356,
        -0.00039292702521032103,
        -0.0006529433573265782,
        -0.0026668176267132223,
        0.16256777937412853,
        0.059961243927170026,
        0.01882227274821874,
    ]
)


def check_neon_calibration(calibration_path):
    """
    makes sure the calibration.bin of a recording matches the constants above
    (e.g. not recorded with different glasses)
    calibration.bin layout (Neon): 1 byte version, 6 bytes serial number,
    9 float64 scene camera matrix, 8 float64 distortion coefficients,
    then the eye camera values (not needed here)
    """
    raw_bytes = np.fromfile(calibration_path, dtype=np.uint8)
    camera_matrix = np.frombuffer(raw_bytes[7:79].tobytes(), dtype="<f8").reshape(3, 3)
    distortion_coefficients = np.frombuffer(raw_bytes[79:143].tobytes(), dtype="<f8")
    assert np.array_equal(
        camera_matrix, NEON_CAMERA_MATRIX
    ), f"camera matrix in {calibration_path} differs from NEON_CAMERA_MATRIX"
    assert np.array_equal(
        distortion_coefficients, NEON_DISTORTION_COEFFICIENTS
    ), f"distortion coefficients in {calibration_path} differ from NEON_DISTORTION_COEFFICIENTS"


# ---------------------------------------------------------------------------
# tunable constants
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# IMU
# ---------------------------------------------------------------------------

# length of timewindow at the start for imu calibration
# [seconds]
CALIBRATION_DT = 3

# gravity update: only triggered while the accelerometer seems to measure nothing but gravity,
# i.e. no linear acceleration (constant velocity is fine), checked with these two thresholds
# |(||a|| - g)| < GRAVITY_MATCH_ACCEL_THRESHOLD  [m/s^2]
GRAVITY_MATCH_ACCEL_THRESHOLD = 0.3
# ||omega|| < GRAVITY_MATCH_GYRO_THRESHOLD  [rad/s]
GRAVITY_MATCH_GYRO_THRESHOLD = 0.05

# ---------------------------------------------------------------------------
# fake position measurement (and weighting of the speakers around the imu)
# ---------------------------------------------------------------------------

# y of the fake position measurement: the scene stays on average around the start,
# the glasses are ~1 m above the floor on average
FAKE_POSITION_ANCHOR = np.array([0.0, 0.0, 1.0])

SPEAKER_INFLUENCE_SIGMA_IN_M = (
    2.0  # sigma: weight drops to ~0.61 at sigma and ~0.14 at 2 sigma distance
)
IMU_WEIGHT_AMONG_SPEAKERS = 0.3  # w_imu: weight of the imu itself (1 = like a speaker right next to it)
TRUST_WITHOUT_SPEAKERS = 0.1  # alpha_0: alpha(S) when no speaker is near
EFFECTIVE_SPEAKERS_FOR_63_PERCENT_TRUST = 1.0  # S_0: saturation scale of alpha(S)
MIN_KAPPA = (
    0.01  # lower border of kappa, so the noise W = ... / kappa never divides by zero
)


# ---------------------------------------------------------------------------
# face detection and assignment
# ---------------------------------------------------------------------------


# faces with a confidence <= this are dropped by the detector
# (InspireFace default is 0.5)
FACE_DETECTION_CONFIDENCE_THRESHOLD = 0.5

# data assignment: detected faces and speakers further apart than this are never paired
# in meters
ASSIGNMENT_DISTANCE_THRESHOLD = 0.5

# a new speaker has to be updated this often within this many video frames after being added,
# otherwise it is removed again
SPEAKER_CONFIRMATION = {
    "required updates": 7,
    "within frames": 10,
}

# a confirmed speaker is removed again when it was not updated for this many video frames
# (30 fps -> 900 frames = 30 s) or when it is further away from the imu than this (in meters)
SPEAKER_REMOVAL = {
    "unseen frames": (lambda number_of_speakers: 40000 / (number_of_speakers + 1) ** 2),
    "max distance": 15.0,
}


# ---------------------------------------------------------------------------
# noise variances and initial variances (added to the components in filter_defs.py)
# ---------------------------------------------------------------------------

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


# variance per component, keyed by the component "var"
NOISE_VARIANCES = {
    # imu noise impulses (discrete time) -> Q
    # "delta_v_n" and "delta_theta_n" depend on the imu sample frequency, see imu_noise_impulse_variances()
    "delta_a_b_n": 9e-9,  # guess
    "delta_omega_b_n": 4e-12,  # guess
    # speaker noise impulses (discrete time) -> Q
    "delta_v_s_n": 5e-5,  # guess
    "delta_theta_s_n": 1e-6,  # guess
    # measurement noise -> W
    "w_g": 4.5e-3,  # guess
    "w_p_s": 2.5e-4,  # guess
    "w_theta_s": 2.5e-4,  # guess
    "w_p": [9.0, 9.0, 0.04],  # guess, x y: ~3 m, z: ~0.2 m, gets divided by dt alpha(S) kappa
    "w_v": 1e-2,  # placeholder, gets scaled by alpha(S) and kappa later
    "w_psi": 5e-6,  # guess
}

# initial variance per error state component, keyed by the component "var" -> P
INITIAL_VARIANCES = {
    # imu error state
    "delta_p": 1e-3,  # guess
    "delta_v": 1e-3,  # guess
    "delta_theta": 5e-3,  # guess
    "delta_a_b": 1e-3,  # guess
    "delta_omega_b": 1e-7,  # guess
    # speaker error state
    "delta_p_s": 1e-4,  # guess
    "delta_v_s": 1e-5,  # guess
    "delta_theta_s": 1e-6,  # guess
}
