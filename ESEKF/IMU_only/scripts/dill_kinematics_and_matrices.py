import dill
import sympy as sym
from scipy.linalg import block_diag
from enum import StrEnum


from config import FILTER_FUNCS_FILE  # must come before the modules imports
from modules import *
from modules.imu_kinematics_sym import *
from modules.speaker_kinematics_sym import *


def assert_inputs_match(expr, input_symbols, name):
    input_set = set(input_symbols)

    # in expr, but not lambdified (would become a global)
    missing = expr.free_symbols - input_set
    # lambdified, but not in expr -> suspicious
    unused = input_set - expr.free_symbols

    if missing:
        raise ValueError(
            f"CRITICAL: {name} forgot to include these symbols in lambdify: {missing}"
        )
    if unused:
        raise ValueError(
            f"WARNING-level strict: {name} has unused lambdify inputs "
            f"(not in {name} expression): {unused}"
        )


def JQJ_T(number_of_speakers: int = 0):
    """Build diagonal discrete process noise covariance (J @ Q @ J.T) for IMU and speakers."""
    if number_of_speakers < 0:
        raise ValueError("number_of_speakers must be non-negative.")

    # this might travel into the definitions module later
    variance_accel = ((g2ms2(230 * 1e-6) * np.sqrt(IMU_SAMPLE_FREQ)) ** 2) * (
        (1 / IMU_SAMPLE_FREQ) ** 2
    )
    variance_gyro = ((np.deg2rad(0.015) * np.sqrt(IMU_SAMPLE_FREQ)) ** 2) * (
        (1 / IMU_SAMPLE_FREQ) ** 2
    )

    imu_process_noise_j = [
        *([0] * 3),  # position
        *([variance_accel] * 3),  # velocity
        *([variance_gyro] * 3),  # orientation
        *([9e-9] * 3),  # accel_bias, guessed
        *([4e-12] * 3),  # gyro_bias, guessed
    ]

    speaker_process_noise_j = [
        *([0.0] * 3),  # position
        *([1e-8] * 3),  # velocity, guessed
        *([1e-8] * 3),  # orientation, guessed
    ]

    JQJ_T_imu = np.diag(imu_process_noise_j)
    JQJ_T_speaker = np.diag(speaker_process_noise_j)

    JQJ_T_combined = block_diag(JQJ_T_imu, *([JQJ_T_speaker] * number_of_speakers))

    return JQJ_T_combined


def initialize_P():
    """right after calibration, we have only the IMU and no speakers.
    At t_0, we start with the beginning uncertainties for the IMU states

    Returns:
        np.ndarray: the initial P with zero speakers in the scene
    """
    initial_variances = [
        *([1e-3] * 3),  # position, guessed
        *([1e-3] * 3),  # velocity, guessed
        *([5e-3] * 3),  # orientation, guessed
        *([0.06] * 3),  # accel_bias, guessed
        *([2e-3] * 3),  # gyro_bias, guessed
    ]

    initial_P = np.diag(initial_variances)

    return initial_P


# -----------------------------------
# Idee für die vier möglichen Sachen Messungen in h
class type_of_measurement(StrEnum):
    gravity = "gravity"
    fake_position = "fake_position"


def myfunc(something: type_of_measurement):
    something = type_of_measurement(something)
    print(something)


myfunc(type_of_measurement.gravity)
# -----------------------------------


def build_filter_funcs():
    # func: IMU nominal kinematics (prediction step)

    # func: Speaker nominal kinematics (prediction step)

    # func: IMU true state (injection step)

    # func: Speaker true state (injection step)

    # func: measurement h
    #       - gravity
    #       - face detection measurement
    #       - fake global position
    #       - fake yaw

    # matrix: initial P IMU (done)

    # matrix: initial P speaker

    # matrix: IMU error state kinematics jacobian F

    # matrix: speaker error state kinematics jacobian F

    # matrix: JQJ^T for IMU (done)

    # matrix: JQJ^T for speaker (done)

    # matrix: measurement jacobian H
    # way more construction needed

    # matrix: measurement noise W
    # for all 4 four measurements distinct
    pass
