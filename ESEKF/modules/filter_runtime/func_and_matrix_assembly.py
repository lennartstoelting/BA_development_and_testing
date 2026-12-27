"""
Runtime assembly of the filter matrices for N speakers (numpy only, no sympy).

`funcs` is always the dict of lambdified functions from one of the two pkl, loaded with
load_filter_funcs() (discrete time by default, continuous time only for the observability
analysis). What each function does and how to call it: DISCRETE_FILTER_FUNCS,
CONTINUOUS_FILTER_FUNCS and MEASUREMENT_FUNCS in filter_defs.py. Measurements are applied sequentially, one call
per measurement (a face is one measurement: position + orientation together, one call per
speaker).
"""

from itertools import chain

import dill
import numpy as np
from scipy.linalg import block_diag

from modules.definitions.constants import (
    GRAVITY_CONSTANT,
    IMU_WEIGHT_AMONG_SPEAKERS,
    imu_noise_impulse_variances,
)
from modules.definitions.filter_defs import (
    CONTINUOUS_FILTER_FUNCS,
    DISCRETE_FILTER_FUNCS,
    MEASUREMENT_FUNCS,
    LEN_DELTA_X_IMU,
    LEN_DELTA_X_S,
    LEN_X_IMU,
    LEN_X_S,
    MEASUREMENT_NOISE_COMPONENTS,
    MeasurementType,
    get_def,
)
from modules.definitions.helper_funcs import (
    R,
    hash_files,
    left_quat_matrix,
    normalize_vector,
    quat_inv,
)

# ---------------------------------------------------------------------------
# loading the dilled functions
# ---------------------------------------------------------------------------


class OutdatedFilterFuncsError(RuntimeError):
    """if the pkl was built from older versions of the source files (hash mismatch)"""


def load_filter_funcs(path, sources):
    """
    loads the lambdified functions from the pkl at `path` and checks that it was built
    from the current versions of the `sources` files (FILTER_FUNCS_SOURCES in esekf_config.py)
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found, run scripts/dill_kinematics_and_matrices.py first"
        )

    with open(path, "rb") as f:
        filter_funcs = dill.load(f)

    if filter_funcs["source_hash"] != hash_files(sources):
        raise OutdatedFilterFuncsError(
            f"{path.name} is outdated: one of the source files changed since it was "
            "built, run scripts/dill_kinematics_and_matrices.py again"
        )

    return filter_funcs["funcs"]


# ---------------------------------------------------------------------------
# general helpers
# ---------------------------------------------------------------------------


# every var is unique over the three lists, so a function can be looked up in all of them
ALL_FILTER_FUNCS = DISCRETE_FILTER_FUNCS + CONTINUOUS_FILTER_FUNCS + MEASUREMENT_FUNCS


def evaluate(funcs, var, **inputs):
    """
    calls a dilled function with the inputs named in filter_defs.py, e.g.
    evaluate(funcs, "F_imu_discrete", x_imu=..., u_tilde=..., dt=...)
    """
    input_names = get_def(var, "var", node=ALL_FILTER_FUNCS)["inputs"]
    args = chain.from_iterable(np.atleast_1d(inputs[name]) for name in input_names)
    return np.asarray(funcs[var](*args), dtype=float)


def _diag_block_matrix(imu_block, speaker_block, number_of_speakers: int):
    """block diagonal of one imu block followed by N times the speaker block"""
    if number_of_speakers < 0:
        raise ValueError("number_of_speakers must be non-negative.")
    return block_diag(imu_block, *([speaker_block] * number_of_speakers))


def _diag_matrix(vector_name: str, key: str):
    vec = list(chain.from_iterable(c[key] for c in get_def(vector_name)["components"]))
    return np.diag(vec)


def number_of_speakers(x):
    n, rest = divmod(len(x) - LEN_X_IMU, LEN_X_S)
    if rest != 0 or n < 0:
        raise ValueError(f"state length {len(x)} does not match 16 + 10*N")
    return n


def imu_block(x):
    return x[:LEN_X_IMU]


def speaker_block(x, i):
    start = LEN_X_IMU + i * LEN_X_S
    return x[start : start + LEN_X_S]


def speaker_error_slice(i):
    start = LEN_DELTA_X_IMU + i * LEN_DELTA_X_S
    return slice(start, start + LEN_DELTA_X_S)


# ---------------------------------------------------------------------------
# error state covariance
# ---------------------------------------------------------------------------


# initial error state covariance
P0_IMU = _diag_matrix("imu error state", "initial variance")
P0_SPEAKER = _diag_matrix("speaker error state", "initial variance")


def build_P0(number_of_speakers: int = 0):
    """initial error state covariance, right after calibration usually with zero speakers"""
    return _diag_block_matrix(P0_IMU, P0_SPEAKER, number_of_speakers)


def append_speaker_state_and_covariance(x, x_s_init, P, P_s_init=P0_SPEAKER):
    """
    appends a new speaker to the state, without cross covariances (simplification),
    P_s_init (9x9) defaults to the initial variances from constants.py
    """
    return np.concatenate([x, x_s_init]), block_diag(P, P_s_init)


def remove_speaker_state_and_covariance(x, P, speaker_index):
    """
    removes one speaker from the state, the opposite of append_speaker_state_and_covariance,
    speakers behind it move one block forward (their index decreases by one)
    """
    nominal_start = LEN_X_IMU + speaker_index * LEN_X_S
    nominal_indices = np.arange(nominal_start, nominal_start + LEN_X_S)
    error_slice = speaker_error_slice(speaker_index)
    error_indices = np.arange(error_slice.start, error_slice.stop)

    x = np.delete(x, nominal_indices)
    P = np.delete(np.delete(P, error_indices, axis=0), error_indices, axis=1)
    return x, P


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------


def predict_nominal_state(funcs, x, u, dt):
    x_imu = evaluate(
        funcs, "f_imu", x_imu=imu_block(x), u_tilde=u, g=GRAVITY_CONSTANT, dt=dt
    ).flatten()
    q_slice = get_def("imu orientation")["slice"]
    x_imu[q_slice] = normalize_vector(x_imu[q_slice])

    blocks = [x_imu]
    for i in range(number_of_speakers(x)):
        x_s = evaluate(funcs, "f_s", x_s=speaker_block(x, i), dt=dt).flatten()
        q_s_slice = get_def("speaker orientation")["slice"]
        x_s[q_s_slice] = normalize_vector(x_s[q_s_slice])
        blocks.append(x_s)
    return np.concatenate(blocks)


def build_F(funcs, x, u, dt):
    F_imu = evaluate(funcs, "F_imu_discrete", x_imu=imu_block(x), u_tilde=u, dt=dt)
    F_s = evaluate(funcs, "F_s_discrete", dt=dt)
    return _diag_block_matrix(F_imu, F_s, number_of_speakers(x))


def build_F_continuous(funcs, x, u):
    """continuous time error state jacobian, only for the observability analysis"""
    F_imu = evaluate(funcs, "F_imu_continuous", x_imu=imu_block(x), u_tilde=u)
    F_s = evaluate(funcs, "F_s_continuous")
    return _diag_block_matrix(F_imu, F_s, number_of_speakers(x))


# process noise covariance of the noise impulses (discrete time),
# the imu part depends on the measured imu sample frequency, see build_Q_imu()
Q_SPEAKER = _diag_matrix("speaker noise impulses (discrete time)", "noise variance")


def build_Q_imu(imu_sample_freq):
    """
    process noise covariance of the imu noise impulses (discrete time),
    accel and gyro noise from imu_noise_impulse_variances() (depend on the sample frequency),
    the bias noise impulses from NOISE_VARIANCES in constants.py
    """
    frequency_dependent_variances = imu_noise_impulse_variances(imu_sample_freq)
    variances = []
    for component in get_def("imu noise impulses (discrete time)")["components"]:
        if component["var"] in frequency_dependent_variances:
            variances += [frequency_dependent_variances[component["var"]]] * len(
                component["dims"]
            )
        else:
            variances += component["noise variance"]
    return np.diag(variances)


def build_JQJ_T(funcs, number_of_speakers: int, imu_sample_freq):
    J_imu = evaluate(funcs, "J_imu")
    J_s = evaluate(funcs, "J_s")
    Q_imu = build_Q_imu(imu_sample_freq)
    return _diag_block_matrix(
        J_imu @ Q_imu @ J_imu.T, J_s @ Q_SPEAKER @ J_s.T, number_of_speakers
    )


# ---------------------------------------------------------------------------
# correction
# ---------------------------------------------------------------------------


def _measurement_inputs(x, speaker_index):
    inputs = {"x_imu": imu_block(x), "g": GRAVITY_CONSTANT}
    if speaker_index is not None:
        inputs["x_s"] = speaker_block(x, speaker_index)
    return inputs


def predict_measurement(
    funcs, measurement_type: MeasurementType, x, speaker_index=None, speaker_indices=None
):
    """
    speaker_index: the one speaker of a face measurement
    speaker_indices: the speakers in the fake velocity measurement, None = all speakers,
        this module only knows x and not the speaker registry, so filter_class uses it to
        filter out the tentative speakers and only pass the confirmed ones (tentative speakers
        start with v_s = 0 and would pull v_bar towards zero)
    """
    measurement_type = MeasurementType(measurement_type)
    if measurement_type == MeasurementType.FAKE_VELOCITY:
        numerator, denominator = _fake_velocity_numerator_and_denominator(
            funcs, x, speaker_indices
        )
        return numerator / denominator

    inputs = _measurement_inputs(x, speaker_index)
    return evaluate(funcs, f"h_{measurement_type}", **inputs).flatten()


def build_H(
    funcs, measurement_type: MeasurementType, x, speaker_index=None, speaker_indices=None
):
    """H for one measurement, already placed in the full error state width 15 + 9N"""
    measurement_type = MeasurementType(measurement_type)
    if measurement_type == MeasurementType.FAKE_VELOCITY:
        return _build_H_fake_velocity(funcs, x, speaker_indices)

    inputs = _measurement_inputs(x, speaker_index)

    H_imu = np.atleast_2d(evaluate(funcs, f"H_{measurement_type}_imu", **inputs))
    H = np.zeros(
        (H_imu.shape[0], LEN_DELTA_X_IMU + number_of_speakers(x) * LEN_DELTA_X_S)
    )
    H[:, :LEN_DELTA_X_IMU] = H_imu

    if measurement_type == MeasurementType.FACE:
        H[:, speaker_error_slice(speaker_index)] = evaluate(
            funcs, f"H_{measurement_type}_speaker", **inputs
        )

    return H


def _fake_velocity_speaker_indices(x, speaker_indices):
    if speaker_indices is None:
        return range(number_of_speakers(x))
    return speaker_indices


def _fake_velocity_numerator_and_denominator(funcs, x, speaker_indices):
    """
    v_bar = (A + sum_j B_j) / (w_imu + sum_j C_j), the blocks A, B_j, C_j come from the pkl,
    w_imu is the same value that got substituted in the dill script (IMU_WEIGHT_AMONG_SPEAKERS)
    """
    numerator = evaluate(funcs, "h_fake_velocity_imu", x_imu=imu_block(x)).flatten()
    denominator = IMU_WEIGHT_AMONG_SPEAKERS
    for i in _fake_velocity_speaker_indices(x, speaker_indices):
        inputs = _measurement_inputs(x, i)
        numerator = numerator + evaluate(funcs, "h_fake_velocity_speaker", **inputs).flatten()
        denominator += evaluate(funcs, "h_fake_velocity_speaker_weight", **inputs).item()
    return numerator, denominator


def _build_H_fake_velocity(funcs, x, speaker_indices):
    """
    quotient rule on v_bar = (A + sum_j B_j) / (w_imu + sum_j C_j):
        H_imu   = (dA/d(delta_x_imu) + sum_j [dB_j/d(delta_x_imu) - v_bar dC_j/d(delta_x_imu)]) / denominator
        H_s_j   = (dB_j/d(delta_x_s_j) - v_bar dC_j/d(delta_x_s_j)) / denominator
    every speaker adds its part to the imu block (through the imu position in its weight w_j)
    """
    numerator, denominator = _fake_velocity_numerator_and_denominator(
        funcs, x, speaker_indices
    )
    mean_velocity = numerator / denominator

    H = np.zeros((3, LEN_DELTA_X_IMU + number_of_speakers(x) * LEN_DELTA_X_S))
    H[:, :LEN_DELTA_X_IMU] = evaluate(funcs, "H_fake_velocity_imu", x_imu=imu_block(x))

    for i in _fake_velocity_speaker_indices(x, speaker_indices):
        inputs = _measurement_inputs(x, i)
        # fmt: off
        dB_imu = evaluate(funcs, "H_fake_velocity_speaker_to_imu", **inputs)
        dB_speaker = evaluate(funcs, "H_fake_velocity_speaker", **inputs)
        dC_imu = evaluate(funcs, "H_fake_velocity_speaker_weight_to_imu", **inputs).reshape(-1)
        dC_speaker = evaluate(funcs, "H_fake_velocity_speaker_weight", **inputs).reshape(-1)
        # fmt: on
        H[:, :LEN_DELTA_X_IMU] += dB_imu - np.outer(mean_velocity, dC_imu)
        H[:, speaker_error_slice(i)] = dB_speaker - np.outer(mean_velocity, dC_speaker)

    return H / denominator


# measurement noise covariance per measurement type
W = {
    measurement_type.value: np.diag(
        list(
            chain.from_iterable(get_def(var, "var")["noise variance"] for var in vars_)
        )
    )
    for measurement_type, vars_ in MEASUREMENT_NOISE_COMPONENTS.items()
}


def build_W(measurement_type: MeasurementType):
    return W[MeasurementType(measurement_type)]


# ---------------------------------------------------------------------------
# innovation
# ---------------------------------------------------------------------------


def innovation(measurement_type: MeasurementType, y, h):
    """innovation y - h, for angles and quaternions not a plain subtraction"""
    measurement_type = MeasurementType(measurement_type)

    if measurement_type == MeasurementType.FACE:
        r_p = y[:3] - h[:3]
        # small rotation from predicted to measured quaternion: q_h^-1 ⊗ y_q ≈ [1, δθ/2]
        q_err = left_quat_matrix(quat_inv(h[3:])) @ y[3:]
        if q_err[0] < 0:  # q and -q are the same rotation, take the short way
            q_err = -q_err
        return np.concatenate([r_p, 2 * q_err[1:]])

    if measurement_type == MeasurementType.FAKE_YAW:
        # wrap to [-pi, pi)
        return (np.atleast_1d(y - h) + np.pi) % (2 * np.pi) - np.pi

    return y - h


def kalman_gain_that_ignores_yaw_correction(K, x):
    """
    gravity holds no information about the yaw (rotation around the world up axis), but through the
    cross covariances in P the EKF would still correct it, so the orientation error rows of K are
    projected onto the plane orthogonal to the world up axis, expressed in the body frame
    (delta_theta is a local error, q_true = q * delta_q):
        K_theta <- (I - u u^T) K_theta,   u = R(q)^T e_z
    the other rows (e.g. gyro bias) stay as they are, the P update uses this K (Joseph form)
    """
    q_slice = get_def("imu orientation")["slice"]
    up_in_body = R(x[q_slice]).T @ np.array([0.0, 0.0, 1.0])
    projection = np.eye(3) - np.outer(up_in_body, up_in_body)
    K = K.copy()
    delta_theta_slice = get_def("imu orientation error")["slice"]
    K[delta_theta_slice] = projection @ K[delta_theta_slice]
    return K


# ---------------------------------------------------------------------------
# injection
# ---------------------------------------------------------------------------


def inject_error(funcs, x, delta_x):
    """true state = nominal state ⊕ error state, blockwise, quaternions normalized"""
    x_imu = evaluate(
        funcs, "x_imu_true", x_imu=imu_block(x), delta_x_imu=delta_x[:LEN_DELTA_X_IMU]
    ).flatten()
    q_slice = get_def("imu orientation")["slice"]
    x_imu[q_slice] = normalize_vector(x_imu[q_slice])

    blocks = [x_imu]
    for i in range(number_of_speakers(x)):
        x_s = evaluate(
            funcs,
            "x_s_true",
            x_s=speaker_block(x, i),
            delta_x_s=delta_x[speaker_error_slice(i)],
        ).flatten()
        q_s_slice = get_def("speaker orientation")["slice"]
        x_s[q_s_slice] = normalize_vector(x_s[q_s_slice])
        blocks.append(x_s)
    return np.concatenate(blocks)
