import sympy as sym

from modules.definitions.filter_defs import get_sympy_vec
from modules.definitions.imu_kinematics_sym import dt, p, q, v
from modules.definitions.helper_funcs import (
    R,
    left_quat_matrix,
    quat_from_axis_angle,
    quat_inv,
)

# ---------------------------------------------------------------------------
# fixed values
# ---------------------------------------------------------------------------

# \Delta p_{I \to c}
imu_cam_x_translation = 0
imu_cam_y_translation = sym.Symbol(r"\Delta{p}_y", negative=True)
imu_cam_z_translation = sym.Symbol(r"\Delta{p}_z", negative=True)
imu_cam_translation_sym = sym.Matrix(
    [imu_cam_x_translation, imu_cam_y_translation, imu_cam_z_translation]
)


# \Delta q_{I \to c}
imu_cam_w_rotation = sym.Symbol(r"\Delta{q}_w", real=True)
imu_cam_x_rotation = sym.Symbol(r"\Delta{q}_x", real=True)
imu_cam_y_rotation = 0
imu_cam_z_rotation = 0
imu_cam_rotation = sym.Matrix(
    [imu_cam_w_rotation, imu_cam_x_rotation, imu_cam_y_rotation, imu_cam_z_rotation]
)

# fake velocity measurement, values in constants.py (SPEAKER_INFLUENCE_SIGMA_IN_M, IMU_WEIGHT_AMONG_SPEAKERS)
rbf_sigma_in_velocity_correction = sym.Symbol(r"\sigma", real=True, positive=True)
imu_weight_in_velocity_correction = sym.Symbol(r"w_{IMU}", real=True, nonnegative=True)

# ---------------------------------------------------------------------------
# nominal state
# ---------------------------------------------------------------------------

p_s = get_sympy_vec("p_s")
v_s = get_sympy_vec("v_s")
q_s = get_sympy_vec("q_s")

x_s = sym.Matrix.vstack(p_s, v_s, q_s)

# kinematics

# continuous
p_s_dot = v_s
v_s_dot = sym.zeros(3, 1)
q_s_dot = sym.zeros(4, 1)

x_s_dot = sym.Matrix.vstack(p_s_dot, v_s_dot, q_s_dot)

# discrete
f_p_s = p_s + v_s * dt
f_v_s = v_s
f_q_s = q_s

f_x_s = sym.Matrix.vstack(f_p_s, f_v_s, f_q_s)

# ---------------------------------------------------------------------------
# error state
# ---------------------------------------------------------------------------

delta_p_s = get_sympy_vec("delta_p_s")
delta_v_s = get_sympy_vec("delta_v_s")
delta_theta_s = get_sympy_vec("delta_theta_s")

delta_x_s = sym.Matrix.vstack(delta_p_s, delta_v_s, delta_theta_s)

# kinematics

# dontinuous
delta_a_s_per = get_sympy_vec("delta_a_s_per")
delta_omega_s_per = get_sympy_vec("delta_omega_s_per")

delta_p_s_dot = delta_v_s
delta_v_s_dot = delta_a_s_per
delta_theta_s_dot = delta_omega_s_per  # not defined, das muss ich noch ausarbeiten

delta_x_s_dot = sym.Matrix.vstack(delta_p_s_dot, delta_v_s_dot, delta_theta_s_dot)

# discrete
delta_v_s_n = get_sympy_vec("delta_v_s_n")
delta_theta_s_n = get_sympy_vec("delta_theta_s_n")

delta_x_s_n = sym.Matrix.vstack(delta_v_s_n, delta_theta_s_n)

f_delta_p_s = delta_p_s + delta_v_s * dt
f_delta_v_s = delta_v_s + delta_v_s_n
f_delta_theta_s = delta_theta_s + delta_theta_s_n

f_delta_x_s = sym.Matrix.vstack(f_delta_p_s, f_delta_v_s, f_delta_theta_s)

# ---------------------------------------------------------------------------
# true state
# ---------------------------------------------------------------------------

p_s_true = p_s + delta_p_s
v_s_true = v_s + delta_v_s
q_s_true = left_quat_matrix(q_s) * quat_from_axis_angle(delta_theta_s, small_angle=True)

x_s_true = sym.Matrix.vstack(p_s_true, v_s_true, q_s_true)

# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------

p_h_s = R(imu_cam_rotation).T * (R(q).T * (p_s - p) - imu_cam_translation_sym)
q_h_s = left_quat_matrix(quat_inv(left_quat_matrix(q) * imu_cam_rotation)) * q_s

# camera -> world: inverse of the measurement function above,
# not a measurement itself, only for initializing a new speaker from one face detection

# measured face pose relative to the camera (OpenCV frame)
y_p_s = get_sympy_vec("y_p_s")
y_q_s = get_sympy_vec("y_q_s")
y_face = sym.Matrix.vstack(y_p_s, y_q_s)

p_s_from_face = p + R(q) * (imu_cam_translation_sym + R(imu_cam_rotation) * y_p_s)
q_s_from_face = left_quat_matrix(left_quat_matrix(q) * imu_cam_rotation) * y_q_s

# fake velocity: weight w_j of one speaker in the mean velocity, rbf kernel over its distance to the imu
speaker_weight_in_velocity_correction = sym.exp(
    -((p_s - p).T * (p_s - p))[0] / (2 * rbf_sigma_in_velocity_correction**2)
)

# \bar v = (A + sum_j B_j) / (w_imu + sum_j C_j), the blocks only depend on the imu and one speaker
# (like p_h_s), they get summed up over all speakers at runtime (func_and_matrix_assembly)
velocity_correction_numerator_imu_part = (
    imu_weight_in_velocity_correction * v
)  # A = w_imu v
velocity_correction_numerator_speaker_part = (
    speaker_weight_in_velocity_correction * v_s
)  # B_j = w_j v_s_j
velocity_correction_denominator_speaker_part = sym.Matrix(
    [speaker_weight_in_velocity_correction]
)  # C_j = w_j
