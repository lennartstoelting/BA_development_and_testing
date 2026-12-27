"""
Derives all kinematics and measurement functions blockwise with sympy, lambdifies them
and dills them into two pkl (esekf_config.py), both as
    {"source_hash": <hash of FILTER_FUNCS_SOURCES>, "funcs": {<var>: <lambdified function>}}
    - DISCRETE_FILTER_FUNCS_FILE: discrete kinematics + measurements (used by the filter)
    - CONTINUOUS_FILTER_FUNCS_FILE: continuous kinematics + measurements (observability)

- what is in "funcs" and how to call it: modules/filter_defs.py
  (DISCRETE_FILTER_FUNCS, CONTINUOUS_FILTER_FUNCS, MEASUREMENT_FUNCS)
- how the blocks get assembled for N speakers at runtime: modules/filter_runtime/func_and_matrix_assembly.py
- rerun this script after every change in one of FILTER_FUNCS_SOURCES (esekf_config.py),
  loading an outdated pkl raises an error because the hash doesn't match anymore
"""

import dill
import sympy as sym

from esekf_config import (
    CONTINUOUS_FILTER_FUNCS_FILE,
    DISCRETE_FILTER_FUNCS_FILE,
    FILTER_FUNCS_SOURCES,
)
from modules.definitions.constants import (
    IMU_CAM_ROTATION,
    IMU_CAM_TRANSLATION,
    IMU_WEIGHT_AMONG_SPEAKERS,
    SPEAKER_INFLUENCE_SIGMA_IN_M,
)
from modules.definitions.filter_defs import (
    CONTINUOUS_FILTER_FUNCS,
    DISCRETE_FILTER_FUNCS,
    MEASUREMENT_FUNCS,
    get_def,
)
from modules.definitions.helper_funcs import hash_files, left_quat_matrix, quat_inv
from modules.definitions.imu_kinematics_sym import (
    delta_x_imu,
    delta_x_imu_dot,
    delta_x_n_imu,
    dt,
    f_delta_x_imu,
    f_x_imu,
    g_h,
    gravity_sym,
    p_h,
    psi_h,
    u_tilde,
    x_imu,
    x_imu_dot,
    x_imu_true,
)
from modules.definitions.speaker_kinematics_sym import (
    delta_x_s,
    delta_x_s_dot,
    delta_x_s_n,
    f_delta_x_s,
    f_x_s,
    imu_cam_w_rotation,
    imu_cam_x_rotation,
    imu_cam_y_translation,
    imu_cam_z_translation,
    imu_weight_in_velocity_correction,
    p_h_s,
    p_s_from_face,
    q_h_s,
    q_s_from_face,
    rbf_sigma_in_velocity_correction,
    velocity_correction_denominator_speaker_part,
    velocity_correction_numerator_imu_part,
    velocity_correction_numerator_speaker_part,
    x_s,
    x_s_dot,
    x_s_true,
    y_face,
)

# block names used as "inputs" in the filter funcs lists -> sympy symbols
INPUT_SYMBOLS = {
    "x_imu": list(x_imu),
    "x_s": list(x_s),
    "u_tilde": list(u_tilde),
    "delta_x_imu": list(delta_x_imu),
    "delta_x_s": list(delta_x_s),
    "g": [gravity_sym],
    "dt": [dt],
    "y_face": list(y_face),
}

# fixed imu -> camera offset (\Delta p_{I \to c}, \Delta q_{I \to c}) gets substituted
# by its numerical values, the symbolic x component of the translation and the
# y, z components of the rotation are already defined as 0
assert IMU_CAM_TRANSLATION[0] == 0 and IMU_CAM_ROTATION[2:] == [0, 0]
IMU_CAM_SUBS = {
    imu_cam_y_translation: IMU_CAM_TRANSLATION[1],
    imu_cam_z_translation: IMU_CAM_TRANSLATION[2],
    imu_cam_w_rotation: IMU_CAM_ROTATION[0],
    imu_cam_x_rotation: IMU_CAM_ROTATION[1],
}

# fixed values of the fake velocity measurement, substituted by their numerical values
VELOCITY_CORRECTION_SUBS = {
    rbf_sigma_in_velocity_correction: SPEAKER_INFLUENCE_SIGMA_IN_M,
    imu_weight_in_velocity_correction: IMU_WEIGHT_AMONG_SPEAKERS,
}


# ---------------------------------------------------------------------------
# sympy helpers
# ---------------------------------------------------------------------------


def assert_inputs_match(expr, input_symbols, name, allow_unused=False):
    input_set = set(input_symbols)

    # in expr, but not lambdified (would become a global)
    missing = expr.free_symbols - input_set
    # lambdified, but not in expr -> suspicious
    unused = input_set - expr.free_symbols

    if missing:
        raise ValueError(
            f"CRITICAL: {name} forgot to include these symbols in lambdify: {missing}"
        )
    if unused and not allow_unused:
        raise ValueError(
            f"WARNING-level strict: {name} has unused lambdify inputs "
            f"(not in {name} expression): {unused}"
        )


def error_state_jacobian(expr, delta_x):
    """d expr / d delta_x evaluated at delta_x = 0"""
    jacobian = expr.jacobian(delta_x).subs({var: 0 for var in delta_x})
    return sym.simplify(jacobian)


def measurement_jacobian(h, x, x_true, delta_x):
    """H = dh/dx * dx_true/d(delta_x), evaluated at delta_x = 0 (chain rule)"""
    H = h.jacobian(x) * x_true.jacobian(delta_x)
    H = H.subs({var: 0 for var in delta_x})
    return sym.simplify(H)


def orientation_residual_jacobian(q_h, x, x_true, delta_x):
    """
    Jacobian of the 3D orientation residual
        r = 2 * vec(q_h(x)^-1 ⊗ y_q)
    with respect to delta_x. For y_q = q_h(x_true) this is the small rotation from
    the predicted to the measured quaternion, so r ≈ H @ delta_x.
    """
    q_h_true = q_h.subs(dict(zip(x, x_true)), simultaneous=True)
    r = 2 * (left_quat_matrix(quat_inv(q_h)) * q_h_true)[1:, :]
    return r.jacobian(delta_x).subs({var: 0 for var in delta_x})


# ---------------------------------------------------------------------------
# derivation
# ---------------------------------------------------------------------------


def derive_discrete_expressions():
    """all sympy expressions, keyed by the function var in DISCRETE_FILTER_FUNCS"""
    return {
        # imu
        "f_imu": f_x_imu,
        "F_imu_discrete": error_state_jacobian(f_delta_x_imu, delta_x_imu),
        "J_imu": error_state_jacobian(f_delta_x_imu, delta_x_n_imu),
        "x_imu_true": x_imu_true,
        # speaker
        "f_s": f_x_s,
        "F_s_discrete": error_state_jacobian(f_delta_x_s, delta_x_s),
        "J_s": error_state_jacobian(f_delta_x_s, delta_x_s_n),
        "x_s_true": x_s_true,
    }


def derive_measurement_expressions():
    """all sympy expressions, keyed by the function var in MEASUREMENT_FUNCS"""

    # face detection of one speaker (position + orientation relative to camera)
    x_imu_s = sym.Matrix.vstack(x_imu, x_s)
    delta_x_imu_s = sym.Matrix.vstack(delta_x_imu, delta_x_s)
    x_imu_s_true = sym.Matrix.vstack(x_imu_true, x_s_true)

    p_h_face = p_h_s.subs(IMU_CAM_SUBS)
    q_h_face = q_h_s.subs(IMU_CAM_SUBS)

    # prediction h stays the full quaternion (7 values),
    # the innovation (see func_and_matrix_assembly.innovation) and therefore H are 3 + 3 dimensional
    len_delta_x_imu = get_def("imu error state")["len"]
    H_face = sym.Matrix.vstack(
        measurement_jacobian(p_h_face, x_imu_s, x_imu_s_true, delta_x_imu_s),
        orientation_residual_jacobian(q_h_face, x_imu_s, x_imu_s_true, delta_x_imu_s),
    )

    # fake velocity blocks (A, B_j, C_j), B_j and C_j depend on the imu and one speaker like face
    A = velocity_correction_numerator_imu_part.subs(VELOCITY_CORRECTION_SUBS)
    B = velocity_correction_numerator_speaker_part.subs(VELOCITY_CORRECTION_SUBS)
    C = velocity_correction_denominator_speaker_part.subs(VELOCITY_CORRECTION_SUBS)
    H_B = measurement_jacobian(B, x_imu_s, x_imu_s_true, delta_x_imu_s)
    H_C = measurement_jacobian(C, x_imu_s, x_imu_s_true, delta_x_imu_s)

    return {
        # gravity measurement
        "h_gravity": g_h,
        "H_gravity_imu": measurement_jacobian(g_h, x_imu, x_imu_true, delta_x_imu),
        # face measurement
        "h_face": sym.Matrix.vstack(p_h_face, q_h_face),
        "H_face_imu": H_face[:, :len_delta_x_imu],
        "H_face_speaker": H_face[:, len_delta_x_imu:],
        # (helper) opposite direction, new speaker from one face detection (camera -> world)
        "face_cam_to_world": sym.Matrix.vstack(p_s_from_face, q_s_from_face).subs(
            IMU_CAM_SUBS
        ),
        # fake position measurement
        "h_fake_position": p_h,
        "H_fake_position_imu": measurement_jacobian(
            p_h, x_imu, x_imu_true, delta_x_imu
        ),
        # fake velocity measurement (blocks, assembled in func_and_matrix_assembly)
        "h_fake_velocity_imu": A,
        "h_fake_velocity_speaker": B,
        "h_fake_velocity_speaker_weight": C,
        "H_fake_velocity_imu": measurement_jacobian(A, x_imu, x_imu_true, delta_x_imu),
        "H_fake_velocity_speaker_to_imu": H_B[:, :len_delta_x_imu],
        "H_fake_velocity_speaker": H_B[:, len_delta_x_imu:],
        "H_fake_velocity_speaker_weight_to_imu": H_C[:, :len_delta_x_imu],
        "H_fake_velocity_speaker_weight": H_C[:, len_delta_x_imu:],
        # fake yaw measurement
        "h_fake_yaw": psi_h,
        "H_fake_yaw_imu": measurement_jacobian(psi_h, x_imu, x_imu_true, delta_x_imu),
    }


def derive_continuous_expressions():
    """all sympy expressions, keyed by the function var in CONTINUOUS_FILTER_FUNCS"""
    return {
        # imu
        "x_imu_dot": x_imu_dot,
        "F_imu_continuous": error_state_jacobian(delta_x_imu_dot, delta_x_imu),
        # speaker
        "x_s_dot": x_s_dot,
        "F_s_continuous": error_state_jacobian(delta_x_s_dot, delta_x_s),
    }


def build_filter_funcs(expressions, func_list):
    """lambdifies every expression with the inputs from its definition in func_list"""
    func_defs = [func for group in func_list for func in group["components"]]

    defined = {func["var"] for func in func_defs}
    if set(expressions) != defined:
        raise KeyError(
            f"derived but not in the func list: {set(expressions) - defined}, "
            f"in the func list but not derived: {defined - set(expressions)}"
        )

    funcs = {}
    for func in func_defs:
        expr = expressions[func["var"]]
        input_symbols = [s for block in func["inputs"] for s in INPUT_SYMBOLS[block]]
        # inputs are whole blocks by design, so unused symbols inside a block are fine
        assert_inputs_match(expr, input_symbols, func["var"], allow_unused=True)
        funcs[func["var"]] = sym.lambdify(input_symbols, expr, "numpy")

    return funcs


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    source_hash = hash_files(FILTER_FUNCS_SOURCES)
    measurement_expressions = derive_measurement_expressions()

    # both pkl contain the measurement functions
    pkl_files = [
        # fmt: off
        (DISCRETE_FILTER_FUNCS_FILE, derive_discrete_expressions() | measurement_expressions, DISCRETE_FILTER_FUNCS + MEASUREMENT_FUNCS),
        (CONTINUOUS_FILTER_FUNCS_FILE, derive_continuous_expressions() | measurement_expressions, CONTINUOUS_FILTER_FUNCS + MEASUREMENT_FUNCS),
        # fmt: on
    ]

    for path, expressions, func_list in pkl_files:
        filter_funcs = {
            "source_hash": source_hash,
            "funcs": build_filter_funcs(expressions, func_list),
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            dill.dump(filter_funcs, f)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
