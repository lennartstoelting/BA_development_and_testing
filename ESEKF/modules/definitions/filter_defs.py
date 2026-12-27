"""
Definitions of all ESEKF vectors (ESEKF_VECTORS) and filter functions
(DISCRETE_FILTER_FUNCS, CONTINUOUS_FILTER_FUNCS, MEASUREMENT_FUNCS),
plus the helper functions to build them and to get information out of them (get_def).
Constants and noise values live in constants.py.

The filter function lists are built like ESEKF_VECTORS: a list of groups, each with its
functions as components.
- DISCRETE_FILTER_FUNCS (f_...): kinematics, jacobians and error injection for the filter
- CONTINUOUS_FILTER_FUNCS (..._dot): kinematics and jacobians for the observability analysis
- MEASUREMENT_FUNCS: h and H, the same for both
Every var is unique over all three lists. There are two pkl (esekf_config.py), each a flat dict
keyed by the function "var", e.g. funcs["F_imu_discrete"]:
    discrete pkl   = DISCRETE_FILTER_FUNCS + MEASUREMENT_FUNCS
    continuous pkl = CONTINUOUS_FILTER_FUNCS + MEASUREMENT_FUNCS
To know what a function does and how to call it, look it up here, e.g.
    get_def("F_imu_discrete", "var", node=DISCRETE_FILTER_FUNCS)

"inputs" are the names of whole blocks, in calling order. Block names are the "var" of the
vectors in ESEKF_VECTORS (x_imu, x_s, u_tilde, delta_x_imu, delta_x_s), plus the scalars
g (gravity constant) and dt (time step).

Measurement functions follow the naming convention
    h_<measurement type>, H_<measurement type>_imu (and H_<measurement type>_speaker)

State layout (N = number of speakers):
    nominal state x:   [ x_imu (16) |  x_s_0 (10) |  x_s_1 (10) | ... ]
    error state δx:    [ δx_imu (15) | δx_s_0 (9) | δx_s_1 (9) | ... ]
"""

from enum import StrEnum

import sympy as sym

# for when I want to run this file directly instead of importing it in a script
try:
    from modules.definitions.constants import INITIAL_VARIANCES, NOISE_VARIANCES
except ModuleNotFoundError:  # when run directly as a script inside modules/
    from constants import INITIAL_VARIANCES, NOISE_VARIANCES


# ---------------------------------------------------------------------------
# dictionary of variables
# ---------------------------------------------------------------------------


def _create_vector(name: str, var: str, tex: str, components: list):
    """one time call to assemble the ESEKF_VECTORS into a list of dictionaries

    Args:
        name (str): Name of the vector
        var (str): how the vector should be called in code
        tex (str): string of latex math for display purposes
        components (list): most vectors are stacked subcomponents or vectors

    Returns:
        _type_: the written out dictionary for this vector
    """
    return {
        "name": name,
        "var": var,
        "tex": tex,
        "components": ([_create_component(*c) for c in components]),
    }


def _create_component(name: str, unit: str, var: str, tex: str, dims: int):
    sub_components = [tex]

    if dims in (3, 4):
        dimensions = ["x", "y", "z"] if dims == 3 else ["w", "x", "y", "z"]

        if "_" in tex:
            sub_components = [tex[:-1] + r"\," + d + r"}" for d in dimensions]
        else:
            sub_components = [tex + r"_{" + d + r"}" for d in dimensions]

    return {
        "name": name,
        "unit": unit,
        "var": var,
        "tex": tex,
        "dims": sub_components,
    }


ESEKF_VECTORS = [
    _create_vector(*v)
    for v in [
        [
            "imu nominal state",
            "x_imu",
            r"x_{imu}",
            [
                ["imu position", "m", "p", r"p", 3],
                ["imu velocity", "m/s", "v", r"v", 3],
                ["imu orientation", "", "q", r"q", 4],
                ["imu accel bias", "m/s^2", "a_b", r"a_{b}", 3],
                ["imu gyro bias", "rad/s", "omega_b", r"\omega_{b}", 3],
            ],
        ],
        [
            "speaker nominal state",
            "x_s",
            r"x_{s}",
            [
                ["speaker position", "m", "p_s", r"p_{s}", 3],
                ["speaker velocity", "m/s", "v_s", r"v_{s}", 3],
                ["speaker orientation", "", "q_s", r"q_{s}", 4],
            ],
        ],
        [
            "imu error state",
            "delta_x_imu",
            r"\delta{x}_{imu}",
            [
                # fmt: off
                ["imu position error", "m", "delta_p", r"\delta{p}", 3],
                ["imu velocity error", "m/s", "delta_v", r"\delta{v}", 3],
                ["imu orientation error", "rad", "delta_theta", r"\delta{\theta}", 3],
                ["imu accel bias error", "m/s^2", "delta_a_b", r"\delta{a}_{b}", 3],
                ["imu gyro bias error", "rad/s", "delta_omega_b", r"\delta{\omega}_{b}", 3],
                # fmt: on
            ],
        ],
        [
            "speaker error state",
            "delta_x_s",
            r"\delta{x}_{s}",
            [
                # fmt: off
                ["speaker position error", "m", "delta_p_s", r"\delta{p}_{s}", 3],
                ["speaker velocity error", "m/s", "delta_v_s", r"\delta{v}_{s}", 3],
                ["speaker orientation error", "rad", "delta_theta_s", r"\delta{\theta}_{s}", 3],
                # fmt: on
            ],
        ],
        [
            "imu true state",
            "x_hat_imu",
            r"\hat{x}_{imu}",
            [
                ["imu position true", "m", "p_hat", r"\hat{p}", 3],
                ["imu velocity true", "m/s", "v_hat", r"\hat{v}", 3],
                ["imu orientation true", "", "q_hat", r"\hat{q}", 4],
                ["imu accel bias true", "m/s^2", "a_hat_b", r"\hat{a}_{b}", 3],
                ["imu gyro bias true", "rad/s", "omega_hat_b", r"\hat{\omega}_{b}", 3],
            ],
        ],
        [
            "speaker true state",
            "x_hat_s",
            r"\hat{x}_{s}",
            [
                ["speaker position true", "m", "p_hat_s", r"\hat{p}_{s}", 3],
                ["speaker velocity true", "m/s", "v_hat_s", r"\hat{v}_{s}", 3],
                ["speaker orientation true", "", "q_hat_s", r"\hat{q}_{s}", 4],
            ],
        ],
        [
            "imu noise (continuous time)",
            "u_tilde_n",
            r"\tilde{u}_{n}",
            [
                # fmt: off
                ["imu accelerometer noise", "m/s^2", "a_tilde_n", r"\tilde{a}_{n}", 3],
                ["imu gyroscope noise", "rad/s", "omega_tilde_n", r"\tilde{\omega}_{n}", 3],
                ["imu accel bias random walk", "m/s^3", "a_b_tilde_n", r"\tilde{a}_{bn}", 3],
                ["imu gyro bias random walk", "rad/s^2", "omega_b_tilde_n", r"\tilde{\omega}_{bn}", 3],
                # fmt: on
            ],
        ],
        [
            "imu noise impulses (discrete time)",
            "delta_x_n_imu",
            r"\delta{x}_{IMUn}",
            [
                # fmt: off
                ["imu velocity noise impulse", "m/s", "delta_v_n", r"\delta{v}_{n}", 3],
                ["imu orientation noise impulse", "rad", "delta_theta_n", r"\delta{\theta}_{n}", 3],
                ["imu accel bias noise impulse", "m/s^2", "delta_a_b_n", r"\delta{a}_{bn}", 3],
                ["imu gyro bias noise impulse", "rad/s", "delta_omega_b_n", r"\delta{\omega}_{bn}", 3],
                # fmt: on
            ],
        ],
        [
            "speaker noise (continuous time)",
            "delta_x_s_per",
            r"\delta{x}_{s\text{per}}",
            [
                # fmt: off
                ["speaker acceleration noise", "m/s^2", "delta_a_s_per", r"\delta{a}_{s\text{per}}", 3],
                ["speaker angular velocity noise", "rad/s", "delta_omega_s_per", r"\delta{\omega}_{s\text{per}}", 3],
                # fmt: on
            ],
        ],
        [
            "speaker noise impulses (discrete time)",
            "delta_x_s_n",
            r"\delta{x}_{sn}",
            [
                # fmt: off
                ["speaker velocity noise impulse", "m/s", "delta_v_s_n", r"\delta{v}_{sn}", 3],
                ["speaker orientation noise impulse", "rad", "delta_theta_s_n", r"\delta{\theta}_{sn}", 3],
                # fmt: on
            ],
        ],
        [
            "imu input",
            "u_tilde",
            r"\tilde{u}",
            [
                ["imu accelerometer", "m/s^2", "a_tilde", r"\tilde{a}", 3],
                ["imu gyroscope", "rad/s", "omega_tilde", r"\tilde{\omega}", 3],
            ],
        ],
        [
            "face measurement",
            "y_face",
            r"y_{s}",
            [
                # fmt: off
                ["measured speaker position relative to camera", "m", "y_p_s", r"y_{p_s}", 3],
                ["measured speaker orientation relative to camera", "", "y_q_s", r"y_{q_s}", 4],
                # fmt: on
            ],
        ],
        [
            "measurement noise",
            "w",
            r"w",
            [
                # fmt: off
                ["gravity measurement noise", "m/s^2", "w_g", r"w_{g}", 3],
                ["face position measurement noise", "m", "w_p_s", r"w_{p_s}", 3],
                ["face orientation measurement noise", "rad", "w_theta_s", r"w_{\theta_s}", 3],
                ["fake position measurement noise", "m", "w_p", r"w_{p}", 3],
                ["fake velocity measurement noise", "m/s", "w_v", r"w_{v}", 3],
                ["fake yaw measurement noise", "rad", "w_psi", r"w_{\psi}", 1],
                # fmt: on
            ],
        ],
        [
            "predicted measurements",
            "h",
            r"h",
            [
                # fmt: off
                ["predicted gravity measurement", "m/s^2", "a_g_h", r"a^{h}_{g}", 3],
                ["predicted speaker position relative to camera", "m", "p_s_h", r"p^{h}_{s}", 3],
                ["predicted speaker orientation relative to camera", "", "q_s_h", r"q^{h}_{s}", 4],
                ["predicted imu yaw", "rad", "psi_h", r"\psi^{h}", 1],
                # fmt: on
            ],
        ],
    ]
]


# ---------------------------------------------------------------------------
# adds properties to ESEKF_VECTORS like slice, length and variance
# ---------------------------------------------------------------------------


def _add_components_slice():
    """
    adds the slice key to each (sub-)component dictionary
    together with the start/stop index of the slice (range). \n
    Also adds the length of each vector, adding up all the (sub-)components lengths (dims)

    example: instead of q = state.x[6:10], use state.x[get_def("imu orientation")["slice"]] (more code but easier to infer meaning)
    """
    for vec in ESEKF_VECTORS:
        current_index = 0
        for component in vec["components"]:
            dims = len(component["dims"])
            component["slice"] = slice(current_index, current_index + dims)
            current_index += dims
        vec["len"] = current_index


_add_components_slice()


def _add_variances_to_components(key: str, values: dict):
    """
    adds `key` to every component whose "var" is in `values`,
    one entry per (sub-)component dimension
    """
    found = set()
    for vec in ESEKF_VECTORS:
        for component in vec["components"]:
            if component["var"] in values:
                value = values[component["var"]]
                # one value for all dimensions, or one value per dimension
                if isinstance(value, (list, tuple)):
                    if len(value) != len(component["dims"]):
                        raise ValueError(
                            f"{key} of {component['var']}: {len(component['dims'])} values needed"
                        )
                    component[key] = list(value)
                else:
                    component[key] = [value] * len(component["dims"])
                found.add(component["var"])

    not_found = set(values) - found
    if not_found:
        raise KeyError(f"{key}: no component with var {not_found}")


_add_variances_to_components("noise variance", NOISE_VARIANCES)
_add_variances_to_components("initial variance", INITIAL_VARIANCES)


# ---------------------------------------------------------------------------
# variables dictionary helper functions
# ---------------------------------------------------------------------------


def get_def(target_value, target_key="name", node=ESEKF_VECTORS):
    """
    Recursively search the schema definition tree for an element matching target_key == target_value
    """
    if isinstance(node, dict):
        if node.get(target_key) == target_value:
            return node
        for val in node.values():
            result = get_def(target_value, target_key, val)
            if result:
                return result
    elif isinstance(node, list):
        for item in node:
            result = get_def(target_value, target_key, item)
            if result:
                return result
    return None


def get_sympy_vec(target_value, target_key="var"):
    item = get_def(target_value, target_key)
    return sym.Matrix(sym.symbols(item["dims"]))


# ---------------------------------------------------------------------------
# dimensions
# ---------------------------------------------------------------------------

LEN_X_IMU = get_def("imu nominal state")["len"]  # 16
LEN_X_S = get_def("speaker nominal state")["len"]  # 10
LEN_DELTA_X_IMU = get_def("imu error state")["len"]  # 15
LEN_DELTA_X_S = get_def("speaker error state")["len"]  # 9


# ---------------------------------------------------------------------------
# measurement types
# ---------------------------------------------------------------------------


class MeasurementType(StrEnum):
    GRAVITY = "gravity"  # only valid while the accelerometer measures nothing but gravity (no linear acceleration)
    FACE = "face"  # one speaker, position + orientation relative to camera
    FAKE_POSITION = "fake_position"  # global imu position (Optitrack)
    FAKE_VELOCITY = "fake_velocity"  # weighted mean velocity of imu + speakers around it should be 0 (pseudo measurement)
    FAKE_YAW = "fake_yaw"  # imu yaw (Optitrack)


# components of the "measurement noise" vector in ESEKF_VECTORS per measurement type
MEASUREMENT_NOISE_COMPONENTS = {
    MeasurementType.GRAVITY: ["w_g"],
    MeasurementType.FACE: ["w_p_s", "w_theta_s"],
    MeasurementType.FAKE_POSITION: ["w_p"],
    MeasurementType.FAKE_VELOCITY: ["w_v"],
    MeasurementType.FAKE_YAW: ["w_psi"],
}


# ---------------------------------------------------------------------------
# lists of filter functions (structure of the two pkl)
# ---------------------------------------------------------------------------


def _create_func_group(name: str, var: str, tex: str, components: list):
    """same layout as _create_vector above"""
    return {
        "name": name,
        "var": var,
        "tex": tex,
        "components": [_create_func(*c) for c in components],
    }


def _create_func(name: str, var: str, tex: str, inputs: list):
    """same layout as _create_component above, with inputs instead of dims"""
    return {
        "name": name,
        "var": var,
        "tex": tex,
        "inputs": inputs,
    }


DISCRETE_FILTER_FUNCS = [
    _create_func_group(*g)
    for g in [
        [
            "imu functions",
            "funcs_imu",
            r"\text{imu}",
            [
                # fmt: off
                ["imu nominal state kinematics (discrete time)", "f_imu", r"f_{imu}", ["x_imu", "u_tilde", "g", "dt"]],
                ["imu error state jacobian (discrete time)", "F_imu_discrete", r"F_{\delta{x}, imu}", ["x_imu", "u_tilde", "dt"]],
                ["imu noise impulse jacobian", "J_imu", r"J_{imu}", []],
                ["imu true state (error injection)", "x_imu_true", r"\hat{x}_{imu}", ["x_imu", "delta_x_imu"]],
                # fmt: on
            ],
        ],
        [
            "speaker functions",
            "funcs_speaker",
            r"\text{speaker}",
            [
                # fmt: off
                ["speaker nominal state kinematics (discrete time)", "f_s", r"f_{s}", ["x_s", "dt"]],
                ["speaker error state jacobian (discrete time)", "F_s_discrete", r"F_{\delta{x}, s}", ["dt"]],
                ["speaker noise impulse jacobian", "J_s", r"J_{s}", []],
                ["speaker true state (error injection)", "x_s_true", r"\hat{x}_{s}", ["x_s", "delta_x_s"]],
                # fmt: on
            ],
        ],
    ]
]


CONTINUOUS_FILTER_FUNCS = [
    _create_func_group(*g)
    for g in [
        [
            "imu functions (continuous time)",
            "funcs_imu_continuous",
            r"\text{imu}",
            [
                # fmt: off
                ["imu nominal state kinematics (continuous time)", "x_imu_dot", r"\dot{x}_{imu}", ["x_imu", "u_tilde", "g"]],
                ["imu error state jacobian (continuous time)", "F_imu_continuous", r"F_{\delta{x}, imu}", ["x_imu", "u_tilde"]],
                # fmt: on
            ],
        ],
        [
            "speaker functions (continuous time)",
            "funcs_speaker_continuous",
            r"\text{speaker}",
            [
                # fmt: off
                ["speaker nominal state kinematics (continuous time)", "x_s_dot", r"\dot{x}_{s}", ["x_s"]],
                ["speaker error state jacobian (continuous time)", "F_s_continuous", r"F_{\delta{x}, s}", []],
                # fmt: on
            ],
        ],
    ]
]


MEASUREMENT_FUNCS = [
    _create_func_group(*g)
    for g in [
        [
            "gravity measurement functions",
            "funcs_gravity",
            r"\text{gravity}",
            [
                # fmt: off
                ["predicted gravity measurement", "h_gravity", r"h_{g}", ["x_imu", "g"]],
                ["gravity measurement jacobian (imu)", "H_gravity_imu", r"H_{g, imu}", ["x_imu", "g"]],
                # fmt: on
            ],
        ],
        [
            "face measurement functions",
            "funcs_face",
            r"\text{face}",
            [
                # fmt: off
                # h: position (3) + quaternion (4), H: residual position (3) + angle (3)
                ["predicted face measurement", "h_face", r"h_{s}", ["x_imu", "x_s"]],
                ["face measurement jacobian (imu)", "H_face_imu", r"H_{s, imu}", ["x_imu", "x_s"]],
                ["face measurement jacobian (speaker)", "H_face_speaker", r"H_{s, s}", ["x_imu", "x_s"]],
                # helper, opposite direction (camera -> world), for initializing a new speaker
                ["(helper) global speaker pose from camera measurement", "face_cam_to_world", r"[p_{s}; q_{s}](y_{s})", ["x_imu", "y_face"]],
                # fmt: on
            ],
        ],
        [
            "fake position measurement functions",
            "funcs_fake_position",
            r"\text{fake position}",
            [
                # fmt: off
                ["predicted fake position measurement", "h_fake_position", r"h_{p}", ["x_imu"]],
                ["fake position measurement jacobian (imu)", "H_fake_position_imu", r"H_{p, imu}", ["x_imu"]],
                # fmt: on
            ],
        ],
        [
            "fake velocity measurement functions",
            "funcs_fake_velocity",
            r"\text{fake velocity}",
            [
                # fmt: off
                # h = (A + sum_j B_j) / (w_imu + sum_j C_j), blocks summed up at runtime (func_and_matrix_assembly)
                ["fake velocity numerator, imu part (A = w_imu v)", "h_fake_velocity_imu", r"A", ["x_imu"]],
                ["fake velocity numerator, speaker part (B_j = w_j v_s_j)", "h_fake_velocity_speaker", r"B_{j}", ["x_imu", "x_s"]],
                ["fake velocity denominator, speaker part (C_j = w_j)", "h_fake_velocity_speaker_weight", r"C_{j}", ["x_imu", "x_s"]],
                # jacobians of the blocks, H = (dA + sum dB_j - v_bar sum dC_j) / (w_imu + sum C_j) at runtime
                ["jacobian of A (imu)", "H_fake_velocity_imu", r"\partial A / \partial \delta{x}_{imu}", ["x_imu"]],
                ["jacobian of B_j (imu)", "H_fake_velocity_speaker_to_imu", r"\partial B_{j} / \partial \delta{x}_{imu}", ["x_imu", "x_s"]],
                ["jacobian of B_j (speaker)", "H_fake_velocity_speaker", r"\partial B_{j} / \partial \delta{x}_{s}", ["x_imu", "x_s"]],
                ["jacobian of C_j (imu)", "H_fake_velocity_speaker_weight_to_imu", r"\partial C_{j} / \partial \delta{x}_{imu}", ["x_imu", "x_s"]],
                ["jacobian of C_j (speaker)", "H_fake_velocity_speaker_weight", r"\partial C_{j} / \partial \delta{x}_{s}", ["x_imu", "x_s"]],
                # fmt: on
            ],
        ],
        [
            "fake yaw measurement functions",
            "funcs_fake_yaw",
            r"\text{fake yaw}",
            [
                # fmt: off
                ["predicted fake yaw measurement", "h_fake_yaw", r"h_{\psi}", ["x_imu"]],
                ["fake yaw measurement jacobian (imu)", "H_fake_yaw_imu", r"H_{\psi, imu}", ["x_imu"]],
                # fmt: on
            ],
        ],
    ]
]


# ---------------------------------------------------------------------------
# executing this model directly
# ---------------------------------------------------------------------------


def _print_vectors():
    """prints out assembled list of vectors for debugging"""
    for vec in ESEKF_VECTORS:
        print("\n---")
        print(f"\n{vec["name"]}\n")
        print("---\n")
        for comp in vec["components"]:
            for index, (key, value) in enumerate(comp.items()):
                print(f"{key}: {value}")
            print("")


def _print_filter_funcs():
    """prints out assembled lists of filter functions for debugging"""
    for group in DISCRETE_FILTER_FUNCS + CONTINUOUS_FILTER_FUNCS + MEASUREMENT_FUNCS:
        print("\n---")
        print(f"\n{group["name"]}\n")
        print("---\n")
        for func in group["components"]:
            for key, value in func.items():
                print(f"{key}: {value}")
            print("")


def main():
    _print_vectors()
    _print_filter_funcs()


if __name__ == "__main__":
    main()
