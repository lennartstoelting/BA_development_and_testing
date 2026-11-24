import sympy as sym
import numpy as np

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


# physical constants
GRAVITY_CONSTANT = 9.80665
g2ms2 = lambda g: g * GRAVITY_CONSTANT
GRAVITY_VEC = [0, 0, g2ms2(-1)]

# system constants
# \Delta p_{I \to c}
IMU_CAM_TRANSLATION = [0, -0.0013, -0.00662]
# \Delta q_{I \to c}
IMU_CAM_ROTATION = [np.cos(-np.deg2rad(102) / 2), np.sin(-np.deg2rad(102) / 2), 0, 0]

# length of timewindow at the start for imu calibration in seconds
CALIBRATION_DT = 3

# estimate of running average over multiple recordings
IMU_SAMPLE_FREQ = 103.5

# accelerometer / gyroscope noise spectral density from the datasheet
ACCEL_NSD_MU_G = 230  # mug/√Hz
GYRO_NSD_DEG = 0.015  # deg/s/√Hz

# NSD -> sigma (times sqrt of bandwidth) -> variance -> times dt^2
VARIANCE_ACCEL = ((g2ms2(ACCEL_NSD_MU_G * 1e-6) * np.sqrt(IMU_SAMPLE_FREQ)) ** 2) * (
    (1 / IMU_SAMPLE_FREQ) ** 2
)
VARIANCE_GYRO = ((np.deg2rad(GYRO_NSD_DEG) * np.sqrt(IMU_SAMPLE_FREQ)) ** 2) * (
    (1 / IMU_SAMPLE_FREQ) ** 2
)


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
                ["fake yaw measurement noise", "rad", "w_psi", r"w_{\psi}", 1],
                # fmt: on
            ],
        ],
    ]
]


# ---------------------------------------------------------------------------
# slice for each component for more intuitive indexing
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


# ---------------------------------------------------------------------------
# noise variances and initial variances
# ---------------------------------------------------------------------------

# variance per component, keyed by the component "var"
NOISE_VARIANCES = {
    # imu noise impulses (discrete time) -> Q
    "delta_v_n": VARIANCE_ACCEL,
    "delta_theta_n": VARIANCE_GYRO,
    "delta_a_b_n": 9e-9,  # guess
    "delta_omega_b_n": 4e-12,  # guess
    # speaker noise impulses (discrete time) -> Q
    "delta_v_s_n": 1e-8,  # guess
    "delta_theta_s_n": 1e-8,  # guess
    # measurement noise -> W
    "w_g": 2.5e-3,  # guess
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
    "delta_a_b": 0.06,  # guess
    "delta_omega_b": 2e-3,  # guess
    # speaker error state
    "delta_p_s": 1e-4,  # guess
    "delta_v_s": 1e-5,  # guess
    "delta_theta_s": 1e-6,  # guess
}


def _add_values_to_components(key: str, values: dict):
    """
    adds `key` to every component whose "var" is in `values`,
    one entry per (sub-)component dimension
    """
    found = set()
    for vec in ESEKF_VECTORS:
        for component in vec["components"]:
            if component["var"] in values:
                value = values[component["var"]]
                component[key] = [value] * len(component["dims"])
                found.add(component["var"])

    not_found = set(values) - found
    if not_found:
        raise KeyError(f"{key}: no component with var {not_found}")


def _add_noise_variances():
    _add_values_to_components("noise variance", NOISE_VARIANCES)


def _add_initial_variances():
    _add_values_to_components("initial variance", INITIAL_VARIANCES)


_add_noise_variances()
_add_initial_variances()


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


def main():
    """prints out assembled dictionary for debugging"""
    for vec in ESEKF_VECTORS:
        print("\n---")
        print(f"\n{vec["name"]}\n")
        print("---\n")
        for comp in vec["components"]:
            for index, (key, value) in enumerate(comp.items()):
                print(f"{key}: {value}")
            print("")


if __name__ == "__main__":
    main()
