"""
Definitions for the filter functions and matrices, in the same spirit as vector_defs.py.

FILTER_FUNCS is built like ESEKF_VECTORS: a list of groups, each with its functions as
components. The dilled pkl is a flat dict keyed by the function "var", e.g. funcs["F_imu"].
To know what a function does and how to call it, look it up here, e.g.
    get_def("F_imu", "var", node=FILTER_FUNCS)

"inputs" are the names of whole blocks, in calling order. Block names are the "var" of the
vectors in vector_defs.py (x_imu, x_s, u_tilde, delta_x_imu, delta_x_s), plus the scalars
g (gravity constant) and dt (time step).

Measurement functions follow the naming convention
    h_<measurement type>, H_<measurement type>_imu (and H_<measurement type>_speaker)

State layout (N = number of speakers):
    nominal state x:   [ x_imu (16) |  x_s_0 (10) |  x_s_1 (10) | ... ]
    error state δx:    [ δx_imu (15) | δx_s_0 (9) | δx_s_1 (9) | ... ]
"""

from enum import StrEnum

try:
    from modules.vector_defs import get_def
except ModuleNotFoundError:  # when run directly as a script inside modules/
    from vector_defs import get_def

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
    GRAVITY = "gravity"  # only valid while the imu is static
    FACE = "face"  # one speaker, position + orientation relative to camera
    FAKE_POSITION = "fake_position"  # global imu position (Optitrack)
    FAKE_YAW = "fake_yaw"  # imu yaw (Optitrack)


# components of the "measurement noise" vector in vector_defs.py per measurement type
MEASUREMENT_NOISE_COMPONENTS = {
    MeasurementType.GRAVITY: ["w_g"],
    MeasurementType.FACE: ["w_p_s", "w_theta_s"],
    MeasurementType.FAKE_POSITION: ["w_p"],
    MeasurementType.FAKE_YAW: ["w_psi"],
}


# ---------------------------------------------------------------------------
# list of filter functions (structure of the pkl)
# ---------------------------------------------------------------------------


def _create_func_group(name: str, var: str, tex: str, components: list):
    """same layout as _create_vector in vector_defs.py"""
    return {
        "name": name,
        "var": var,
        "tex": tex,
        "components": [_create_func(*c) for c in components],
    }


def _create_func(name: str, var: str, tex: str, inputs: list):
    """same layout as _create_component in vector_defs.py, with inputs instead of dims"""
    return {
        "name": name,
        "var": var,
        "tex": tex,
        "inputs": inputs,
    }


FILTER_FUNCS = [
    _create_func_group(*g)
    for g in [
        [
            "imu functions",
            "funcs_imu",
            r"\text{imu}",
            [
                # fmt: off
                ["imu nominal state kinematics", "f_imu", r"f_{imu}", ["x_imu", "u_tilde", "g", "dt"]],
                ["imu error state jacobian", "F_imu", r"F_{\delta{x}, imu}", ["x_imu", "u_tilde", "dt"]],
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
                ["speaker nominal state kinematics", "f_s", r"f_{s}", ["x_s", "dt"]],
                ["speaker error state jacobian", "F_s", r"F_{\delta{x}, s}", ["dt"]],
                ["speaker noise impulse jacobian", "J_s", r"J_{s}", []],
                ["speaker true state (error injection)", "x_s_true", r"\hat{x}_{s}", ["x_s", "delta_x_s"]],
                # fmt: on
            ],
        ],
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


def _check_func_defs():
    """only an error check, runs once on import"""
    vars_ = [func["var"] for group in FILTER_FUNCS for func in group["components"]]
    duplicates = {var for var in vars_ if vars_.count(var) > 1}
    if duplicates:
        raise ValueError(f"FILTER_FUNCS: duplicate vars {duplicates}")

    for meas in MeasurementType:
        for var in (f"h_{meas}", f"H_{meas}_imu"):
            if var not in vars_:
                raise ValueError(f"FILTER_FUNCS: missing {var} for measurement {meas}")


_check_func_defs()


def main():
    """prints out assembled list of filter functions for debugging"""
    for group in FILTER_FUNCS:
        print("\n---")
        print(f"\n{group["name"]}\n")
        print("---\n")
        for func in group["components"]:
            for key, value in func.items():
                print(f"{key}: {value}")
            print("")


if __name__ == "__main__":
    main()
