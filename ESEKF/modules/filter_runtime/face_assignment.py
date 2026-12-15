"""
Data assignment between detected faces (measurements) and speakers in the filter state.
Only positions, both already in the camera frame (OpenCV), euclidean distance.
Knows nothing about the filter, it only gets numbers and returns index pairs.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from modules.definitions.constants import ASSIGNMENT_DISTANCE_THRESHOLD
from modules.definitions.helper_funcs import euclidean_distance_cost_matrix

# cost of forbidden pairs, finite so linear_sum_assignment always finds a solution,
# has to be larger than any allowed cost
ASSIGNMENT_BIG_M = 500.0


def assign_faces_to_speakers(
    measured_positions,
    predicted_positions,
    distance_threshold=ASSIGNMENT_DISTANCE_THRESHOLD,
):
    """
    measured_positions: M x 3, detected faces (rows of the cost matrix)
    predicted_positions: N x 3, p_s^h of the speakers in the state (columns)
    returns a list of (measured_position_indices, predicted_position_indices) pairs, faces without a pair are new speakers
    """
    measured_positions = np.asarray(measured_positions).reshape(-1, 3)
    predicted_positions = np.asarray(predicted_positions).reshape(-1, 3)

    # nothing to assign if one side is empty
    if len(measured_positions) == 0 or len(predicted_positions) == 0:
        return []

    # cost[m, n] = || y_p_m - h_p_n ||
    cost = euclidean_distance_cost_matrix(measured_positions, predicted_positions)

    # gating: pairs over the threshold get Big-M instead of being removed
    cost[cost > distance_threshold] = ASSIGNMENT_BIG_M

    measured_position_indices, predicted_position_indices = linear_sum_assignment(cost)

    # pairs on Big-M were only forced by the solver, they are no real assignments
    return [
        (int(measured_position_index), int(predicted_position_index))
        for measured_position_index, predicted_position_index in zip(
            measured_position_indices, predicted_position_indices
        )
        if cost[measured_position_index, predicted_position_index] < ASSIGNMENT_BIG_M
    ]
