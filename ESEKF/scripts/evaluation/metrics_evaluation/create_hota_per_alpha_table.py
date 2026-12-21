"""
HOTA (trackeval, Luiten et al. 2021) of the speaker tracking, per recording of one version (prompted)
and per frame of reference (global, local).

Writes per recording and frame of reference evaluation/<f>/hota_per_alpha.csv: one row per α
(0.05 ... 0.95), the trackeval results HOTA, DetA, AssA, DetRe, DetPr, AssRe, AssPr, LocA,
HOTA_TP, HOTA_FN, HOTA_FP (LocA is 1 for an α without TP, trackeval convention).

Sources per recording and frame of reference (run create_cost_matrix_in_long_form.py and
create_error_per_entity_table.py first):
    evaluation/<f>/error_per_entity.csv      frames 0..T-1 and which of RB1-3 are tracked in which frame
    read_only_data/pred_<f>_30hz.csv          confirmed speakers of every frame
    evaluation/<f>/speaker_cost_matrix.csv   distances [m] of all gt-speaker pairs per frame

The input dict is what trackeval itself builds in Dataset.get_preprocessed_seq_data
(trackeval/datasets/mot_challenge_2d_box.py) and hands to metric.eval_sequence(data) (trackeval/eval.py),
only with the distance similarity S = max(0, 1 - d / d_max) instead of the box IoU.
Only RB1-3 (the IMU, RB4, is no tracked object), only confirmed speakers.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from trackeval.metrics import HOTA

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.find_and_read_filter_runs_of_version import (
    CONFIRMED_SPEAKER_STATE_PART,
    data_file,
    filter_runs,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

ERROR_PER_ENTITY_FILE_NAME = "error_per_entity.csv"
SPEAKER_COST_MATRIX_FILE_NAME = "speaker_cost_matrix.csv"
HOTA_PER_ALPHA_FILE_NAME = "hota_per_alpha.csv"
# trackeval results with one value per α
HOTA_PER_ALPHA_FIELDS = [
    "HOTA",
    "DetA",
    "AssA",
    "DetRe",
    "DetPr",
    "AssRe",
    "AssPr",
    "LocA",
    "HOTA_TP",
    "HOTA_FN",
    "HOTA_FP",
]
HOTA_DISTANCE_MAX_METERS = 1.0  # d_max of the similarity S = max(0, 1 - d / d_max)
SPEAKER_GT_IDS = ["RB1", "RB2", "RB3"]  # the IMU (RB4) is no tracked object


def similarity(distance):
    """S = max(0, 1 - d / d_max)"""
    return np.maximum(0.0, 1.0 - distance / HOTA_DISTANCE_MAX_METERS)


# ---------------------------------------------------------------------------
# input dict
# ---------------------------------------------------------------------------


def hota_input(error_table, speaker_rows, cost_table):
    """
    input dict of trackeval HOTA().eval_sequence for one recording and one frame of reference

    error_table:   error_per_entity.csv   frames 0..T-1 and which of RB1-3 are tracked in which frame
    speaker_rows:  confirmed speaker rows of pred_<frame of reference>_30hz.csv (timestamp_ns, speaker_id)
    cost_table:    speaker_cost_matrix.csv   distances [m] of all gt-speaker pairs per frame

    ids as array indices, without gaps, starting at 0 (as trackeval relabels them):
        gt:       the RB1-3 that are tracked at least once -> 0.., in this order
        tracker:  speaker ids (gaps from removed tentative speakers) -> 0..n-1, via np.unique
    pairs missing in the cost table get S = 0, empty frames are int arrays (float ones crash trackeval)
    """
    frames = error_table.drop_duplicates("frame")
    num_timesteps = len(frames)
    frame_of_timestamp = pd.Series(
        frames["frame"].to_numpy(), index=frames["timestamp_ns"].to_numpy()
    )

    # gt: present in a frame if not gt_not_tracked
    tracked = error_table[
        error_table["gt_id"].isin(SPEAKER_GT_IDS)
        & (error_table["match_status"] != "gt_not_tracked")
    ]
    present_gt_ids = [gt_id for gt_id in SPEAKER_GT_IDS if gt_id in set(tracked["gt_id"])]
    gt_index = {gt_id: index for index, gt_id in enumerate(present_gt_ids)}
    gt_ids = [np.array([], dtype=int) for _ in range(num_timesteps)]
    for frame, frame_rows in tracked.groupby("frame"):
        gt_ids[frame] = np.sort(frame_rows["gt_id"].map(gt_index).to_numpy(dtype=int))

    # tracker: every confirmed speaker of the frame
    speaker_ids, speaker_indices = np.unique(
        speaker_rows["speaker_id"].to_numpy(dtype=int), return_inverse=True
    )
    speaker_frames = frame_of_timestamp.loc[speaker_rows["timestamp_ns"].to_numpy()].to_numpy()
    tracker_ids = [np.array([], dtype=int) for _ in range(num_timesteps)]
    for frame in np.unique(speaker_frames):
        tracker_ids[frame] = np.sort(speaker_indices[speaker_frames == frame])

    # similarity per frame, rows gt_ids[t], columns tracker_ids[t]
    similarity_scores = [
        np.zeros((len(gt_ids[t]), len(tracker_ids[t]))) for t in range(num_timesteps)
    ]
    cost_table = cost_table[cost_table["gt_id"].isin(present_gt_ids)]
    cost_gt = cost_table["gt_id"].map(gt_index).to_numpy(dtype=int)
    cost_tracker = np.searchsorted(speaker_ids, cost_table["speaker_id"].to_numpy(dtype=int))
    cost_similarity = similarity(cost_table["distance [m]"].to_numpy())
    for frame, row_indices in cost_table.groupby("frame").indices.items():
        rows = np.searchsorted(gt_ids[frame], cost_gt[row_indices])
        columns = np.searchsorted(tracker_ids[frame], cost_tracker[row_indices])
        similarity_scores[frame][rows, columns] = cost_similarity[row_indices]

    return {
        "num_timesteps": num_timesteps,
        "gt_ids": gt_ids,
        "tracker_ids": tracker_ids,
        "similarity_scores": similarity_scores,
        "num_gt_ids": len(present_gt_ids),
        "num_tracker_ids": len(speaker_ids),
        "num_gt_dets": sum(len(ids) for ids in gt_ids),
        "num_tracker_dets": sum(len(ids) for ids in tracker_ids),
    }


def read_hota_input(recording_dir, frame_of_reference):
    """reads the three sources of one recording and frame of reference, :return: hota_input dict"""
    pred_file_name, _ = PRED_AND_GT_FILES[frame_of_reference]
    evaluation_dir = recording_dir / EVALUATION_DIR_NAME / frame_of_reference
    pred = read_filter_history(data_file(recording_dir, pred_file_name))
    return hota_input(
        pd.read_csv(evaluation_dir / ERROR_PER_ENTITY_FILE_NAME),
        pred[pred["state_part"] == CONFIRMED_SPEAKER_STATE_PART],
        pd.read_csv(evaluation_dir / SPEAKER_COST_MATRIX_FILE_NAME),
    )


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def hota_per_alpha(data):
    """trackeval HOTA of one recording and frame of reference, one row per α"""
    hota_metric = HOTA()
    result = hota_metric.eval_sequence(data)
    # α rounded (np.arange gives e.g. 0.15000000000000002), counts as integers (trackeval: floats)
    table = pd.DataFrame({"alpha": np.round(hota_metric.array_labels, 2)})
    for field in HOTA_PER_ALPHA_FIELDS:
        table[field] = result[field]
    for field in ["HOTA_TP", "HOTA_FN", "HOTA_FP"]:
        table[field] = table[field].astype(int)
    return table


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def write_hota_per_alpha(recording_dir, frame_of_reference):
    """one recording, one frame of reference, :return: summary line for the console"""
    table = hota_per_alpha(read_hota_input(recording_dir, frame_of_reference))
    table.to_csv(
        recording_dir / EVALUATION_DIR_NAME / frame_of_reference / HOTA_PER_ALPHA_FILE_NAME,
        index=False,
    )
    return f"{recording_dir.name} {frame_of_reference}: {HOTA_PER_ALPHA_FILE_NAME} written"


def write_hota_per_alpha_tables_of_version(version_dir):
    """every recording of version_dir, global and local, one process each, no prompts"""
    # one process per recording and frame of reference
    jobs = [
        (recording_dir, frame_of_reference)
        for recording_dir in filter_runs(version_dir)
        for frame_of_reference in PRED_AND_GT_FILES
    ]
    with ProcessPoolExecutor(max_workers=len(jobs)) as executor:
        running_jobs = [executor.submit(write_hota_per_alpha, *job) for job in jobs]
        # same order as jobs, waits until every process is finished
        for running in running_jobs:
            print(running.result())
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    write_hota_per_alpha_tables_of_version(version_dir)


if __name__ == "__main__":
    main()
