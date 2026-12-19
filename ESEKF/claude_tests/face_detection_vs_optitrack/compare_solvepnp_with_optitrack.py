"""
Compares the solvePnP face poses (run_face_detection.py -> out/intermediate tests/<recording>/face_detections.csv)
with the OptiTrack ground truth, frame by frame, only where a face was detected.

Ground truth relative to the camera:
    Rigid Body 004 = Neon glasses (camera),  Rigid Body 001..003 = heads (pivot on the nose)

Steps per recording
  1. time sync Neon <-> OptiTrack: wall clock start times, refined by cross correlation of |omega|
     (Neon gyro vs angular velocity of Rigid Body 004)
  2. camera frame from Rigid Body 004: fixed axis swap (OptiTrack bodies: x forward, y left, z up
     -> OpenCV: x right, y down, z forward), plus a small constant rotation fitted from the face
     directions (glasses rigid body is not perfectly aligned with the scene camera)
  3. assignment: every detection gets the head whose direction from the camera matches best
     (at most ASSIGNMENT_MAX_ANGLE_DEG apart), the rest is left out
  4. errors, split into a constant offset (mean / mean rotation) and the time varying rest
     (std after removing the offset), per rigid body

Heads: OptiTrack body axes x forward, y left, z up -> face axes (x right, y forward, z up) with
the same fixed axis swap, the remaining constant rotation per rigid body is the "calibration offset".

Only reads recordings, CSVs and videos, writes to out/intermediate tests/<recording>/solvepnp_vs_optitrack/
and out/intermediate tests/solvepnp_vs_optitrack_summary.csv.

Run from anywhere:
    python "ESEKF/claude_tests/face_detection_vs_optitrack/compare_solvepnp_with_optitrack.py"
"""

import csv
import datetime
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
from esekf_config import (
    FACE_DETECTIONS_FILE_NAME,
    IMU_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
)

OPTITRACK_FILE_PATTERN = "OptiTrack*_unlabeled_markers_removed.csv"
HEADER_ROW_COUNT = 8
CAMERA_BODY = "Rigid Body 004"
HEAD_BODIES = ["Rigid Body 001", "Rigid Body 002", "Rigid Body 003"]
LOCAL_TIMEZONE = datetime.timezone(datetime.timedelta(hours=1))  # CET, November
SYNC_RATE_HZ = 100.0
SYNC_SEARCH_SECONDS = 3.0
ASSIGNMENT_MAX_ANGLE_DEG = 5.0
TIME_WINDOW_SECONDS = 60.0  # offsets per window, to see if they stay constant
HEAD_TURN_BINS_DEG = [0, 20, 40, 60, 180]
FRONTAL_MAX_TURN_DEG = 30.0  # offsets are estimated on these frames only

# Motive (Y-up, mm) -> ours (Z-up, m)
MOTIVE_TO_OURS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# OptiTrack body axes (x forward, y left, z up), columns = OpenCV camera axes in body axes
CAMERA_BODY_FROM_OPENCV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# columns = face axes (x right, y forward, z up) in head body axes
HEAD_BODY_FROM_FACE = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_optitrack(csv_path):
    """returns start time (epoch s), time [s], {body name: (positions (N,3) m, Rotation)} in our frame"""
    with open(csv_path, newline="") as file:
        reader = csv.reader(file)
        header_rows = [next(reader) for _ in range(HEADER_ROW_COUNT)]
    metadata = dict(zip(header_rows[0][0::2], header_rows[0][1::2]))
    columns_per_body = {}
    for column, (column_type, name, kind, axis) in enumerate(
        zip(header_rows[2], header_rows[3], header_rows[6], header_rows[7])
    ):
        if column_type == "Rigid Body":
            columns_per_body.setdefault(name, {})[f"{kind} {axis}"] = column
    data = pd.read_csv(csv_path, skiprows=HEADER_ROW_COUNT, header=None, low_memory=False)
    time = data[1].to_numpy(dtype=float)

    bodies = {}
    for name, columns in columns_per_body.items():
        quaternions_xyzw = data[[columns[f"Rotation {axis}"] for axis in "XYZW"]].to_numpy(dtype=float)
        positions_motive = data[[columns[f"Position {axis}"] for axis in "XYZ"]].to_numpy(dtype=float)
        valid = ~np.isnan(quaternions_xyzw).any(axis=1) & ~np.isnan(positions_motive).any(axis=1)
        positions = positions_motive[valid] @ MOTIVE_TO_OURS.T / 1000.0
        rotation_matrices = MOTIVE_TO_OURS @ Rotation.from_quat(quaternions_xyzw[valid]).as_matrix() @ MOTIVE_TO_OURS.T
        bodies[name] = (time[valid], positions, Rotation.from_matrix(rotation_matrices))

    start_local = datetime.datetime.strptime(metadata["Capture Start Time"].strip(), "%Y-%m-%d %H.%M.%S.%f")
    start_epoch = start_local.replace(tzinfo=LOCAL_TIMEZONE).timestamp()
    return start_epoch, bodies


def body_pose_at(body, query_times):
    """interpolated position and orientation, plus a mask for times inside the body's data"""
    time, positions, rotations = body
    inside = (query_times >= time[0]) & (query_times <= time[-1])
    clipped = np.clip(query_times, time[0], time[-1])
    interpolated_positions = np.column_stack([np.interp(clipped, time, positions[:, axis]) for axis in range(3)])
    interpolated_rotations = Slerp(time, rotations)(clipped)
    return inside, interpolated_positions, interpolated_rotations


# ---------------------------------------------------------------------------
# time sync and camera alignment
# ---------------------------------------------------------------------------


def find_time_offset(imu_data, optitrack_start_epoch, camera_body):
    """returns offset so that  epoch = optitrack time + offset"""
    imu_epoch = imu_data["timestamp [ns]"].to_numpy() / 1e9
    gyro = np.deg2rad(imu_data[["gyro x [deg/s]", "gyro y [deg/s]", "gyro z [deg/s]"]].to_numpy())
    time, _, rotations = camera_body
    relative_rotations = rotations[:-1].inv() * rotations[1:]
    angular_speed = np.linalg.norm(relative_rotations.as_rotvec(), axis=1) / np.diff(time)
    middle_time = (time[:-1] + time[1:]) / 2

    grid = np.arange(imu_epoch[0] + 5, imu_epoch[-1] - 5, 1 / SYNC_RATE_HZ)
    imu_speed = np.interp(grid, imu_epoch, np.linalg.norm(gyro, axis=1))
    best_shift, best_correlation = 0.0, -1.0
    for shift in np.arange(-SYNC_SEARCH_SECONDS, SYNC_SEARCH_SECONDS, 0.002):
        optitrack_speed = np.interp(grid, middle_time + optitrack_start_epoch + shift, angular_speed)
        correlation = np.corrcoef(imu_speed, optitrack_speed)[0, 1]
        if correlation > best_correlation:
            best_shift, best_correlation = shift, correlation
    return optitrack_start_epoch + best_shift, best_shift, best_correlation


def kabsch(source, target):
    """rotation R minimizing |R source - target|"""
    left, _, right = np.linalg.svd(target.T @ source)
    sign = np.sign(np.linalg.det(left @ right))
    return left @ np.diag([1.0, 1.0, sign]) @ right


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def ground_truth_in_camera(bodies, detection_times, camera_correction):
    """
    head positions (N, heads, 3) and orientations (N, heads, 3, 3) in the OpenCV camera frame,
    orientation as camera_from_face (face axes x right, y forward, z up)
    """
    camera_inside, camera_positions, camera_rotations = body_pose_at(bodies[CAMERA_BODY], detection_times)
    world_from_camera = camera_rotations * Rotation.from_matrix(CAMERA_BODY_FROM_OPENCV @ camera_correction.T)
    head_positions, head_orientations, head_inside = [], [], []
    for name in HEAD_BODIES:
        inside, positions, rotations = body_pose_at(bodies[name], detection_times)
        head_positions.append(world_from_camera.inv().apply(positions - camera_positions))
        head_orientations.append((world_from_camera.inv() * rotations).as_matrix() @ HEAD_BODY_FROM_FACE)
        head_inside.append(inside & camera_inside)
    return np.stack(head_positions, 1), np.stack(head_orientations, 1), np.stack(head_inside, 1)


def assign_heads(measured_positions, head_positions, head_inside):
    """index of the best matching head per detection and the angle between both directions"""
    cosines = np.einsum("nhj,nj->nh", unit(head_positions), unit(measured_positions))
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    angles[~head_inside] = np.inf
    head_index = np.argmin(angles, axis=1)
    return head_index, angles[np.arange(len(head_index)), head_index]


def fit_camera_correction(measured_positions, bodies, detection_times):
    """small constant rotation between the axis swapped Rigid Body 004 and the real scene camera"""
    camera_correction = np.eye(3)
    for iteration in range(10):
        head_positions, _, head_inside = ground_truth_in_camera(bodies, detection_times, camera_correction)
        head_index, angles = assign_heads(measured_positions, head_positions, head_inside)
        # first iterations: best 60 %, then only clear matches
        threshold = np.percentile(angles[np.isfinite(angles)], 60) if iteration < 3 else ASSIGNMENT_MAX_ANGLE_DEG
        used = angles < threshold
        matched = head_positions[np.arange(len(head_index)), head_index]
        # correction is applied on top: camera_from_body_swapped = correction
        swapped_positions = matched @ camera_correction  # undo the current correction
        camera_correction = kabsch(unit(swapped_positions[used]), unit(measured_positions[used]))
    return camera_correction


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


def yaw_pitch_roll_deg(rotation_matrices):
    """of a face frame rotation (x right, y forward, z up): yaw about z, pitch about x, roll about y"""
    forward = rotation_matrices[..., :, 1]
    yaw = np.degrees(np.arctan2(-forward[..., 0], forward[..., 1]))
    pitch = np.degrees(np.arcsin(np.clip(forward[..., 2], -1, 1)))
    roll = np.degrees(np.arctan2(-rotation_matrices[..., 2, 0], rotation_matrices[..., 0, 0]))
    return np.stack([yaw, pitch, roll], -1)


def evaluate_head(name, rows, report):
    """rows: DataFrame of the detections assigned to this head"""
    measured = rows[["px", "py", "pz"]].to_numpy()
    truth = rows[["true_px", "true_py", "true_pz"]].to_numpy()
    position_error = measured - truth
    measured_distance = np.linalg.norm(measured, axis=1)
    true_distance = np.linalg.norm(truth, axis=1)
    distance_error = measured_distance - true_distance
    direction_error = rows["direction_error_deg"].to_numpy()

    # orientation error in the true face frame: face_true_from_face_measured
    orientation_error = Rotation.from_matrix(np.stack(rows["orientation_error"].to_numpy()))
    frontal = rows["head_turn_deg"].to_numpy() < FRONTAL_MAX_TURN_DEG
    constant_offset = orientation_error[frontal].mean() if frontal.sum() > 10 else orientation_error.mean()
    residual = np.degrees((orientation_error * constant_offset.inv()).magnitude())
    offset_yaw_pitch_roll = yaw_pitch_roll_deg(constant_offset.as_matrix())

    # frame to frame jitter (consecutive frames only)
    consecutive = np.diff(rows["frame_index"].to_numpy()) == 1
    distance_jitter = np.std(np.diff(distance_error)[consecutive]) / np.sqrt(2) if consecutive.any() else np.nan

    report.append(f"\n{name}: {len(rows)} detections, median distance {np.median(true_distance):.2f} m")
    report.append(
        f"  position error (camera x right, y down, z forward) [mm]: "
        f"bias {np.round(1000 * position_error.mean(0)).astype(int)}, "
        f"std {np.round(1000 * position_error.std(0)).astype(int)}, "
        f"rmse {1000 * np.sqrt((position_error ** 2).sum(1).mean()):.0f}"
    )
    report.append(
        f"  distance error [mm]: bias {1000 * distance_error.mean():.0f}, std {1000 * distance_error.std():.0f}, "
        f"frame to frame jitter {1000 * distance_jitter:.0f}; ratio measured/true median "
        f"{np.median(measured_distance / true_distance):.3f}"
    )
    report.append(
        f"  direction error [deg]: median {np.median(direction_error):.2f}, p90 {np.percentile(direction_error, 90):.2f}"
    )
    report.append(
        f"  orientation constant offset (yaw, pitch, roll) [deg]: {np.round(offset_yaw_pitch_roll, 1)}"
        f"  (from {frontal.sum()} frames with head turn < {FRONTAL_MAX_TURN_DEG:.0f} deg)"
    )
    report.append(
        f"  orientation after removing the offset [deg]: median {np.median(residual):.1f}, "
        f"p90 {np.percentile(residual, 90):.1f}"
    )

    # offset per time window: constant over time?
    time = rows["time_s"].to_numpy()
    for window_start in np.arange(0, time.max(), TIME_WINDOW_SECONDS):
        in_window = frontal & (time >= window_start) & (time < window_start + TIME_WINDOW_SECONDS)
        if in_window.sum() < 50:
            continue
        window_offset = yaw_pitch_roll_deg(orientation_error[in_window].mean().as_matrix())
        window_position_bias = 1000 * position_error[in_window].mean(0)
        report.append(
            f"    {window_start:5.0f}-{window_start + TIME_WINDOW_SECONDS:3.0f} s (N={in_window.sum():4d}): "
            f"offset yaw/pitch/roll {np.round(window_offset, 1)}, position bias [mm] "
            f"{np.round(window_position_bias).astype(int)}"
        )

    # error depending on how far the head is turned away from the camera
    head_turn = rows["head_turn_deg"].to_numpy()
    for lower, upper in zip(HEAD_TURN_BINS_DEG[:-1], HEAD_TURN_BINS_DEG[1:]):
        in_bin = (head_turn >= lower) & (head_turn < upper)
        if in_bin.sum() < 20:
            continue
        report.append(
            f"    head turned {lower:3d}-{upper:3d} deg (N={in_bin.sum():5d}): orientation residual median "
            f"{np.median(residual[in_bin]):5.1f}, p90 {np.percentile(residual[in_bin], 90):5.1f} | distance error "
            f"bias {1000 * distance_error[in_bin].mean():5.0f} mm, std {1000 * distance_error[in_bin].std():4.0f} mm"
        )

    return {
        "head": name,
        "detections": len(rows),
        "median_distance_m": np.median(true_distance),
        "position_bias_x_mm": 1000 * position_error[:, 0].mean(),
        "position_bias_y_mm": 1000 * position_error[:, 1].mean(),
        "position_bias_z_mm": 1000 * position_error[:, 2].mean(),
        "position_std_x_mm": 1000 * position_error[:, 0].std(),
        "position_std_y_mm": 1000 * position_error[:, 1].std(),
        "position_std_z_mm": 1000 * position_error[:, 2].std(),
        "distance_bias_mm": 1000 * distance_error.mean(),
        "distance_std_mm": 1000 * distance_error.std(),
        "distance_jitter_mm": 1000 * distance_jitter,
        "direction_error_median_deg": np.median(direction_error),
        "offset_yaw_deg": offset_yaw_pitch_roll[0],
        "offset_pitch_deg": offset_yaw_pitch_roll[1],
        "offset_roll_deg": offset_yaw_pitch_roll[2],
        "orientation_residual_median_deg": np.median(residual),
        "orientation_residual_p90_deg": np.percentile(residual, 90),
    }, residual, distance_error


def plot_head_errors(rows_per_head, residuals, distance_errors, title, output_path):
    figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for (name, rows), residual, distance_error in zip(rows_per_head.items(), residuals, distance_errors):
        time = rows["time_s"].to_numpy()
        axes[0].plot(time, 1000 * distance_error, ".", markersize=1, label=name)
        axes[1].plot(time, rows["direction_error_deg"], ".", markersize=1, label=name)
        axes[2].plot(time, residual, ".", markersize=1, label=name)
    axes[0].set_ylabel("distance error [mm]")
    axes[1].set_ylabel("direction error [deg]")
    axes[2].set_ylabel("orientation error\nafter offset [deg]")
    axes[2].set_xlabel("time [s]")
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[0].legend(markerscale=10)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


# ---------------------------------------------------------------------------
# one recording
# ---------------------------------------------------------------------------


def evaluate_recording(recording_dir, face_detections_path):
    output_dir = INTERMEDIATE_TESTS_DIR / recording_dir.name / "solvepnp_vs_optitrack"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = [f"{recording_dir.name}"]

    detections = pd.read_csv(face_detections_path)
    optitrack_path = sorted(recording_dir.glob(OPTITRACK_FILE_PATTERN))[0]
    optitrack_start_epoch, bodies = load_optitrack(optitrack_path)
    imu_data = pd.read_csv(recording_dir / IMU_FILE_NAME)

    # 1. time sync
    time_offset, shift, correlation = find_time_offset(imu_data, optitrack_start_epoch, bodies[CAMERA_BODY])
    report.append(f"time sync: wall clock + {1000 * shift:+.0f} ms (cross correlation r = {correlation:.3f})")
    # detection times in OptiTrack time
    detection_times = detections["timestamp_ns"].to_numpy() / 1e9 - time_offset

    # 2. camera alignment
    measured_positions = detections[["px", "py", "pz"]].to_numpy()
    camera_correction = fit_camera_correction(measured_positions, bodies, detection_times)
    correction_deg = np.degrees(Rotation.from_matrix(camera_correction).as_rotvec())
    report.append(
        f"camera correction on top of the axis swap (rotvec, camera axes) [deg]: {np.round(correction_deg, 1)}, "
        f"angle {np.linalg.norm(correction_deg):.1f}"
    )

    # 3. assignment
    head_positions, head_orientations, head_inside = ground_truth_in_camera(bodies, detection_times, camera_correction)
    head_index, direction_error = assign_heads(measured_positions, head_positions, head_inside)
    assigned = direction_error < ASSIGNMENT_MAX_ANGLE_DEG
    report.append(f"assigned {assigned.sum()} of {len(detections)} detections (direction < {ASSIGNMENT_MAX_ANGLE_DEG} deg)")

    # per detection values
    all_rows = np.arange(len(detections))
    true_positions = head_positions[all_rows, head_index]
    true_orientations = head_orientations[all_rows, head_index]
    measured_orientations = Rotation.from_quat(
        detections[["qw", "qx", "qy", "qz"]].to_numpy(), scalar_first=True
    ).as_matrix()
    detections["head"] = [HEAD_BODIES[index] for index in head_index]
    detections["time_s"] = detections["timestamp_ns"] / 1e9 - detections["timestamp_ns"].iloc[0] / 1e9
    detections[["true_px", "true_py", "true_pz"]] = true_positions
    detections["direction_error_deg"] = direction_error
    detections["orientation_error"] = list(np.einsum("nji,njk->nik", true_orientations, measured_orientations))
    # angle between the true face forward axis and the direction face -> camera
    true_forward = true_orientations[:, :, 1]
    detections["head_turn_deg"] = np.degrees(
        np.arccos(np.clip(np.einsum("nj,nj->n", true_forward, -unit(true_positions)), -1, 1))
    )

    # 4. errors per head
    summary_rows, residuals, distance_errors, rows_per_head = [], [], [], {}
    for name in HEAD_BODIES:
        rows = detections[assigned & (detections["head"] == name)]
        if len(rows) < 20:
            report.append(f"\n{name}: only {len(rows)} detections, skipped")
            continue
        summary, residual, distance_error = evaluate_head(name, rows, report)
        summary_rows.append({"recording": recording_dir.name, **summary})
        residuals.append(residual)
        distance_errors.append(distance_error)
        rows_per_head[name] = rows

    plot_head_errors(rows_per_head, residuals, distance_errors, recording_dir.name, output_dir / "errors_over_time.png")
    detections[assigned].drop(columns="orientation_error").to_csv(output_dir / "matched_detections.csv", index=False)
    (output_dir / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return summary_rows


def main():
    recording_dirs = sorted(
        directory
        for directory in RECORDINGS_DIR.iterdir()
        if directory.is_dir()
        and any(directory.glob(OPTITRACK_FILE_PATTERN))
        and (INTERMEDIATE_TESTS_DIR / directory.name / FACE_DETECTIONS_FILE_NAME).is_file()
    )
    if not recording_dirs:
        sys.exit("no recording with both an OptiTrack _unlabeled_markers_removed.csv and out/intermediate tests/<recording>/face_detections.csv")

    print("\nRecordings with OptiTrack data and face detections:\n")
    for index, directory in enumerate(recording_dirs):
        print(f" {index}     - {directory.name}")
    print(" a     - all")
    answer = input("\nPlease select the recording by typing its index: ")
    selected = recording_dirs if answer == "a" else [recording_dirs[int(answer)]]

    summary_rows = []
    for recording_dir in selected:
        print(f"\n===== {recording_dir.name}")
        summary_rows += evaluate_recording(recording_dir, INTERMEDIATE_TESTS_DIR / recording_dir.name / FACE_DETECTIONS_FILE_NAME)
    if len(selected) > 1:
        summary_path = INTERMEDIATE_TESTS_DIR / "solvepnp_vs_optitrack_summary.csv"
        pd.DataFrame(summary_rows).round(2).to_csv(summary_path, index=False)
        print(f"\nsummary -> {summary_path}")


if __name__ == "__main__":
    main()
