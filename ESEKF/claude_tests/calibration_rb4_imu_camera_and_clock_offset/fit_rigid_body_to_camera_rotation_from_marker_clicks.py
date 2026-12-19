"""
Fits the rotation (and optionally translation) between Rigid Body 004 and the Neon scene camera
from the marker clicks of click_optitrack_markers_in_scene_video.py. Test only, no IMU, no face detection.

Model (p = measured marker in the RB4 frame, OpenCV axes, from markers.csv):
    pixel = project( R(r) p + t )     r = rotation vector in OpenCV camera axes, R(0) = pure axis permutation
Two variants: rotation only (t = 0, camera at the RB4 pivot) and rotation + translation.

Clicks carry no labels, so per frame clicks and markers are matched with the Hungarian algorithm on the
pixel distance (gate GATE_PIXELS), alternating with the least squares fit (ICP style). Start value from a
coarse grid search over the rotation vector.

Written (only inside claude_tests/calibration_rb4_imu_camera_and_clock_offset/marker_click_calibration/):
    result.txt              angles, translation, reprojection error, standard deviations
    check/<recording>_<frame>.jpg   clicks (red), markers without correction (grey), with fitted rotation (green)

Run from anywhere:
    python "ESEKF/claude_tests/calibration_rb4_imu_camera_and_clock_offset/fit_rigid_body_to_camera_rotation_from_marker_clicks.py"
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
from esekf_config import RECORDINGS_DIR, SCENE_VIDEO_FILE_NAME
from modules.definitions.constants import NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS

OUTPUT_DIR = Path(__file__).resolve().parent / "marker_click_calibration"
CHECK_DIR = OUTPUT_DIR / "check"
GATE_PIXELS = 25.0
GRID_DEG = {"x": np.arange(-30, 31, 1.0), "y": np.arange(-15, 16, 3.0), "z": np.arange(-15, 16, 3.0)}
ICP_ITERATIONS = 20
# old fit (deleted optitrack_modify_pivot_points.py, face detection), converted into this convention (sign flipped)
OLD_FACE_FIT_ROTVEC_DEG = np.array([14.06, 4.05, 6.74])


def project(points, rotvec, translation):
    pixels, _ = cv2.projectPoints(points.reshape(-1, 1, 3), rotvec, translation,
                                  NEON_CAMERA_MATRIX, NEON_DISTORTION_COEFFICIENTS)
    return pixels.reshape(-1, 2)


def load_frames():
    clicks = pd.read_csv(OUTPUT_DIR / "clicks.csv")
    markers = pd.read_csv(OUTPUT_DIR / "markers.csv")
    frames = []
    for (recording, frame), frame_clicks in clicks.groupby(["recording", "frame"]):
        frame_markers = markers[(markers["recording"] == recording) & (markers["frame"] == frame)]
        frames.append({
            "recording": recording, "frame": frame,
            "clicks": frame_clicks[["u", "v"]].to_numpy(float),
            "names": frame_markers["marker"].to_list(),
            "points": frame_markers[["x", "y", "z"]].to_numpy(float),
        })
    return frames


def match(frames, rotvec, translation):
    """per frame: (click indices, marker indices) of the Hungarian matching inside the gate, total truncated cost"""
    matches, cost = [], 0.0
    for f in frames:
        in_front = (Rotation.from_rotvec(rotvec).apply(f["points"]) + translation)[:, 2] > 0.1
        pixels = np.full((len(f["points"]), 2), 1e6)
        if in_front.any():
            pixels[in_front] = project(f["points"][in_front], rotvec, translation)
        distances = np.linalg.norm(f["clicks"][:, None, :] - pixels[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(np.minimum(distances, 3 * GATE_PIXELS))
        cost += np.minimum(distances[rows, cols], 3 * GATE_PIXELS).sum()
        keep = distances[rows, cols] < GATE_PIXELS
        matches.append((rows[keep], cols[keep]))
    return matches, cost


def residuals(params, frames, matches, with_translation):
    rotvec = params[:3]
    translation = params[3:] if with_translation else np.zeros(3)
    result = []
    for f, (rows, cols) in zip(frames, matches):
        if len(rows):
            result.append((project(f["points"][cols], rotvec, translation) - f["clicks"][rows]).ravel())
    return np.concatenate(result)


def fit(frames, start_rotvec, with_translation):
    params = np.concatenate([start_rotvec, np.zeros(3)]) if with_translation else start_rotvec.copy()
    previous = None
    for _ in range(ICP_ITERATIONS):
        translation = params[3:] if with_translation else np.zeros(3)
        matches, _ = match(frames, params[:3], translation)
        signature = [tuple(map(tuple, np.column_stack(m))) for m in matches]
        if signature == previous:
            break
        previous = signature
        solution = least_squares(residuals, params, args=(frames, matches, with_translation),
                                 loss="soft_l1", f_scale=3.0)
        params = solution.x
    plain = residuals(params, frames, matches, with_translation)
    dof = max(len(plain) - len(params), 1)
    covariance = np.linalg.pinv(solution.jac.T @ solution.jac) * (plain @ plain) / dof
    return params, matches, plain, np.sqrt(np.diag(covariance))


def grid_start(frames):
    best = (np.inf, None)
    for x in GRID_DEG["x"]:
        for y in GRID_DEG["y"]:
            for z in GRID_DEG["z"]:
                rotvec = np.radians([x, y, z])
                _, cost = match(frames, rotvec, np.zeros(3))
                if cost < best[0]:
                    best = (cost, rotvec)
    return best[1]


def describe(name, params, plain, std, matches, click_count):
    rotvec_deg = np.degrees(params[:3])
    euler = Rotation.from_rotvec(params[:3]).as_euler("xyz", degrees=True)
    pairs = sum(len(r) for r, _ in matches)
    pixel_errors = np.linalg.norm(plain.reshape(-1, 2), axis=1)
    lines = [
        f"== {name} ==",
        f"rotation vector [deg] (OpenCV axes x right, y down, z forward): "
        f"{np.array2string(rotvec_deg, precision=2)}  +- {np.array2string(np.degrees(std[:3]), precision=2)}",
        f"  angle {np.linalg.norm(rotvec_deg):.2f} deg, euler xyz (x = pitch, y = yaw, z = roll): "
        f"{np.array2string(euler, precision=2)}",
    ]
    if len(params) > 3:
        lines.append(f"translation [cm]: {np.array2string(params[3:] * 100, precision=1)}  "
                     f"+- {np.array2string(std[3:] * 100, precision=1)}")
    lines.append(f"matched {pairs} of {click_count} clicks, reprojection error RMS {np.sqrt(np.mean(pixel_errors**2)):.2f} px,"
                 f" median {np.median(pixel_errors):.2f} px, max {pixel_errors.max():.2f} px")
    return lines


def write_check_images(frames, rotvec, translation):
    CHECK_DIR.mkdir(exist_ok=True)
    videos = {}
    for f in frames:
        if f["recording"] not in videos:
            videos[f["recording"]] = cv2.VideoCapture(str(RECORDINGS_DIR / f["recording"] / SCENE_VIDEO_FILE_NAME))
        video = videos[f["recording"]]
        video.set(cv2.CAP_PROP_POS_FRAMES, f["frame"])
        ok, image = video.read()
        if not ok:
            continue
        for points_rotvec, points_t, color in ((np.zeros(3), np.zeros(3), (160, 160, 160)), (rotvec, translation, (0, 255, 0))):
            in_front = (Rotation.from_rotvec(points_rotvec).apply(f["points"]) + points_t)[:, 2] > 0.1
            for u, v in project(f["points"][in_front], points_rotvec, points_t):
                if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
                    cv2.circle(image, (int(u), int(v)), 4, color, 1)
        for u, v in f["clicks"]:
            cv2.drawMarker(image, (int(round(u)), int(round(v))), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
        cv2.imwrite(str(CHECK_DIR / f"{f['recording']}_{f['frame']}.jpg"), image)
    for video in videos.values():
        video.release()


def main():
    frames = load_frames()
    click_count = sum(len(f["clicks"]) for f in frames)
    print(f"{len(frames)} frames, {click_count} clicks; grid search ...")
    start = grid_start(frames)
    print(f"grid start rotation vector [deg]: {np.degrees(start)}")

    lines = [f"{len(frames)} frames ({', '.join(sorted({f['recording'] for f in frames}))}), {click_count} clicks", ""]
    matches0, _ = match(frames, np.zeros(3), np.zeros(3))
    if sum(len(r) for r, _ in matches0):
        plain0 = residuals(np.zeros(3), frames, matches0, False)
        errors0 = np.linalg.norm(plain0.reshape(-1, 2), axis=1)
        lines += [f"== no correction (raw OptiTrack) ==",
                  f"matched {len(errors0)} clicks within {GATE_PIXELS:.0f} px, RMS {np.sqrt(np.mean(errors0**2)):.2f} px", ""]
    else:
        lines += ["== no correction (raw OptiTrack) ==", f"no click within {GATE_PIXELS:.0f} px of a marker", ""]

    rotation_only = fit(frames, start, with_translation=False)
    lines += describe("rotation only (t = 0)", rotation_only[0], rotation_only[2], rotation_only[3],
                      rotation_only[1], click_count) + [""]
    full = fit(frames, rotation_only[0], with_translation=True)
    lines += describe("rotation + translation", full[0], full[2], full[3], full[1], click_count) + [""]
    lines.append(f"old face detection fit (deleted optitrack_modify_pivot_points.py) in this convention: "
                 f"{OLD_FACE_FIT_ROTVEC_DEG} deg")

    text = "\n".join(lines)
    print(text)
    (OUTPUT_DIR / "result.txt").write_text(text + "\n")
    write_check_images(frames, rotation_only[0], np.zeros(3))
    print(f"check images -> {CHECK_DIR}")


if __name__ == "__main__":
    main()
