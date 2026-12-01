"""
Face position + orientation for every frame of a Neon scene video, via solvePnP.

Pipeline per frame:
    1. undistort the frame (Neon calibration -> pinhole image with matrix K_new)
    2. InspireFace: detect + track faces, get 106 dense landmarks (+ SDK yaw/pitch/roll for comparison)
    3. pick 7 landmarks that match points of a generic 3D face model
    4. cv2.solvePnP(3D model points, 2D landmarks, K_new) -> rotation + translation of the face
    5. express everything in our convention (x right, y forward, z up) and store it

Frames (all right-handed, x right / y forward / z up):
    camera frame C : x = image right, y = optical axis (into the scene), z = image up
    face frame F   : x = the face's own right, y = where the face looks, z = top of the head
                     origin = nose tip

Outputs (in OUT_DIR):
    face_pose.csv       one row per face per frame
    face_pose.mp4       annotated, undistorted video (half resolution)
    face_pose_<id>.png  plots per tracked face

Run from inside "misc and temp":  python face_pose_video.py
"""

import os
import time

import cv2
import inspireface as isf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# ============================================================================
# Settings
# ============================================================================
RECORDING = (
    "../../lab_recordings/test_6_24.11_großer Test, 4 Szenarien/2026-11-24-12-08-11"
)
VIDEO = os.path.join(RECORDING, "Neon Scene Camera v1 ps1.mp4")
TIMES = os.path.join(RECORDING, "Neon Scene Camera v1 ps1.time")  # uint64 ns per frame
CALIB = os.path.join(RECORDING, "calibration.bin")

OUT_DIR = "face_pose_output"
MAX_FRAMES = None  # e.g. 300 for a quick test, None = whole video
VIDEO_SCALE = 0.5  # size of the annotated output video

# ============================================================================
# 1. Camera calibration + undistortion maps (computed once, used every frame)
# ============================================================================
# calibration.bin: 1 byte version, 6 bytes serial, 9 doubles scene camera matrix,
#                  8 doubles distortion coefficients (k1 k2 p1 p2 k3 k4 k5 k6), ...
raw = np.fromfile(CALIB, dtype=np.uint8)
K = np.frombuffer(raw[7:79].tobytes(), dtype=np.float64).reshape(3, 3)
D = np.frombuffer(raw[79:143].tobytes(), dtype=np.float64)

cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
N_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
timestamps_ns = np.fromfile(TIMES, dtype="<u8")

# New pinhole camera for the undistorted image: choose the focal length so that the
# left and right edge of the original image (middle row) just fit into the new image.
# (The extreme corners are cut off - that is where the lens model extrapolates badly.)
side_edges = np.array([[[0, K[1, 2]]], [[W - 1, K[1, 2]]]], dtype=np.float32)
x_norm = cv2.undistortPoints(side_edges, K, D)[:, 0, 0]  # tan(angle) of the edges
f_new = (W / 2) / np.max(np.abs(x_norm))
K_new = np.array([[f_new, 0, W / 2], [0, f_new, H / 2], [0, 0, 1]])
map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (W, H), cv2.CV_16SC2)
print(f"original f = {K[0, 0]:.0f} px, undistorted f = {f_new:.0f} px")

# ============================================================================
# 2. Generic 3D face model (millimetres, in the face frame F, origin = nose tip)
#    x = face's own right, y = forward (out of the face), z = up
#    Rough average adult values - this table sets the scale, so distance
#    accuracy is about as good as these numbers fit the actual person (~10 %).
# ============================================================================
#                   InspireFace 106-pt index : 3D point
FACE_MODEL = {
    51: (45.0, -35.0, 35.0),  # right eye, outer corner
    55: (16.0, -28.0, 33.0),  # right eye, inner corner
    63: (-16.0, -28.0, 33.0),  # left eye, inner corner
    59: (-45.0, -35.0, 35.0),  # left eye, outer corner
    100: (0.0, 0.0, 0.0),  # nose tip
    104: (25.0, -28.0, -33.0),  # right mouth corner
    105: (-25.0, -28.0, -33.0),  # left mouth corner
}
LM_IDS = list(FACE_MODEL.keys())
MODEL_3D = np.array(list(FACE_MODEL.values()), dtype=np.float64)

# OpenCV camera frame (X right, Y down, Z forward) -> our camera frame C (x right, y forward, z up)
C_FROM_CV = np.array(
    [
        [1, 0, 0],
        [0, 0, 1],
        [0, -1, 0],
    ],
    dtype=np.float64,
)

# A face that looks straight back into the camera has R_C_F = Rz(180 deg).
# We report angles relative to that, so yaw = pitch = roll = 0 means "looking at the camera".
R_FACING_CAMERA = Rotation.from_euler("z", 180, degrees=True).as_matrix()


def solve_face_pose(landmarks_2d, prev):
    """solvePnP for one face. Returns (R_C_F, p_C in mm, reprojection error px, rvec, tvec)."""
    pts_2d = landmarks_2d[LM_IDS].astype(np.float64)
    if prev is None:
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_3D, pts_2d, K_new, None, flags=cv2.SOLVEPNP_SQPNP
        )
    else:  # start from last frame's result -> steadier
        rvec, tvec = prev[0].copy(), prev[1].copy()
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_3D,
            pts_2d,
            K_new,
            None,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok or tvec[2, 0] <= 0:  # face must be in front of the camera
        return None

    reproj, _ = cv2.projectPoints(MODEL_3D, rvec, tvec, K_new, None)
    err = float(np.mean(np.linalg.norm(reproj[:, 0, :] - pts_2d, axis=1)))

    R_cv_F, _ = cv2.Rodrigues(rvec)  # face frame -> OpenCV camera frame
    R_C_F = C_FROM_CV @ R_cv_F  # face frame -> our camera frame
    p_C = C_FROM_CV @ tvec[:, 0]  # nose tip position in our camera frame
    return R_C_F, p_C, err, rvec, tvec


def draw_face(img, face, lm, rvec, tvec, p_C, angles):
    x1, y1, x2, y2 = face.location
    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 170, 80), 2)
    for i in LM_IDS:
        cv2.circle(img, (int(lm[i, 0]), int(lm[i, 1])), 3, (0, 255, 255), -1)
    # project 60 mm long face axes with the real camera model -> geometrically correct drawing
    axes_3d = np.array(
        [[0, 0, 0], [60, 0, 0], [0, 60, 0], [0, 0, 60]], dtype=np.float64
    )
    pts, _ = cv2.projectPoints(axes_3d, rvec, tvec, K_new, None)
    o = tuple(pts[0, 0].astype(int))
    for k, color in zip(
        range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    ):  # x r, y g, z b
        cv2.line(img, o, tuple(pts[k, 0].astype(int)), color, 3)
    yaw, pitch, roll = angles
    txt1 = f"id {face.track_id}  x {p_C[0]:.0f} y {p_C[1]:.0f} z {p_C[2]:.0f} mm"
    txt2 = f"yaw {yaw:.0f} pitch {pitch:.0f} roll {roll:.0f} deg"
    for j, t in enumerate([txt1, txt2]):
        cv2.putText(
            img, t, (x1, y2 + 25 + 25 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4
        )
        cv2.putText(
            img,
            t,
            (x1, y2 + 25 + 25 * j),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )


# ============================================================================
# 3. Main loop
# ============================================================================
os.makedirs(OUT_DIR, exist_ok=True)
writer = cv2.VideoWriter(
    os.path.join(OUT_DIR, "face_pose.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    cap.get(cv2.CAP_PROP_FPS),
    (int(W * VIDEO_SCALE), int(H * VIDEO_SCALE)),
)

isf.launch(
    resource_path=os.path.expanduser(
        "~/.inspireface/ms/models/tunmxy--InspireFace/snapshots/master/Pikachu"
    )
)
session = isf.InspireFaceSession(
    isf.HF_ENABLE_FACE_POSE,
    isf.HF_DETECT_MODE_LIGHT_TRACK,  # tracking mode -> stable track_id per person
    max_detect_num=10,
    detect_pixel_level=640,
)

rows = []
prev_pose = {}  # track_id -> (rvec, tvec) of the last frame
n_total = N_FRAMES if MAX_FRAMES is None else min(MAX_FRAMES, N_FRAMES)
t_start = time.time()
try:
    for frame_idx in range(n_total):
        ok, frame = cap.read()
        if not ok:
            break
        t_s = (int(timestamps_ns[frame_idx]) - int(timestamps_ns[0])) * 1e-9

        img = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)  # step 1: undistort
        faces = session.face_detection(img)  # step 2: detect + track

        seen = set()
        for face in faces:
            lm = session.get_face_dense_landmark(face)  # (106, 2) pixel coords
            result = solve_face_pose(lm, prev_pose.get(face.track_id))  # steps 3 + 4
            if result is None:
                prev_pose.pop(face.track_id, None)
                continue
            R_C_F, p_C, err, rvec, tvec = result
            prev_pose[face.track_id] = (rvec, tvec)
            seen.add(face.track_id)

            # step 5: angles relative to "looking straight at the camera"
            #   yaw   = turn around z (up),      + = face turns to its left
            #   pitch = nod around x (right),    + = face looks up
            #   roll  = tilt around y (forward), + = head tilts toward its right shoulder
            R_rel = R_FACING_CAMERA.T @ R_C_F
            yaw, pitch, roll = Rotation.from_matrix(R_rel).as_euler("ZXY", degrees=True)
            qx, qy, qz, qw = Rotation.from_matrix(R_C_F).as_quat()

            rows.append(
                dict(
                    frame=frame_idx,
                    t_s=t_s,
                    timestamp_ns=int(timestamps_ns[frame_idx]),
                    track_id=face.track_id,
                    x_mm=p_C[0],
                    y_mm=p_C[1],
                    z_mm=p_C[2],
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    qw=qw,
                    qx=qx,
                    qy=qy,
                    qz=qz,
                    reproj_err_px=err,
                    sdk_yaw=face.yaw,
                    sdk_pitch=face.pitch,
                    sdk_roll=face.roll,
                    bbox_w_px=face.location[2] - face.location[0],
                )
            )
            draw_face(img, face, lm, rvec, tvec, p_C, (yaw, pitch, roll))

        # forget tracks that disappeared, so a re-appearing id starts fresh
        for tid in list(prev_pose):
            if tid not in seen:
                del prev_pose[tid]

        cv2.putText(
            img,
            f"frame {frame_idx}  t {t_s:.2f} s",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        writer.write(cv2.resize(img, None, fx=VIDEO_SCALE, fy=VIDEO_SCALE))

        if frame_idx % 300 == 0:
            el = time.time() - t_start
            print(
                f"frame {frame_idx}/{n_total}  {el:.0f} s elapsed  ({(frame_idx + 1) / el:.1f} fps)",
                flush=True,
            )
finally:
    session.release()
    isf.terminate()
    cap.release()
    writer.release()

# ============================================================================
# 4. Save + plot
# ============================================================================
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "face_pose.csv"), index=False)
print(f"{len(df)} face poses from {n_total} frames saved")

# plot the tracks that were visible for a meaningful amount of time
counts = df["track_id"].value_counts()
for tid in counts[counts > 0.05 * n_total].index:
    d = df[df["track_id"] == tid]
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for c, col in zip("rgb", ["x_mm", "y_mm", "z_mm"]):
        ax[0].plot(d["t_s"], d[col], ".", ms=1, color=c, label=col)
    ax[0].set_ylabel("position in camera frame [mm]")
    for c, col in zip("bkm", ["yaw_deg", "pitch_deg", "roll_deg"]):
        ax[1].plot(d["t_s"], d[col], ".", ms=1, color=c, label=col)
    ax[1].set_ylabel("solvePnP angles [deg]")
    for c, col in zip("bkm", ["sdk_yaw", "sdk_pitch", "sdk_roll"]):
        ax[2].plot(d["t_s"], d[col], ".", ms=1, color=c, label=col)
    ax[2].set_ylabel("InspireFace SDK angles [deg]")
    ax[3].plot(d["t_s"], d["reproj_err_px"], ".", ms=1, color="gray")
    ax[3].set_ylabel("reprojection error [px]")
    ax[3].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(loc="upper right", markerscale=10)
    fig.suptitle(f"track {tid}: {len(d)} frames")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"face_pose_{tid}.png"), dpi=120)
    plt.close(fig)
print("done")
