"""
Step 1 of 2: face detection + pose for every frame of a Neon scene video (no drawing, full speed).
Step 2 (optional) is face_pose_annotate.py, which draws a video from the files saved here.

Pipeline per frame:
    1. undistort the frame (Neon calibration -> pinhole image with camera matrix K_new)
    2. InspireFace in tracking mode: full face detector only every DETECT_INTERVAL frames,
       in between each face is followed via a crop around its last landmarks (much faster).
       Per face: 106 landmarks, detection confidence, SDK yaw/pitch (cross-check only)
    3. cv2.solvePnP(generic 3D face points, matching 2D landmarks, K_new)
       -> full pose (position + orientation) of each face in the camera frame
    4. save everything, including the raw 2D landmarks

Why solvePnP for the orientation and not the SDK angles: in a controlled test (shaking,
nodding, tilting the head) both agreed on yaw and pitch, but the SDK roll stayed ~0 while
the head was tilted by +-40 deg. solvePnP got all three axes right.

Frames (all right-handed, x right / y forward / z up):
    camera frame C : x = image right, y = optical axis (into the scene), z = image up
    face frame F   : x = the face's own right, y = where the face looks, z = top of the head
                     origin = landmark 100 (lower nose bridge, just above the nose tip)

Angles (yaw/pitch/roll columns) are relative to "looking straight back along the optical axis":
    yaw   = turn around z (up),      + = face turns to its left
    pitch = nod around x (right),    + = face looks up
    roll  = tilt around y (forward), + = head tilts toward its right shoulder
The *_rel_los columns are the same, but relative to the camera->face line of sight
(= what the SDK reports), so they can be compared with sdk_yaw / sdk_pitch.

Outputs (in OUT_DIR):
    face_pose.csv       one row per detected face
    face_pose.npz       same rows: raw landmarks (N,106,2), rvec/tvec for drawing, + K_new, K, D
    face_pose_overview.png

Run from inside this folder:  python face_pose_detect.py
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
START_FRAME = 0  # first frame to process
MAX_FRAMES = None  # e.g. 600 (= 20 s) for a quick test, None = until the end

DETECT_INTERVAL = 20  # full face detector every N frames (SDK default 20)
# SDK landmark smoothing (affects the landmarks -> solvePnP):
#   "min"     = weakest the SDK allows (ratio 1.0, 1 cached frame). It cannot be switched off fully.
#   "default" = SDK default (ratio 0.05, 5 cached frames)
SMOOTHING = "min"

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

# New pinhole camera for the undistorted image. The lens is not perfectly centred
# (it sees ~53 deg to the left but ~50 deg to the right), so choose focal length AND
# horizontal centre such that the left and right edge of the original image (middle row)
# land exactly on the left and right edge of the new image - no black bar on one side.
side_edges = np.array([[[0, K[1, 2]]], [[W - 1, K[1, 2]]]], dtype=np.float32)
x_left, x_right = cv2.undistortPoints(side_edges, K, D)[:, 0, 0]  # tan(angle) of the edges
f_new = (W - 1) / (x_right - x_left)
cx_new = -f_new * x_left
K_new = np.array([[f_new, 0, cx_new], [0, f_new, H / 2], [0, 0, 1]])
map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (W, H), cv2.CV_16SC2)

# ============================================================================
# 2. Generic 3D face model (millimetres, face frame F, origin = landmark 100)
#    x = face's own right, y = forward (out of the face), z = up.
#    x/z measured on the InspireFace 106-point reference image (scaled with an average
#    pupil distance of 63 mm, left/right averaged); depth y = anthropometric estimates.
#    Not used on purpose: mouth (moves when talking) and jaw outline (slides when the head turns).
# ============================================================================
#   InspireFace 106-pt index : 3D point
FACE_MODEL = {
    51: (46.3, -38.0, 23.6),  # right eye, outer corner
    55: (18.0, -26.0, 24.2),  # right eye, inner corner
    63: (-18.0, -26.0, 24.2),  # left eye, inner corner
    59: (-46.3, -38.0, 23.6),  # left eye, outer corner
    33: (54.5, -38.0, 41.4),  # right eyebrow, outer end
    38: (14.8, -20.0, 45.9),  # right eyebrow, inner end
    47: (-14.8, -20.0, 45.9),  # left eyebrow, inner end
    42: (-54.5, -38.0, 41.4),  # left eyebrow, outer end
    101: (0.0, -18.0, 29.4),  # nose bridge between the eyes
    103: (0.0, -12.0, 19.7),  # nose bridge, upper middle
    102: (0.0, -6.0, 10.0),  # nose bridge, lower middle
    100: (0.0, 0.0, 0.0),  # nose bridge, just above the tip (origin)
    97: (20.6, -22.0, -5.3),  # right nostril wing
    91: (-20.6, -22.0, -5.3),  # left nostril wing
    94: (0.0, -14.0, -12.8),  # bottom of the nose, centre
}
LM_IDS = list(FACE_MODEL.keys())
MODEL_3D = np.array(list(FACE_MODEL.values()), dtype=np.float64)

# OpenCV camera frame (X right, Y down, Z forward) -> our camera frame C (x right, y forward, z up)
C_FROM_CV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)

# A face looking straight back along the optical axis has R_C_F = Rz(180 deg) (reference for angles)
R_FACING_CAMERA = Rotation.from_euler("z", 180, degrees=True).as_matrix()


def solve_face_pose(landmarks_2d):
    """solvePnP for one face, from scratch (no information from earlier frames)."""
    pts_2d = landmarks_2d[LM_IDS].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_3D, pts_2d, K_new, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or tvec[2, 0] <= 0:  # face must be in front of the camera
        return None
    reproj, _ = cv2.projectPoints(MODEL_3D, rvec, tvec, K_new, None)
    err = float(np.mean(np.linalg.norm(reproj[:, 0, :] - pts_2d, axis=1)))
    R_cv_F, _ = cv2.Rodrigues(rvec)  # face frame -> OpenCV camera frame
    R_C_F = C_FROM_CV @ R_cv_F  # face frame -> our camera frame
    p_C = C_FROM_CV @ tvec[:, 0]  # face origin in our camera frame [mm]
    return R_C_F, p_C, err, rvec, tvec


def angles(R_C_F, p_C=None):
    """
    yaw, pitch, roll [deg] relative to 'looking straight back along the optical axis',
    or - if the face position p_C is given - relative to 'looking straight back along
    the camera->face line of sight' (the reference the SDK uses).
    """
    R_ref = R_FACING_CAMERA
    if p_C is not None:
        azimuth = np.arctan2(p_C[0], p_C[1])  # + = face is right of the optical axis
        elevation = np.arctan2(p_C[2], np.hypot(p_C[0], p_C[1]))  # + = face is above it
        R_ref = Rotation.from_euler("ZX", [-azimuth, elevation]).as_matrix() @ R_FACING_CAMERA
    return Rotation.from_matrix(R_ref.T @ R_C_F).as_euler("ZXY", degrees=True)


# ============================================================================
# 3. Main loop (only detection + math, no drawing)
# ============================================================================
isf.launch(resource_path=os.path.expanduser("~/.inspireface/ms/models/tunmxy--InspireFace/snapshots/master/Pikachu"))
session = isf.InspireFaceSession(
    isf.HF_ENABLE_FACE_POSE,  # only for the yaw/pitch cross-check
    isf.HF_DETECT_MODE_LIGHT_TRACK,
    max_detect_num=10,
    detect_pixel_level=640,
)
session.set_track_model_detect_interval(DETECT_INTERVAL)
if SMOOTHING == "min":
    session.set_track_mode_smooth_ratio(1.0)
    session.set_track_mode_num_smooth_cache_frame(1)
else:
    session.set_track_mode_smooth_ratio(0.05)
    session.set_track_mode_num_smooth_cache_frame(5)

rows, all_landmarks, all_rvec, all_tvec = [], [], [], []
end_frame = N_FRAMES if MAX_FRAMES is None else min(START_FRAME + MAX_FRAMES, N_FRAMES)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
t_start = time.time()
try:
    for frame_idx in range(START_FRAME, end_frame):
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)  # step 1: undistort
        faces = session.face_detection(img)  # step 2: detect / track

        for face in faces:
            lm = session.get_face_dense_landmark(face)  # (106, 2) pixel coords in the undistorted image
            result = solve_face_pose(lm)  # step 3
            if result is None:
                continue
            R_C_F, p_C, err, rvec, tvec = result
            yaw, pitch, roll = angles(R_C_F)
            yaw_los, pitch_los, _ = angles(R_C_F, p_C)
            qx, qy, qz, qw = Rotation.from_matrix(R_C_F).as_quat()
            x1, y1, x2, y2 = face.location

            rows.append(
                dict(
                    frame=frame_idx,
                    t_s=(int(timestamps_ns[frame_idx]) - int(timestamps_ns[0])) * 1e-9,
                    timestamp_ns=int(timestamps_ns[frame_idx]),
                    track_id=face.track_id,
                    # full pose from solvePnP, camera frame C
                    x_mm=p_C[0],
                    y_mm=p_C[1],
                    z_mm=p_C[2],
                    qw=qw,
                    qx=qx,
                    qy=qy,
                    qz=qz,
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    # cross-check: solvePnP vs SDK, both relative to the line of sight
                    yaw_rel_los_deg=yaw_los,
                    pitch_rel_los_deg=pitch_los,
                    sdk_yaw=face.yaw,
                    sdk_pitch=face.pitch,
                    # quality values - all computed anyway, no extra cost
                    det_confidence=face.detection_confidence,
                    bbox_x1=x1,
                    bbox_y1=y1,
                    bbox_w_px=x2 - x1,
                    bbox_h_px=y2 - y1,
                    reproj_err_px=err,
                )
            )
            all_landmarks.append(lm)
            all_rvec.append(rvec[:, 0])
            all_tvec.append(tvec[:, 0])

        if frame_idx % 300 == 0:
            el = time.time() - t_start
            done = frame_idx - START_FRAME + 1
            print(f"frame {frame_idx}/{end_frame}  {el:.0f} s  ({done / max(el, 1e-6):.1f} fps)", flush=True)
finally:
    session.release()
    isf.terminate()
    cap.release()
print(f"detection loop: {end_frame - START_FRAME} frames in {time.time() - t_start:.0f} s")

# ============================================================================
# 4. Save + overview plot
# ============================================================================
os.makedirs(OUT_DIR, exist_ok=True)
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no faces found - nothing to save")
df.to_csv(os.path.join(OUT_DIR, "face_pose.csv"), index=False)
np.savez_compressed(
    os.path.join(OUT_DIR, "face_pose.npz"),
    frame=df["frame"].to_numpy(),
    landmarks=np.array(all_landmarks, dtype=np.float32),  # (N, 106, 2), row i = CSV row i
    rvec=np.array(all_rvec),  # solvePnP result in OpenCV convention, for drawing
    tvec=np.array(all_tvec),
    K_new=K_new,
    K=K,
    D=D,
    lm_ids=np.array(LM_IDS),
    model_3d=MODEL_3D,
)
print(f"{len(df)} face poses saved to {OUT_DIR}")

fig, ax = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
sc = ax[0].scatter(df.t_s, np.hypot(df.x_mm, df.y_mm) / 1000, c=df.x_mm, s=1, cmap="coolwarm", vmin=-1500, vmax=1500)
fig.colorbar(sc, ax=ax[0], label="x [mm] (left/right)", pad=0.01)
ax[0].set_ylabel("horizontal distance [m]")
for a, name in zip(ax[1:3], ["yaw", "pitch"]):
    a.scatter(df.t_s, df[f"{name}_rel_los_deg"], s=1, label="solvePnP")
    a.scatter(df.t_s, df[f"sdk_{name}"], s=1, label="SDK (cross-check)")
    a.set_ylabel(f"{name} rel. to line of sight [deg]")
    a.legend(loc="upper right", markerscale=8)
ax[3].scatter(df.t_s, df["roll_deg"], s=1, label="solvePnP")
ax[3].set_ylabel("roll [deg]")
ax[3].legend(loc="upper right", markerscale=8)
ax[-1].set_xlabel("time [s]")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "face_pose_overview.png"), dpi=110)
print("done")
