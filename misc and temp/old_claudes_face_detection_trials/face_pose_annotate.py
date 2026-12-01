"""
Step 2 of 2 (optional): draw the results of face_pose_detect.py into a video.
Reads face_pose.csv + face_pose.npz, so no face detection is run here.

Run from inside this folder:  python face_pose_annotate.py
"""

import os

import cv2
import numpy as np
import pandas as pd

RECORDING = (
    "../../lab_recordings/test_6_24.11_großer Test, 4 Szenarien/2026-11-24-12-08-11"
)
VIDEO = os.path.join(RECORDING, "Neon Scene Camera v1 ps1.mp4")
OUT_DIR = "face_pose_output"
VIDEO_SCALE = 0.5  # size of the output video

df = pd.read_csv(os.path.join(OUT_DIR, "face_pose.csv"))
data = np.load(os.path.join(OUT_DIR, "face_pose.npz"))
K, D, K_new = data["K"], data["D"], data["K_new"]
landmarks, rvecs, tvecs, lm_ids = data["landmarks"], data["rvec"], data["tvec"], data["lm_ids"]

cap = cv2.VideoCapture(VIDEO)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (W, H), cv2.CV_16SC2)
writer = cv2.VideoWriter(
    os.path.join(OUT_DIR, "face_pose.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    cap.get(cv2.CAP_PROP_FPS),
    (int(W * VIDEO_SCALE), int(H * VIDEO_SCALE)),
)

rows_per_frame = df.groupby("frame").indices  # frame -> row numbers in CSV / npz
axes_3d = np.array(
    [[0, 0, 0], [60, 0, 0], [0, 60, 0], [0, 0, 60]], dtype=np.float64
)  # 60 mm face axes
first_frame, last_frame = int(df["frame"].min()), int(df["frame"].max())
cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
n_frames = last_frame + 1

for frame_idx in range(first_frame, n_frames):
    ok, frame = cap.read()
    if not ok:
        break
    img = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

    for i in rows_per_frame.get(frame_idx, []):
        r = df.iloc[i]
        x1, y1 = int(r.bbox_x1), int(r.bbox_y1)
        x2, y2 = x1 + int(r.bbox_w_px), y1 + int(r.bbox_h_px)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 170, 80), 2)
        for j, (x, y) in enumerate(
            landmarks[i]
        ):  # all 106 small, the ones used for solvePnP big
            used = j in lm_ids
            cv2.circle(
                img,
                (int(x), int(y)),
                3 if used else 1,
                (0, 255, 255) if used else (200, 200, 200),
                -1,
            )
        # face axes projected with the real camera model: x red, y green, z blue
        pts, _ = cv2.projectPoints(axes_3d, rvecs[i], tvecs[i], K_new, None)
        o = tuple(pts[0, 0].astype(int))
        for k, color in zip(range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
            cv2.line(img, o, tuple(pts[k, 0].astype(int)), color, 3)
        lines = [
            f"id {int(r.track_id)}  x {r.x_mm:.0f} y {r.y_mm:.0f} z {r.z_mm:.0f} mm",
            f"yaw {r.yaw_deg:.0f} pitch {r.pitch_deg:.0f} roll {r.roll_deg:.0f}",
            f"conf {r.det_confidence:.2f} err {r.reproj_err_px:.1f}px",
        ]
        for k, t in enumerate(lines):
            p = (x1, y2 + 25 + 25 * k)
            cv2.putText(img, t, p, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, t, p, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(
        img,
        f"frame {frame_idx}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )
    writer.write(cv2.resize(img, None, fx=VIDEO_SCALE, fy=VIDEO_SCALE))
    if frame_idx % 1000 == 0:
        print(f"frame {frame_idx}/{n_frames}", flush=True)

cap.release()
writer.release()
print("done")
