"""
Click tool for the OptiTrack markers on the headphones (Rigid Body 001..003) in the Neon scene video.
Test only: used to estimate the rotation between Rigid Body 004 and the scene camera without IMU and
without face detection (fit: fit_rigid_body_to_camera_rotation_from_marker_clicks.py).

For every shown frame you just click every marker ball you can see, in any order (no labels needed,
the fit assigns clicks to markers itself). A magnifier (top corner on the other side than the mouse)
shows the area around the mouse and the clicks sub pixel exact; w a s d move the last click by half a pixel.

    left click   add a click
    w a s d      move the last click up / left / down / right by NUDGE_PIXELS
    u            undo the last click of this frame
    n / space    save this frame, next frame
    q / Esc      save and quit

Frames: one every FRAME_STEP_SECONDS over the whole recording, only frames where RB4 and at least one head
are tracked. Already clicked frames are skipped, so the tool can be stopped and started again.

Written (only inside claude_tests/calibration_rb4_imu_camera_and_clock_offset/marker_click_calibration/):
    clicks.csv    recording, frame, u, v                                       (pixels of the full video frame)
    markers.csv   recording, frame, marker, x, y, z                            (measured marker position from the raw
                  OptiTrack CSV, in the frame of Rigid Body 004, already in OpenCV axes p = C^T R_4^T (p_m - p_4), m)
Inputs (raw OptiTrack CSV, scene video, .time) are only read.

Run from anywhere:
    python "ESEKF/claude_tests/calibration_rb4_imu_camera_and_clock_offset/click_optitrack_markers_in_scene_video.py"
"""

import csv
import datetime
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
from esekf_config import (
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "marker_click_calibration"
CLICKS_FILE = OUTPUT_DIR / "clicks.csv"
MARKERS_FILE = OUTPUT_DIR / "markers.csv"

RAW_OPTITRACK_FILE_PATTERN = "OptiTrack Take *M.csv"  # raw export ends with "AM.csv" / "PM.csv"
HEADER_ROW_COUNT = 8
LOCAL_TIMEZONE = datetime.timezone(datetime.timedelta(hours=1))  # CET, November
CAMERA_BODY = "Rigid Body 004"
HEAD_BODIES = ["Rigid Body 001", "Rigid Body 002", "Rigid Body 003"]
# Neon clock minus OptiTrack clock [s], constant per recording
DELTA_SECONDS = {"Kartenspiel": 0.126, "Infostand": 0.136, "Museum": 0.134, "Bahnhofshalle": 0.112}
# columns = OpenCV camera axes (x right, y down, z forward) in Motive body axes (x forward, y up, z right)
C = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])

FRAME_STEP_SECONDS = 15.0
DISPLAY_SCALE = 1.0  # video is 1600 x 1200
MAGNIFIER_SOURCE = 25  # px of the video around the mouse (each side)
MAGNIFIER_ZOOM = 8
NUDGE_PIXELS = 0.5
CLICK_COLOR = (0, 0, 255)
NUDGE_KEYS = {ord("w"): (0, -NUDGE_PIXELS), ord("a"): (-NUDGE_PIXELS, 0),
              ord("s"): (0, NUDGE_PIXELS), ord("d"): (NUDGE_PIXELS, 0)}
WINDOW = "marker clicks  (click | wasd nudge last | u undo | n next | q quit)"


def load_raw_optitrack(csv_path):
    """start epoch, time (N,), rigid bodies {name: (quaternions, positions m)}, head markers {name: positions m}"""
    with open(csv_path, newline="") as file:
        reader = csv.reader(file)
        header_rows = [next(reader) for _ in range(HEADER_ROW_COUNT)]
    metadata = dict(zip(header_rows[0][0::2], header_rows[0][1::2]))
    body_columns, marker_columns = {}, {}
    for column, (column_type, name, kind, axis) in enumerate(
        zip(header_rows[2], header_rows[3], header_rows[6], header_rows[7])
    ):
        if column_type == "Rigid Body" and kind in ("Rotation", "Position"):
            body_columns.setdefault(name, {})[f"{kind} {axis}"] = column
        # measured (not solved) marker positions of the head rigid bodies
        if column_type == "Marker" and kind == "Position" and name.split(":")[0] in HEAD_BODIES:
            marker_columns.setdefault(name, {})[axis] = column
    used = [1] + sorted(
        [c for b in body_columns.values() for c in b.values()]
        + [c for m in marker_columns.values() for c in m.values()]
    )
    data = pd.read_csv(csv_path, skiprows=HEADER_ROW_COUNT, header=None, usecols=used, low_memory=False)
    time = data[1].to_numpy(dtype=float)
    bodies = {
        name: (
            data[[body_columns[name][f"Rotation {a}"] for a in "XYZW"]].to_numpy(dtype=float),
            data[[body_columns[name][f"Position {a}"] for a in "XYZ"]].to_numpy(dtype=float) / 1000.0,
        )
        for name in [CAMERA_BODY, *HEAD_BODIES]
    }
    markers = {
        name: data[[columns[a] for a in "XYZ"]].to_numpy(dtype=float) / 1000.0
        for name, columns in sorted(marker_columns.items())
    }
    start_local = datetime.datetime.strptime(metadata["Capture Start Time"].strip(), "%Y-%m-%d %H.%M.%S.%f")
    return start_local.replace(tzinfo=LOCAL_TIMEZONE).timestamp(), time, bodies, markers


def markers_in_camera_body(bodies, markers, row):
    """{marker name: p (3,)} in the RB4 frame (OpenCV axes), only markers measured in this OptiTrack row"""
    quaternion, position = bodies[CAMERA_BODY][0][row], bodies[CAMERA_BODY][1][row]
    if np.isnan(quaternion).any() or np.isnan(position).any():
        return {}
    world_from_body = Rotation.from_quat(quaternion).as_matrix()
    result = {}
    for name, positions in markers.items():
        if not np.isnan(positions[row]).any():
            result[name] = C.T @ world_from_body.T @ (positions[row] - position)
    return result


def already_clicked(recording_name):
    if not CLICKS_FILE.exists():
        return set()
    clicks = pd.read_csv(CLICKS_FILE)
    return set(clicks.loc[clicks["recording"] == recording_name, "frame"])


def append_rows(path, header, rows):
    new_file = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(header)
        writer.writerows(rows)


class ClickState:
    def __init__(self, image):
        self.image = image
        self.clicks = []
        self.magnifier_center = (image.shape[1] // 2, image.shape[0] // 2)  # video pixels, follows the mouse
        self.magnifier_size = 2 * MAGNIFIER_SOURCE * MAGNIFIER_ZOOM

    def on_mouse(self, event, x, y, flags, param):
        u, v = (x + 0.5) / DISPLAY_SCALE - 0.5, (y + 0.5) / DISPLAY_SCALE - 0.5
        self.magnifier_center = (int(round(u)), int(round(v)))
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((u, v))

    def nudge(self, du, dv):
        """move the last click by a fraction of a pixel (w a s d)"""
        if self.clicks:
            u, v = self.clicks[-1]
            self.clicks[-1] = (u + du, v + dv)

    def render(self, title):
        canvas = self.image.copy()
        for u, v in self.clicks:
            cv2.drawMarker(canvas, (int(round(u)), int(round(v))), CLICK_COLOR, cv2.MARKER_CROSS, 14, 1)
        display = cv2.resize(canvas, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
        # magnifier from the full resolution image, clicks drawn sub pixel exact
        cx, cy = self.magnifier_center
        padded = cv2.copyMakeBorder(self.image, MAGNIFIER_SOURCE, MAGNIFIER_SOURCE, MAGNIFIER_SOURCE,
                                    MAGNIFIER_SOURCE, cv2.BORDER_CONSTANT)
        patch = padded[cy:cy + 2 * MAGNIFIER_SOURCE, cx:cx + 2 * MAGNIFIER_SOURCE]
        zoomed = cv2.resize(patch, None, fx=MAGNIFIER_ZOOM, fy=MAGNIFIER_ZOOM, interpolation=cv2.INTER_NEAREST)
        size = self.magnifier_size
        center = (MAGNIFIER_SOURCE + 0.5) * MAGNIFIER_ZOOM  # display position of the mouse pixel center
        cv2.drawMarker(zoomed, (int(center), int(center)), (0, 255, 0), cv2.MARKER_CROSS, 30, 1)
        for u, v in self.clicks:
            x = (u - (cx - MAGNIFIER_SOURCE) + 0.5) * MAGNIFIER_ZOOM
            y = (v - (cy - MAGNIFIER_SOURCE) + 0.5) * MAGNIFIER_ZOOM
            if 0 <= x < size and 0 <= y < size:
                cv2.drawMarker(zoomed, (int(round(x)), int(round(y))), CLICK_COLOR, cv2.MARKER_CROSS, 40, 2)
        cv2.rectangle(zoomed, (0, 0), (size - 1, size - 1), (255, 255, 255), 1)
        # magnifier on the other half of the image than the mouse, so it never covers it
        left = display.shape[1] - size if cx * DISPLAY_SCALE < display.shape[1] / 2 else 0
        display[:size, left:left + size] = zoomed
        text_x = 10 if left else size + 10
        cv2.putText(display, title, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return display


def main():
    recording_dir = prompt_recording_selection(find_recording_dirs(RECORDINGS_DIR, RAW_OPTITRACK_FILE_PATTERN))
    csv_path = next(recording_dir.glob(RAW_OPTITRACK_FILE_PATTERN))
    delta = next(v for k, v in DELTA_SECONDS.items() if recording_dir.name.endswith(k))
    print(f"reading {csv_path.name} (takes a while) ...")
    start_epoch, optitrack_time, bodies, markers = load_raw_optitrack(csv_path)
    frame_timestamps = np.fromfile(recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8")
    video = cv2.VideoCapture(str(recording_dir / SCENE_VIDEO_FILE_NAME))
    frame_count = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_timestamps))

    # candidate frames: every FRAME_STEP_SECONDS, nearest OptiTrack row, RB4 and >= 1 head marker measured
    step = int(round(FRAME_STEP_SECONDS * video.get(cv2.CAP_PROP_FPS)))
    done = already_clicked(recording_dir.name)
    candidates = []
    for frame in range(0, frame_count, step):
        t = frame_timestamps[frame] / 1e9 - start_epoch - delta
        if not optitrack_time[0] <= t <= optitrack_time[-1] or frame in done:
            continue
        row = int(np.argmin(np.abs(optitrack_time - t)))
        marker_positions = markers_in_camera_body(bodies, markers, row)
        if any(p[2] > 0.3 for p in marker_positions.values()):  # at least one marker in front
            candidates.append((frame, marker_positions))
    print(f"{len(candidates)} frames to click ({len(done)} already done)")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        for index, (frame, marker_positions) in enumerate(candidates):
            video.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = video.read()
            if not ok:
                continue
            state = ClickState(image)
            cv2.setMouseCallback(WINDOW, state.on_mouse)
            while True:
                title = f"frame {frame}  ({index + 1}/{len(candidates)})  clicks: {len(state.clicks)}"
                cv2.imshow(WINDOW, state.render(title))
                key = cv2.waitKey(20) & 0xFF
                if key == ord("u") and state.clicks:
                    state.clicks.pop()
                elif key in NUDGE_KEYS:
                    state.nudge(*NUDGE_KEYS[key])
                elif key in (ord("n"), ord(" "), ord("q"), 27):
                    break
            if state.clicks:
                append_rows(CLICKS_FILE, ["recording", "frame", "u", "v"],
                            [[recording_dir.name, frame, f"{u:.2f}", f"{v:.2f}"] for u, v in state.clicks])
                append_rows(MARKERS_FILE, ["recording", "frame", "marker", "x", "y", "z"],
                            [[recording_dir.name, frame, name, *(f"{c:.6f}" for c in p)]
                             for name, p in marker_positions.items()])
                print(f"frame {frame}: {len(state.clicks)} clicks saved")
            if key in (ord("q"), 27):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    main()
