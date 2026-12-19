"""
Interactive 3D viewer: OptiTrack ground truth plus the face detections of one recording.

    points + axes   Rigid Body 001..004 (OptiTrack), 004 = Neon glasses
    crosses         detected nose tips (face_detections*.csv), in the color of the rigid body they belong to,
                    with the detection confidence next to them
    magenta         assumed position of the scene camera

Per video frame
  1. frame timestamp (Neon) -> OptiTrack time (wall clock + cross correlation of |omega|), nearest OptiTrack frame
  2. camera pose from Rigid Body 004: position = pivot, rotation from the gyro fit (independent of the faces).
     The checkbox "RB4 offset" adds the constant CAMERA_POSITION_OFFSET / CAMERA_ROTATION_OFFSET_DEG on top
  3. detected nose tips (camera frame) -> room
  4. every detected face is assigned to one of the heads (smallest sum of distances, no threshold),
     a face that is left over (more faces than heads) is not shown

Everything is only read, nothing is written.

Keys: E = next video frame, W = previous video frame (both pause the playback, hold = repeat)
Mouse: drag = rotate, right drag = zoom

Run from anywhere:
    python "ESEKF/claude_tests/face_detection_vs_optitrack/view_optitrack_and_face_detections_3d.py"
        asks for a recording with out/intermediate tests/<recording>/face_detections*.csv
    python "ESEKF/claude_tests/face_detection_vs_optitrack/view_optitrack_and_face_detections_3d.py" <path>/<recording name>/face_detections.csv
        uses this file, the name of its folder has to be the recording name
"""

import sys
import time as wall_clock
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, CheckButtons, Slider
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ESEKF/
sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for imports of sibling scripts
# compare_solvepnp_with_optitrack switches matplotlib to Agg (no window) on import, switched back below
INTERACTIVE_BACKEND = matplotlib.get_backend()
from compare_solvepnp_with_optitrack import (
    CAMERA_BODY,
    HEAD_BODIES,
    find_time_offset,
    kabsch,
    load_optitrack,
)
from esekf_config import (
    FACE_DETECTIONS_FILE_NAME,
    IMU_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import IMU_CAM_ROTATION
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)

matplotlib.use(INTERACTIVE_BACKEND)

OPTITRACK_FILE_PATTERN = "OptiTrack*_unlabeled_markers_removed.csv"
FACE_DETECTIONS_FILE_PATTERN = FACE_DETECTIONS_FILE_NAME.replace(".csv", "*.csv")

# constant offset scene camera <- Rigid Body 004, fitted to the face detections of Kartenspiel (2026-12-15)
CAMERA_POSITION_OFFSET = np.array([-0.0127, -0.0100, 0.0164])  # [m], Rigid Body 004 axes: x forward, y left, z up
CAMERA_ROTATION_OFFSET_DEG = np.array([1.955, 0.267, 1.038])  # rotation vector, camera axes: x right, y down, z forward

# body rates above this count as "moving" for the gyro fit, below 0.03 rad/s as "resting" (gyro bias)
GYRO_FIT_MOVING_THRESHOLD = 0.2
GYRO_BIAS_RESTING_THRESHOLD = 0.03

MAX_TIME_DIFFERENCE_SECONDS = 0.01  # no OptiTrack frame this close -> body is not shown
BODY_AXIS_LENGTH_METERS = 0.12
DRAW_INTERVAL_MS = 40
HEAD_COLORS = ("tab:orange", "tab:purple", "tab:cyan")
GLASSES_COLOR = "black"
CAMERA_COLOR = "magenta"
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")  # body x, y, z
# key -> number of video frames, q is not free (matplotlib closes the window with it)
FRAME_STEP_KEYS = {"e": 1, "w": -1}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def select_face_detections():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    output_dirs = find_recording_dirs(INTERMEDIATE_TESTS_DIR, FACE_DETECTIONS_FILE_PATTERN)
    if not output_dirs:
        sys.exit(
            f"no {FACE_DETECTIONS_FILE_PATTERN} in {INTERMEDIATE_TESTS_DIR}/<recording>/, "
            "run run_face_detection.py first or pass the path of a CSV"
        )
    csv_files = sorted(prompt_recording_selection(output_dirs).glob(FACE_DETECTIONS_FILE_PATTERN))
    return csv_files[0] if len(csv_files) == 1 else prompt_file_selection(csv_files)


def camera_body_from_opencv(imu_data, time_offset, camera_body):
    """
    rotation matrix, columns = OpenCV camera axes in Rigid Body 004 axes:
    (Rigid Body 004 <- IMU, gyro fit) @ (IMU <- camera, IMU_CAM_ROTATION)
    """
    imu_times = (
        imu_data["timestamp [ns]"].to_numpy() / 1e9 - time_offset
    )  # in OptiTrack time
    gyro = np.deg2rad(
        imu_data[["gyro x [deg/s]", "gyro y [deg/s]", "gyro z [deg/s]"]].to_numpy()
    )

    time, _, rotations = camera_body
    body_rates = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / np.diff(time)[
        :, None
    ]
    middle_time = (time[:-1] + time[1:]) / 2
    body_rates_at_imu = np.column_stack(
        [np.interp(imu_times, middle_time, body_rates[:, axis]) for axis in range(3)]
    )
    body_speed = np.linalg.norm(body_rates_at_imu, axis=1)
    gyro_bias = np.median(gyro[body_speed < GYRO_BIAS_RESTING_THRESHOLD], axis=0)
    moving = body_speed > GYRO_FIT_MOVING_THRESHOLD
    body_from_imu = kabsch(gyro[moving] - gyro_bias, body_rates_at_imu[moving])

    imu_from_camera = Rotation.from_quat(
        IMU_CAM_ROTATION, scalar_first=True
    ).as_matrix()
    return body_from_imu @ imu_from_camera


def nearest_poses(body, query_times):
    """positions (N, 3) and rotation matrices (N, 3, 3) of the nearest OptiTrack frames, NaN without one"""
    time, positions, rotations = body
    index = np.clip(np.searchsorted(time, query_times), 1, len(time) - 1)
    index -= (query_times - time[index - 1]) < (time[index] - query_times)
    missing = np.abs(time[index] - query_times) > MAX_TIME_DIFFERENCE_SECONDS
    nearest_positions, nearest_rotations = positions[index], rotations[index].as_matrix()
    nearest_positions[missing] = np.nan
    nearest_rotations[missing] = np.nan
    return nearest_positions, nearest_rotations


def assign_faces(face_detections, head_positions, camera_positions, world_from_camera):
    """
    detected nose tips in the camera frame (frames, heads, 3) and detection confidences (frames, heads),
    NaN where a head was not detected
    """
    assigned = np.full(head_positions.shape, np.nan)
    confidences = np.full(head_positions.shape[:2], np.nan)
    for frame_index, faces in face_detections.groupby("frame_index"):
        if np.isnan(head_positions[frame_index]).any() or np.isnan(camera_positions[frame_index]).any():
            continue
        nose_tips = faces[["px", "py", "pz"]].to_numpy()
        heads_in_camera = (head_positions[frame_index] - camera_positions[frame_index]) @ world_from_camera[frame_index]
        distances = np.linalg.norm(nose_tips[:, None] - heads_in_camera[None], axis=2)
        face_rows, head_columns = linear_sum_assignment(distances)
        assigned[frame_index, head_columns] = nose_tips[face_rows]
        confidences[frame_index, head_columns] = faces["confidence"].to_numpy()[face_rows]
    return assigned, confidences


def load_scene(face_detections_path):
    recording_dir = RECORDINGS_DIR / face_detections_path.parent.name
    if not recording_dir.is_dir():
        sys.exit(f"{face_detections_path.parent.name} is not a recording in {RECORDINGS_DIR}")
    print(f"reading {recording_dir.name} ...")
    face_detections = pd.read_csv(face_detections_path)
    frame_timestamps = np.fromfile(recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8")
    # a section (face_detections_60s.csv) ends at its last frame with a face
    frame_timestamps = frame_timestamps[: face_detections["frame_index"].max() + 1]

    optitrack_start_epoch, bodies = load_optitrack(sorted(recording_dir.glob(OPTITRACK_FILE_PATTERN))[0])
    imu_data = pd.read_csv(recording_dir / IMU_FILE_NAME)
    time_offset, shift, correlation = find_time_offset(imu_data, optitrack_start_epoch, bodies[CAMERA_BODY])
    print(f"time sync: wall clock {1000 * shift:+.0f} ms (cross correlation r = {correlation:.3f})")
    body_from_camera = camera_body_from_opencv(imu_data, time_offset, bodies[CAMERA_BODY])

    query_times = frame_timestamps / 1e9 - time_offset
    glasses_positions, glasses_rotations = nearest_poses(bodies[CAMERA_BODY], query_times)
    heads = [nearest_poses(bodies[name], query_times) for name in HEAD_BODIES]
    head_positions = np.stack([positions for positions, _ in heads], axis=1)
    head_rotations = np.stack([rotations for _, rotations in heads], axis=1)

    nose_tips, confidences = assign_faces(
        face_detections, head_positions, glasses_positions, glasses_rotations @ body_from_camera
    )

    # camera pose and detected faces in the room, without and with the constant offset
    rotation_offset = Rotation.from_rotvec(np.radians(CAMERA_ROTATION_OFFSET_DEG)).as_matrix()
    cameras, faces = [], []
    for position_offset, camera_rotation in (
        (np.zeros(3), body_from_camera),
        (CAMERA_POSITION_OFFSET, body_from_camera @ rotation_offset),
    ):
        camera_positions = glasses_positions + glasses_rotations @ position_offset
        world_from_camera = glasses_rotations @ camera_rotation
        cameras.append(camera_positions)
        faces.append(camera_positions[:, None] + np.einsum("nij,nhj->nhi", world_from_camera, nose_tips))

    return {
        "title": recording_dir.name,
        "time": (frame_timestamps - frame_timestamps[0]) / 1e9,
        "body_positions": np.concatenate([head_positions, glasses_positions[:, None]], axis=1),
        "body_rotations": np.concatenate([head_rotations, glasses_rotations[:, None]], axis=1),
        "cameras": cameras,  # [without offset, with offset]
        "faces": faces,
        "confidences": confidences,
    }


# ---------------------------------------------------------------------------
# viewer
# ---------------------------------------------------------------------------


def set_point(artist, position):
    artist.set_data_3d(*position.reshape(3, 1))


def show_scene(scene):
    time, body_positions, body_rotations = scene["time"], scene["body_positions"], scene["body_rotations"]
    figure = plt.figure(figsize=(11, 9))
    axes_3d = figure.add_axes([0.0, 0.12, 1.0, 0.83], projection="3d")
    all_positions = body_positions.reshape(-1, 3)
    lower = np.nanpercentile(all_positions, 0.5, axis=0) - 0.3
    upper = np.nanpercentile(all_positions, 99.5, axis=0) + 0.3
    axes_3d.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
    axes_3d.set(xlabel="x [m]", ylabel="y [m]", zlabel="z up [m]")
    axes_3d.set_box_aspect(upper - lower)

    def new_point(marker, color, label, size):
        return axes_3d.plot([], [], [], marker, color=color, label=label, markersize=size, markeredgewidth=2)[0]

    body_colors = (*HEAD_COLORS, GLASSES_COLOR)
    body_names = (*HEAD_BODIES, f"{CAMERA_BODY} (glasses)")
    body_points = [new_point("o", color, name, 6) for color, name in zip(body_colors, body_names)]
    body_axes = [[axes_3d.plot([], [], [], color=color, linewidth=2)[0] for color in AXIS_COLORS] for _ in body_names]
    face_points = [new_point("x", color, f"detected nose, {name}", 10) for color, name in zip(HEAD_COLORS, HEAD_BODIES)]
    confidence_texts = [axes_3d.text(0, 0, 0, "", color=color, fontsize=10) for color in HEAD_COLORS]
    camera_point = new_point("^", CAMERA_COLOR, "scene camera", 6)
    axes_3d.legend(loc="upper left", fontsize=8)

    time_slider = Slider(figure.add_axes([0.1, 0.04, 0.5, 0.03]), "time [s]", 0.0, time[-1], valinit=0.0)
    play_button = Button(figure.add_axes([0.68, 0.03, 0.08, 0.05]), "play")
    offset_checkbox = CheckButtons(figure.add_axes([0.79, 0.03, 0.16, 0.05]), ["RB4 offset"], [False])
    # playback follows the wall clock, frames are skipped if drawing is slower
    state = {"playing": False, "playback_time": 0.0, "last_wall_time": None, "updating_slider": False}

    def current_frame():
        return min(int(np.searchsorted(time, state["playback_time"])), len(time) - 1)

    def draw():
        frame = current_frame()
        variant = int(offset_checkbox.get_status()[0])
        for body, (point, lines) in enumerate(zip(body_points, body_axes)):
            position = body_positions[frame, body]
            set_point(point, position)
            for axis, line in enumerate(lines):
                tip = position + BODY_AXIS_LENGTH_METERS * body_rotations[frame, body][:, axis]
                line.set_data_3d(*np.stack([position, tip], axis=1))
        for head, (point, text) in enumerate(zip(face_points, confidence_texts)):
            face_position = scene["faces"][variant][frame, head]
            set_point(point, face_position)
            detected = not np.isnan(face_position).any()
            text.set_visible(detected)
            if detected:
                text.set_position_3d(face_position)
                text.set_text(f"   {scene['confidences'][frame, head]:.2f}")  # spaces: gap to the cross
        set_point(camera_point, scene["cameras"][variant][frame])
        axes_3d.set_title(f"{scene['title']}   t = {time[frame]:.2f} s   frame {frame}")
        figure.canvas.draw_idle()

    def on_slider_change(value):
        if state["updating_slider"]:
            return
        state.update(playback_time=value, last_wall_time=None)
        draw()

    def set_playing(playing):
        state.update(playing=playing, last_wall_time=None)
        play_button.label.set_text("pause" if playing else "play")
        figure.canvas.draw_idle()

    def on_play_clicked(_event):
        set_playing(not state["playing"])

    def on_key_press(event):
        frame_step = FRAME_STEP_KEYS.get((event.key or "").lower())
        if frame_step is None:
            return
        set_playing(False)
        frame = int(np.clip(current_frame() + frame_step, 0, len(time) - 1))
        time_slider.set_val(time[frame])  # moves the slider and draws the frame

    def step(_):
        if not state["playing"]:
            return
        now = wall_clock.perf_counter()
        if state["last_wall_time"] is not None:
            state["playback_time"] = (state["playback_time"] + now - state["last_wall_time"]) % time[-1]  # loop
        state["last_wall_time"] = now
        state["updating_slider"] = True
        time_slider.set_val(state["playback_time"])
        state["updating_slider"] = False
        draw()

    time_slider.on_changed(on_slider_change)
    play_button.on_clicked(on_play_clicked)
    figure.canvas.mpl_connect("key_press_event", on_key_press)
    offset_checkbox.on_clicked(lambda _label: draw())
    draw()
    animation = FuncAnimation(figure, step, interval=DRAW_INTERVAL_MS, cache_frame_data=False)
    return figure, animation, (time_slider, play_button, offset_checkbox)


def main():
    scene = load_scene(select_face_detections())
    # keep references, otherwise animation and widgets get garbage collected
    _figure, _animation, _widgets = show_scene(scene)
    plt.show()


if __name__ == "__main__":
    main()
