"""
Interactive 3D view of one filter result (version and recording prompted) next to its ground truth,
global frame, with a time slider and play/pause, only for looking at it live (nothing is written):

    blue      RB4 (IMU) from the ground truth          point, body axes, label "RB4", trail
    green     RB1-3 (speaker heads) from the ground truth  point, body axes, label "RB<n>", trail
    black       IMU from the prediction                  point, body axes, label "IMU", trail
    orange    every confirmed speaker of the prediction  only a point (no axes, no id, no trail)

Reads from <version>/<recording>/read_only_data/:
    pred_global_30hz.csv    (postprocess_filter_results.py, no tentative speakers)
    gt_global_aligned.csv   (postprocess_ground_truth.py, origin and yaw aligned to the filter start)
One display frame per video frame of the prediction, the gt sample with the nearest "Timestamp (ns)"
(nearest_samples in eval_helper_funcs.py). Quaternions w x y z, R(q) rotates body -> world,
so the columns of R(q) are the body axes in world coordinates. Positions in meters, z = up.

Run from ESEKF/:
    python scripts/evaluation/visualization/view_filter_result_and_ground_truth_3d.py
"""

import time as wall_clock

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

from esekf_config import GLOBAL_DIR_NAME, PRED_AND_GT_FILES, VERSION_RESULTS_DIR
from modules.definitions.filter_defs import get_def
from modules.definitions.helper_funcs import R
from modules.evaluation.eval_helper_funcs import nearest_samples
from modules.evaluation.extract_optitrack_data_ignoring_header_info import (
    MOTIVE_HEADER_ROWS,
    column_values,
    read_motive_file,
    rigid_body_columns,
)
from modules.evaluation.find_and_read_filter_runs_of_version import (
    CONFIRMED_SPEAKER_STATE_PART,
    IMU_STATE_PART,
    data_file,
    filter_runs,
    read_filter_history,
)
from modules.filter_runtime.recording_selection import (
    prompt_existing_version,
    prompt_recording_selection,
)

# rigid body name -> gt_id
GT_ENTITIES = {
    "Rigid Body 001": "RB1",
    "Rigid Body 002": "RB2",
    "Rigid Body 003": "RB3",
    "Rigid Body 004": "RB4",
}
IMU_GT_ID = "RB4"
TIMESTAMP_COLUMN_NAME = "Timestamp (ns)"
POSITION_COLUMNS = get_def("imu position")["dims"]
ORIENTATION_COLUMNS = get_def("imu orientation")["dims"]

GT_IMU_COLOR = "tab:blue"
GT_SPEAKER_COLOR = "tab:green"
PRED_IMU_COLOR = "black"
PRED_SPEAKER_COLOR = "tab:orange"
AXIS_COLORS = ("red", "green", "blue")  # body x, y, z
BODY_AXIS_LENGTH_METERS = 0.15
DISPLAY_RATE_HZ = 30
TRAIL_SECONDS = 5.0
LABEL_FONT_SIZE = 11
AXIS_LIMIT_MARGIN_METERS = 0.2
# axis limits = ground truth extent scaled around its center (z twice as much), objects outside are
# still drawn (not clipped)
AXIS_LIMIT_GROUND_TRUTH_EXTENT_FACTOR = 3.0
AXIS_LIMIT_HEIGHT_FACTOR = 2.0


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def read_prediction(pred_file):
    """
    frame timestamps [ns] (one per video frame, from the imu rows), the IMU track
    and the confirmed speaker positions per frame [(k x 3), ...] (k = 0 in frames without a speaker)
    """
    pred = read_filter_history(pred_file)
    imu_rows = pred[pred["state_part"] == IMU_STATE_PART]
    frame_timestamps = imu_rows["timestamp_ns"].to_numpy(dtype=np.int64)
    imu_track = track(
        imu_rows[POSITION_COLUMNS].to_numpy(dtype=float),
        imu_rows[ORIENTATION_COLUMNS].to_numpy(dtype=float),
    )

    speaker_rows = pred[pred["state_part"] == CONFIRMED_SPEAKER_STATE_PART]
    speaker_frames = np.searchsorted(
        frame_timestamps, speaker_rows["timestamp_ns"].to_numpy(dtype=np.int64)
    )
    speaker_positions = speaker_rows[POSITION_COLUMNS].to_numpy(dtype=float)
    # rows are sorted by time, so each frame is one block, split at the first row of every frame
    speakers_per_frame = np.split(
        speaker_positions,
        np.searchsorted(speaker_frames, np.arange(1, len(frame_timestamps))),
    )
    return frame_timestamps, imu_track, speakers_per_frame


def read_ground_truth_at_frames(gt_file, frame_timestamps):
    """{gt_id: track}, the gt sample with the nearest timestamp per video frame, NaN in tracking gaps"""
    rows = read_motive_file(gt_file)
    header, data_rows = rows[:MOTIVE_HEADER_ROWS], rows[MOTIVE_HEADER_ROWS:]
    timestamp_column = header[7].index(TIMESTAMP_COLUMN_NAME)
    columns = rigid_body_columns(header)
    gt_timestamps = np.array(
        [int(row[timestamp_column]) for row in data_rows], dtype=np.int64
    )
    samples = nearest_samples(gt_timestamps, frame_timestamps)

    tracks = {}
    for name, gt_id in GT_ENTITIES.items():
        quaternion_columns, position_columns = columns[name]
        tracks[gt_id] = track(
            column_values(data_rows, position_columns)[samples],
            column_values(data_rows, quaternion_columns)[samples],
        )
    return tracks


def track(positions, quaternions):
    """positions (N x 3) and rotation matrices R(q) (N x 3 x 3), NaN rows stay NaN"""
    rotations = np.full((len(quaternions), 3, 3), np.nan)
    for index, quaternion in enumerate(quaternions):
        if not np.isnan(quaternion).any():
            rotations[index] = R(quaternion)
    return {"positions": positions, "rotations": rotations}


# ---------------------------------------------------------------------------
# 3D view
# ---------------------------------------------------------------------------


def animate_3d(time, labeled_tracks, speakers_per_frame, ground_truth_tracks, title):
    """
    labeled_tracks: [(label, color, track)], drawn with point, body axes, label and trail,
    speakers_per_frame: only points,
    ground_truth_tracks: only for the axis limits
    """
    trail_frames = int(TRAIL_SECONDS * DISPLAY_RATE_HZ)

    figure = plt.figure(figsize=(11, 9))
    axes_3d = figure.add_axes([0.0, 0.12, 1.0, 0.85], projection="3d")
    ground_truth_positions = np.concatenate(
        [ground_truth_track["positions"] for ground_truth_track in ground_truth_tracks]
    )
    ground_truth_lower = np.nanmin(ground_truth_positions, axis=0)
    ground_truth_upper = np.nanmax(ground_truth_positions, axis=0)
    center = (ground_truth_lower + ground_truth_upper) / 2
    half_extent = (
        AXIS_LIMIT_GROUND_TRUTH_EXTENT_FACTOR
        * (ground_truth_upper - ground_truth_lower)
        / 2
        + AXIS_LIMIT_MARGIN_METERS
    )
    half_extent[2] *= AXIS_LIMIT_HEIGHT_FACTOR
    lower = center - half_extent
    upper = center + half_extent
    axes_3d.set_xlim(lower[0], upper[0])
    axes_3d.set_ylim(lower[1], upper[1])
    axes_3d.set_zlim(lower[2], upper[2])
    axes_3d.set_box_aspect(upper - lower)
    axes_3d.set_xlabel("x [m]")
    axes_3d.set_ylabel("y [m]")
    axes_3d.set_zlabel("z up [m]")

    def make_artists(label, color):
        point = axes_3d.plot([], [], [], "o", color=color, markersize=7)[0]
        trail = axes_3d.plot([], [], [], "-", color=color, linewidth=1, alpha=0.5)[0]
        body_axes = [
            axes_3d.plot([], [], [], "-", color=axis_color, linewidth=2)[0]
            for axis_color in AXIS_COLORS
        ]
        name_text = axes_3d.text(
            0, 0, 0, "", color=color, fontsize=LABEL_FONT_SIZE, fontweight="bold"
        )
        return point, trail, body_axes, name_text

    labeled_artists = [make_artists(label, color) for label, color, _ in labeled_tracks]
    speaker_points = axes_3d.plot(
        [], [], [], "o", color=PRED_SPEAKER_COLOR, markersize=5, linestyle=""
    )[0]
    # legend: one entry per color
    for label, color in [
        ("RB4 (IMU, ground truth)", GT_IMU_COLOR),
        ("RB1-3 (speakers, ground truth)", GT_SPEAKER_COLOR),
        ("IMU (prediction)", PRED_IMU_COLOR),
        ("speakers (prediction)", PRED_SPEAKER_COLOR),
    ]:
        axes_3d.plot([], [], [], "o", color=color, label=label)
    axes_3d.legend(loc="upper left", fontsize=8)
    title_text = axes_3d.set_title(title)

    slider_axes = figure.add_axes([0.15, 0.04, 0.6, 0.03])
    time_slider = Slider(slider_axes, "time [s]", time[0], time[-1], valinit=time[0])
    button_axes = figure.add_axes([0.8, 0.03, 0.1, 0.05])
    play_button = Button(button_axes, "pause")
    # playback follows the wall clock: if drawing is slower than DISPLAY_RATE_HZ, frames are skipped
    # instead of slowing the recording down
    state = {
        "playing": True,
        "playback_time": time[0],
        "last_wall_time": None,
        "updating_slider": False,
    }

    def frame_at(playback_time):
        return min(int(np.searchsorted(time, playback_time)), len(time) - 1)

    def draw_track(labeled_track, artists, frame, label):
        point, trail, body_axes, name_text = artists
        position = labeled_track["positions"][frame]
        if np.isnan(position).any():  # tracking gap
            for line in [point, trail, *body_axes]:
                line.set_data_3d([], [], [])
            name_text.set_text("")
            return
        trail_positions = labeled_track["positions"][
            max(0, frame - trail_frames) : frame + 1
        ]
        trail.set_data_3d(
            trail_positions[:, 0], trail_positions[:, 1], trail_positions[:, 2]
        )
        point.set_data_3d([position[0]], [position[1]], [position[2]])
        for column, line in enumerate(body_axes):
            tip = (
                position
                + BODY_AXIS_LENGTH_METERS * labeled_track["rotations"][frame][:, column]
            )
            line.set_data_3d(
                [position[0], tip[0]], [position[1], tip[1]], [position[2], tip[2]]
            )
        name_text.set_position_3d(position)
        name_text.set_text(f" {label}")

    def draw_frame(frame):
        for (label, _, labeled_track), artists in zip(labeled_tracks, labeled_artists):
            draw_track(labeled_track, artists, frame, label)
        speakers = speakers_per_frame[frame]
        speaker_points.set_data_3d(speakers[:, 0], speakers[:, 1], speakers[:, 2])
        title_text.set_text(
            f"{title}   t = {time[frame]:7.2f} s   predicted speakers: {len(speakers)}"
        )

    def on_slider_change(value):
        if state["updating_slider"]:
            return
        state["playback_time"] = value
        state["last_wall_time"] = None
        draw_frame(frame_at(value))
        figure.canvas.draw_idle()

    def on_play_clicked(_event):
        state["playing"] = not state["playing"]
        state["last_wall_time"] = None
        play_button.label.set_text("pause" if state["playing"] else "play")

    def step(_):
        if not state["playing"]:
            return
        now = wall_clock.perf_counter()
        if state["last_wall_time"] is not None:
            state["playback_time"] += now - state["last_wall_time"]
        state["last_wall_time"] = now
        if state["playback_time"] > time[-1]:  # loop
            state["playback_time"] = time[0]
        frame = frame_at(state["playback_time"])
        draw_frame(frame)
        state["updating_slider"] = True
        time_slider.set_val(time[frame])
        state["updating_slider"] = False

    time_slider.on_changed(on_slider_change)
    play_button.on_clicked(on_play_clicked)
    draw_frame(0)
    animation = FuncAnimation(
        figure, step, interval=1000 / DISPLAY_RATE_HZ, cache_frame_data=False
    )
    return figure, animation, (time_slider, play_button)


def view_filter_result_and_ground_truth_3d(version_dir, recording_dir):
    """one recording of version_dir, global frame, no prompts, blocks until the window is closed"""
    pred_file_name, gt_file_name = PRED_AND_GT_FILES[GLOBAL_DIR_NAME]
    frame_timestamps, pred_imu_track, speakers_per_frame = read_prediction(
        data_file(recording_dir, pred_file_name)
    )
    gt_tracks = read_ground_truth_at_frames(
        data_file(recording_dir, gt_file_name), frame_timestamps
    )
    time = (frame_timestamps - frame_timestamps[0]) / 1e9

    labeled_tracks = [(IMU_GT_ID, GT_IMU_COLOR, gt_tracks[IMU_GT_ID])]
    labeled_tracks += [
        (gt_id, GT_SPEAKER_COLOR, gt_track)
        for gt_id, gt_track in gt_tracks.items()
        if gt_id != IMU_GT_ID
    ]
    labeled_tracks.append(("IMU", PRED_IMU_COLOR, pred_imu_track))

    # keep references, otherwise animation and widgets get garbage collected
    _figure, _animation, _widgets = animate_3d(
        time,
        labeled_tracks,
        speakers_per_frame,
        list(gt_tracks.values()),
        f"{version_dir.name} · {GLOBAL_DIR_NAME} · {recording_dir.name}",
    )
    plt.show()


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    recording_dir = prompt_recording_selection(filter_runs(version_dir))
    view_filter_result_and_ground_truth_3d(version_dir, recording_dir)


if __name__ == "__main__":
    main()
