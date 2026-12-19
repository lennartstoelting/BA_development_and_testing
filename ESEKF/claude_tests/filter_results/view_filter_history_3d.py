"""
3D viewer for the filter output filter_history_30hz*.csv of one recording (out/intermediate tests/<recording>/):
the IMU (head) and every speaker (labeled with its id) as a point plus its three body axes, with a trail,
a time slider and play/pause. A short summary per speaker is printed to the terminal.

CSV format (long format, see Filter._log_full_state_30Hz): one block of rows per video frame,
all rows of a block share timestamp_ns / elapsed_time
    state_part = "imu":                  p, v, q, a_b, omega_b
    state_part = "speaker (tentative)":  p_s, v_s, q_s in the first 10 state columns, rest nan
    state_part = "speaker":              same, speaker is confirmed
Speakers come and go, a discarded speaker id never comes back.
Only confirmed speakers are drawn, tentative rows are skipped (they never count as detections).
Quaternions are Hamilton [w, x, y, z], R(q) rotates body -> world, so the columns of R(q)
are the body axes in world coordinates. Positions in meters, world frame z = up.
The CSV is only read, never written.
"""

import time as wall_clock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from scipy.spatial.transform import Rotation

from esekf_config import INTERMEDIATE_TESTS_DIR
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)

FILTER_HISTORY_FILE_PATTERN = "filter_history_30hz*.csv"
DISPLAY_RATE_HZ = 30
TRAIL_SECONDS = 5.0
BODY_AXIS_LENGTH_METERS = 0.15
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")  # body x, y, z
IMU_COLOR = "black"
SPEAKER_COLORS = ("tab:orange", "tab:purple", "tab:cyan", "tab:olive", "tab:pink", "tab:brown")
SPEAKER_LABEL_FONT_SIZE = 12

# state column positions (after timestamp_ns, elapsed_time, state_part, speaker_id)
FIRST_STATE_COLUMN = 4
POSITION_COLUMNS = slice(FIRST_STATE_COLUMN, FIRST_STATE_COLUMN + 3)  # p or p_s
QUATERNION_COLUMNS = slice(FIRST_STATE_COLUMN + 6, FIRST_STATE_COLUMN + 10)  # q or q_s, [w, x, y, z]


def rotation_matrices_from_wxyz(quaternions_wxyz):
    """(N, 4) Hamilton [w, x, y, z] -> (N, 3, 3), scipy expects [x, y, z, w]"""
    return Rotation.from_quat(quaternions_wxyz[:, [1, 2, 3, 0]]).as_matrix()


def load_filter_history(csv_path):
    """
    returns time [s] (one entry per video frame), the imu track and {speaker id: track},
    a track is a dict with positions (N, 3) and rotations (N, 3, 3), frames in which a speaker
    does not exist or is only tentative are nan
    """
    data = pd.read_csv(csv_path)
    time = np.unique(data["elapsed_time"].to_numpy())
    frame_count = len(time)

    imu_rows = data[data["state_part"] == "imu"]
    imu_track = {
        "positions": imu_rows.iloc[:, POSITION_COLUMNS].to_numpy(dtype=float),
        "rotations": rotation_matrices_from_wxyz(imu_rows.iloc[:, QUATERNION_COLUMNS].to_numpy(dtype=float)),
    }

    speaker_rows = data[data["state_part"] == "speaker"]
    speaker_tracks = {}
    for speaker_id, rows in speaker_rows.groupby("speaker_id"):
        frames = np.searchsorted(time, rows["elapsed_time"].to_numpy())
        positions = np.full((frame_count, 3), np.nan)
        rotations = np.full((frame_count, 3, 3), np.nan)
        positions[frames] = rows.iloc[:, POSITION_COLUMNS].to_numpy(dtype=float)
        rotations[frames] = rotation_matrices_from_wxyz(rows.iloc[:, QUATERNION_COLUMNS].to_numpy(dtype=float))
        speaker_tracks[int(speaker_id)] = {"positions": positions, "rotations": rotations}
    return time, imu_track, speaker_tracks


def print_speaker_summary(time, speaker_tracks):
    frame_rate = (len(time) - 1) / (time[-1] - time[0])
    print(f"\n{len(time)} video frames, {time[-1] - time[0]:.1f} s at {frame_rate:.1f} Hz")
    print(f"{len(speaker_tracks)} confirmed speakers")
    for speaker_id, track in speaker_tracks.items():
        existing = ~np.isnan(track["positions"]).any(axis=1)
        first_frame, last_frame = np.flatnonzero(existing)[[0, -1]]
        print(
            f"  speaker {speaker_id:3d}: t = {time[first_frame]:6.2f} .. {time[last_frame]:6.2f} s, "
            f"{existing.sum()} frames"
        )
    print()


def animate_3d(time, imu_track, speaker_tracks, title):
    trail_frames = int(TRAIL_SECONDS * DISPLAY_RATE_HZ)

    figure = plt.figure(figsize=(10, 8))
    axes_3d = figure.add_axes([0.0, 0.12, 1.0, 0.85], projection="3d")
    all_positions = np.concatenate(
        [imu_track["positions"]] + [track["positions"] for track in speaker_tracks.values()]
    )
    lower, upper = np.nanmin(all_positions, axis=0), np.nanmax(all_positions, axis=0)
    margin = 0.2
    axes_3d.set_xlim(lower[0] - margin, upper[0] + margin)
    axes_3d.set_ylim(lower[1] - margin, upper[1] + margin)
    axes_3d.set_zlim(lower[2] - margin, upper[2] + margin)
    axes_3d.set_box_aspect(upper - lower + 2 * margin)
    axes_3d.set_xlabel("x [m]")
    axes_3d.set_ylabel("y [m]")
    axes_3d.set_zlabel("z up [m]")

    def make_artists(color, label):
        point = axes_3d.plot([], [], [], "o", color=color, markersize=7, label=label)[0]
        trail = axes_3d.plot([], [], [], "-", color=color, linewidth=1, alpha=0.5)[0]
        body_axes = [axes_3d.plot([], [], [], "-", color=axis_color, linewidth=2)[0] for axis_color in AXIS_COLORS]
        name_text = axes_3d.text(0, 0, 0, "", color=color, fontsize=SPEAKER_LABEL_FONT_SIZE, fontweight="bold")
        return point, trail, body_axes, name_text

    imu_artists = make_artists(IMU_COLOR, "IMU")
    speaker_artists = {
        speaker_id: make_artists(SPEAKER_COLORS[index % len(SPEAKER_COLORS)], None)
        for index, speaker_id in enumerate(speaker_tracks)
    }
    axes_3d.legend(loc="upper left", fontsize=8)
    title_text = axes_3d.set_title(title)

    slider_axes = figure.add_axes([0.15, 0.04, 0.6, 0.03])
    time_slider = Slider(slider_axes, "time [s]", time[0], time[-1], valinit=time[0])
    button_axes = figure.add_axes([0.8, 0.03, 0.1, 0.05])
    play_button = Button(button_axes, "pause")
    # playback follows the wall clock: if drawing is slower than DISPLAY_RATE_HZ, frames are skipped
    # instead of slowing the recording down
    state = {"playing": True, "playback_time": time[0], "last_wall_time": None, "updating_slider": False}

    def frame_at(playback_time):
        return min(int(np.searchsorted(time, playback_time)), len(time) - 1)

    def hide(artists):
        point, trail, body_axes, name_text = artists
        for line in [point, trail, *body_axes]:
            line.set_data_3d([], [], [])
        name_text.set_text("")

    def draw_track(track, artists, frame, label=""):
        point, trail, body_axes, name_text = artists
        position = track["positions"][frame]
        if np.isnan(position).any():  # speaker does not exist in this frame
            hide(artists)
            return
        trail_positions = track["positions"][max(0, frame - trail_frames) : frame + 1]
        trail.set_data_3d(trail_positions[:, 0], trail_positions[:, 1], trail_positions[:, 2])
        point.set_data_3d([position[0]], [position[1]], [position[2]])
        for column, line in enumerate(body_axes):
            tip = position + BODY_AXIS_LENGTH_METERS * track["rotations"][frame][:, column]
            line.set_data_3d([position[0], tip[0]], [position[1], tip[1]], [position[2], tip[2]])
        name_text.set_position_3d(position)
        name_text.set_text(f" {label}")

    def draw_frame(frame):
        draw_track(imu_track, imu_artists, frame, "IMU")
        visible_speakers = 0
        for speaker_id, track in speaker_tracks.items():
            draw_track(track, speaker_artists[speaker_id], frame, str(speaker_id))
            visible_speakers += not np.isnan(track["positions"][frame]).any()
        title_text.set_text(f"{title}   t = {time[frame]:7.2f} s   speakers: {visible_speakers}")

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
    animation = FuncAnimation(figure, step, interval=1000 / DISPLAY_RATE_HZ, cache_frame_data=False)
    return figure, animation, (time_slider, play_button)


def main():
    recording_dirs = find_recording_dirs(INTERMEDIATE_TESTS_DIR, FILTER_HISTORY_FILE_PATTERN)
    recording_dir = prompt_recording_selection(recording_dirs)
    csv_files = sorted(recording_dir.glob(FILTER_HISTORY_FILE_PATTERN))
    csv_path = csv_files[0] if len(csv_files) == 1 else prompt_file_selection(csv_files)

    time, imu_track, speaker_tracks = load_filter_history(csv_path)
    print_speaker_summary(time, speaker_tracks)

    # keep references, otherwise animation and widgets get garbage collected
    _figure, _animation, _widgets = animate_3d(
        time, imu_track, speaker_tracks, f"{recording_dir.name} / {csv_path.name}"
    )
    plt.show()


if __name__ == "__main__":
    main()
