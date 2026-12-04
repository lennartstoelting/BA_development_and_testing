"""
3D viewer for the OptiTrack ground truth (Motive CSV export, format 1.25) of one recording:
every rigid body as a point plus its three body axes, with a trail, a time slider and play/pause.
A short gap summary per rigid body is printed to the terminal.

Only the "Rigid Body" columns (quaternion + position) are read, the marker columns are skipped.
The CSV is only read, never written.

Coordinate frames
    Motive (Y-up):   x, y = up, z            (millimeters)
    ours   (Z-up):   x = right, y = forward, z = up   (meters)

    p_ours = C p_motive / 1000,   R_ours = C R_motive C^T
    C = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]   (rotation of +90 deg about x, det = +1)
    -> Motive -z becomes our forward direction (depends on the ground plane set at calibration)
"""

import csv
import sys
import time as wall_clock
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # ESEKF/
from esekf_config import RECORDINGS_DIR
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_file_selection,
    prompt_recording_selection,
)

OPTITRACK_FILE_PATTERN = "OptiTrack*.csv"
HEADER_ROW_COUNT = 8  # metadata, empty, Type, Name, ID, Parent, Rotation/Position, X/Y/Z/W
DISPLAY_RATE_HZ = 30  # animation runs on every n-th frame (120 Hz -> 30 Hz)
TRAIL_SECONDS = 5.0
BODY_AXIS_LENGTH_METERS = 0.15
MOTIVE_TO_OURS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")  # body x, y, z
BODY_COLORS = ("tab:orange", "tab:purple", "tab:cyan", "tab:olive")


def read_header(csv_path):
    with open(csv_path, newline="") as file:
        reader = csv.reader(file)
        header_rows = [next(reader) for _ in range(HEADER_ROW_COUNT)]
    metadata_row = header_rows[0]
    metadata = dict(zip(metadata_row[0::2], metadata_row[1::2]))
    return metadata, header_rows


def load_rigid_bodies(csv_path):
    """
    returns time [s] and {body name: (positions (N, 3) in m, rotation matrices (N, 3, 3))},
    both already in our frame, frames where Motive lost the body are NaN
    """
    metadata, header_rows = read_header(csv_path)
    if metadata.get("Length Units") != "Millimeters" or metadata.get("Rotation Type") != "Quaternion":
        raise ValueError(f"unexpected export settings: {metadata}")
    types, names, kinds, axes = header_rows[2], header_rows[3], header_rows[6], header_rows[7]

    columns_per_body = {}
    for column, (column_type, name, kind, axis) in enumerate(zip(types, names, kinds, axes)):
        if column_type == "Rigid Body":
            columns_per_body.setdefault(name, {})[f"{kind} {axis}"] = column
    wanted_columns = [1] + [column for body in columns_per_body.values() for column in body.values()]

    print(f"reading {len(wanted_columns) - 1} rigid body columns of {len(types)} ...")
    data = pd.read_csv(
        csv_path, skiprows=HEADER_ROW_COUNT, header=None, usecols=wanted_columns, low_memory=False
    )
    time = data[1].to_numpy(dtype=float)

    bodies = {}
    for name, columns in columns_per_body.items():
        quaternions_xyzw = data[[columns[f"Rotation {axis}"] for axis in "XYZW"]].to_numpy(dtype=float)
        positions_motive = data[[columns[f"Position {axis}"] for axis in "XYZ"]].to_numpy(dtype=float)
        positions = positions_motive @ MOTIVE_TO_OURS.T / 1000.0

        valid = ~np.isnan(quaternions_xyzw).any(axis=1)
        rotations = np.full((len(time), 3, 3), np.nan)
        rotations_motive = Rotation.from_quat(quaternions_xyzw[valid]).as_matrix()
        rotations[valid] = MOTIVE_TO_OURS @ rotations_motive @ MOTIVE_TO_OURS.T
        bodies[name] = (positions, rotations)
    return metadata, time, bodies


def print_quality_summary(metadata, time, bodies):
    frame_rate = float(metadata["Export Frame Rate"])
    print(f"\n{metadata['Take Name']}: {len(time)} frames, {time[-1]:.1f} s at {frame_rate:.0f} Hz")
    for name, (positions, _) in bodies.items():
        missing = np.isnan(positions).any(axis=1)
        changes = np.diff(np.r_[0, missing.astype(int), 0])
        gap_lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
        longest_gap = gap_lengths.max() / frame_rate if len(gap_lengths) else 0.0
        print(
            f"  {name}: missing {missing.sum()} frames ({missing.mean() * 100:.2f} %), "
            f"{len(gap_lengths)} gaps, longest {longest_gap:.2f} s"
        )
    print()


def animate_3d(time, bodies, title, frame_rate):
    frame_step = max(1, round(frame_rate / DISPLAY_RATE_HZ))
    trail_frames = int(TRAIL_SECONDS * frame_rate)

    figure = plt.figure(figsize=(10, 8))
    axes_3d = figure.add_axes([0.0, 0.12, 1.0, 0.85], projection="3d")
    all_positions = np.concatenate([positions for positions, _ in bodies.values()])
    lower, upper = np.nanmin(all_positions, axis=0), np.nanmax(all_positions, axis=0)
    margin = 0.2
    axes_3d.set_xlim(lower[0] - margin, upper[0] + margin)
    axes_3d.set_ylim(lower[1] - margin, upper[1] + margin)
    axes_3d.set_zlim(min(0.0, lower[2]) - margin, upper[2] + margin)
    axes_3d.set_box_aspect(upper - np.r_[lower[:2], min(0.0, lower[2])] + 2 * margin)
    axes_3d.set_xlabel("x right [m]")
    axes_3d.set_ylabel("y forward [m]")
    axes_3d.set_zlabel("z up [m]")

    artists = {}
    for color, name in zip(BODY_COLORS, bodies):
        point = axes_3d.plot([], [], [], "o", color=color, markersize=7, label=name)[0]
        trail = axes_3d.plot([], [], [], "-", color=color, linewidth=1, alpha=0.5)[0]
        body_axes = [axes_3d.plot([], [], [], "-", color=axis_color, linewidth=2)[0] for axis_color in AXIS_COLORS]
        artists[name] = (point, trail, body_axes)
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

    def draw_frame(frame):
        trail_start = max(0, frame - trail_frames)
        for name, (positions, rotations) in bodies.items():
            point, trail, body_axes = artists[name]
            position = positions[frame]
            trail_positions = positions[trail_start : frame + 1 : frame_step]
            trail.set_data_3d(trail_positions[:, 0], trail_positions[:, 1], trail_positions[:, 2])
            if np.isnan(position).any():  # body lost in this frame
                point.set_data_3d([], [], [])
                for line in body_axes:
                    line.set_data_3d([], [], [])
                continue
            point.set_data_3d([position[0]], [position[1]], [position[2]])
            for column, line in enumerate(body_axes):
                tip = position + BODY_AXIS_LENGTH_METERS * rotations[frame][:, column]
                line.set_data_3d([position[0], tip[0]], [position[1], tip[1]], [position[2], tip[2]])
        title_text.set_text(f"{title}   t = {time[frame]:7.2f} s")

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
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, OPTITRACK_FILE_PATTERN)
    recording_dir = prompt_recording_selection(recording_dirs)
    csv_files = sorted(recording_dir.glob(OPTITRACK_FILE_PATTERN))
    csv_path = csv_files[0] if len(csv_files) == 1 else prompt_file_selection(csv_files)

    metadata, time, bodies = load_rigid_bodies(csv_path)
    print_quality_summary(metadata, time, bodies)

    # keep references, otherwise animation and widgets get garbage collected
    _figure, _animation, _widgets = animate_3d(
        time, bodies, recording_dir.name, float(metadata["Export Frame Rate"])
    )
    plt.show()


if __name__ == "__main__":
    main()
