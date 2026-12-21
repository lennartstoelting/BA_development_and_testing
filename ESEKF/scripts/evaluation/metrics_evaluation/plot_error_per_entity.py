"""
Plots of evaluation/<global|local>/error_per_entity.csv (create_error_per_entity_table.py, run that first),
for every recording of one version (prompted), x axis always the time since the first frame.

    error_per_entity.html       all rigid bodies below each other, one shared time axis (plotly, zoomable)
    error_per_entity_RBn.png    one per rigid body (matplotlib, quick check), IMU (RB4) without the third column

Grid per rigid body as ENTITY_PLOT_GRID, colour by match_status: one line per match status over the whole time,
NaN where the row has another status, so the line breaks there (no connecting strokes between status changes),
small markers on top, so single frames between two gaps stay visible. The ±180° wraps stay connected
(several jumps back and forth show up as a thick vertical band). y axes autoscaled (to see the drift).
Title: version · frame of reference · recording · length of the recording.
"""

from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")  # only files, no window (also in the parallel processes)
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.find_and_read_filter_runs_of_version import filter_runs
from modules.filter_runtime.recording_selection import (
    prompt_existing_version,
)

ERROR_PER_ENTITY_FILE_NAME = "error_per_entity.csv"
ERROR_PER_ENTITY_PLOT_NAME = "error_per_entity"  # + .html / + _RBn.png

# subplot grid of one rigid body, column of error_per_entity.csv, None: empty subplot
# (RB4: third column NaN, stays empty, so every grid looks the same)
ENTITY_PLOT_GRID = [
    ["x_error [m]", "pitch_error [deg]", "elevation_error [deg]"],
    ["y_error [m]", "roll_error [deg]", None],
    ["z_error [m]", "yaw_error [deg]", "azimuth_error [deg]"],
    ["euclid_distance_error [m]", "angle_error [deg]", None],
]
GRID_ROWS = len(ENTITY_PLOT_GRID)
GRID_COLUMNS = len(ENTITY_PLOT_GRID[0])
IMU_GT_ID = "RB4"  # no azimuth / elevation (direction from the IMU to itself), third column left out

# match_status -> colour and legend name, used by plotly and matplotlib
MATCH_STATUS_STYLES = {
    "matched": {"color": "#1f77b4", "name": "matched"},
    "unmatched": {"color": "lightgrey", "name": "unmatched (nearest speaker)"},
    "gt_not_tracked": {"color": "red", "name": "gt not tracked (at 0)"},
}
PLOTLY_LINE_WIDTH = 1  # [px]
PLOTLY_MARKER_SIZE = 2  # diameter [px]
MATPLOTLIB_LINE_WIDTH = 0.8  # [pt]
MATPLOTLIB_MARKER_SIZE = 1.5  # diameter [pt]

TIME_AXIS_TITLE = "time since first frame [s]"
PLOTLY_HEIGHT_PER_GRID_ROW = 220  # [px]
PLOTLY_SEPARATOR_ROW_HEIGHT = 0.5  # empty row above every rigid body (heading, line), relative to a plot row
MATPLOTLIB_WIDTH_PER_GRID_COLUMN = 16 / 3  # [inch]
MATPLOTLIB_HEIGHT = 10  # [inch], one rigid body
MATPLOTLIB_DPI = 100


def axis_title(column):
    """column of error_per_entity.csv -> axis title, e.g. "x_error [m]" -> "x error [m]" """
    return column.replace("_", " ")


def entity_plot_grid(gt_id):
    """ENTITY_PLOT_GRID, for the IMU without the third column (azimuth, elevation)"""
    if gt_id == IMU_GT_ID:
        return [row_columns[:2] for row_columns in ENTITY_PLOT_GRID]
    return ENTITY_PLOT_GRID


def lowest_plot_rows(grid):
    """grid column -> index of the lowest grid row with a plot (gets the time axis labels)"""
    return {
        grid_column: max(
            grid_row for grid_row, row_columns in enumerate(grid) if row_columns[grid_column] is not None
        )
        for grid_column in range(len(grid[0]))
    }


# ---------------------------------------------------------------------------
# data of one subplot
# ---------------------------------------------------------------------------


def lines_per_match_status(entity_table, column):
    """
    {match_status: (time [s], value)} of one rigid body and one error column, each over the whole time,
    value NaN where the row has another match status (the line breaks there), gt_not_tracked at 0,
    of every run of NaN only the first one is kept (enough for the break, keeps the html small)
    """
    time = entity_table["time [s]"]
    lines = {}
    for match_status in MATCH_STATUS_STYLES:
        has_status = entity_table["match_status"] == match_status
        values = 0.0 if match_status == "gt_not_tracked" else entity_table[column]
        values = pd.Series(values, index=entity_table.index).where(has_status)
        keep = values.notna() | values.shift().notna()
        lines[match_status] = (time[keep], values[keep])
    return lines


def plot_title(version_name, frame_of_reference, recording_name, table):
    length_seconds = table["time [s]"].max()
    minutes, seconds = divmod(int(round(length_seconds)), 60)
    return f"{version_name} · {frame_of_reference} · {recording_name} · {minutes}:{seconds:02d} min"


# ---------------------------------------------------------------------------
# html (plotly): all rigid bodies in one file
# ---------------------------------------------------------------------------


def plot_html(table, gt_ids, title, plot_file):
    """
    one self-contained html file (plotly included, works offline): drag to zoom, double click to reset,
    all subplots share the time axis, click on a legend entry hides that match status in every subplot,
    Scattergl (WebGL), as SVG ~40 subplots with ~9000 points each get slow

    above every rigid body an empty separator row with its name and a line across,
    time axis labels at the lowest plot of every column of every rigid body,
    empty grid cells (and the third column of the IMU) hidden
    """
    rows_per_entity = 1 + GRID_ROWS  # separator row + grid
    figure = make_subplots(
        rows=len(gt_ids) * rows_per_entity,
        cols=GRID_COLUMNS,
        shared_xaxes=True,
        vertical_spacing=0.3 / (len(gt_ids) * rows_per_entity),
        horizontal_spacing=0.06,
        row_heights=([PLOTLY_SEPARATOR_ROW_HEIGHT] + [1] * GRID_ROWS) * len(gt_ids),
    )
    legend_shown = set()
    for entity_index, gt_id in enumerate(gt_ids):
        entity_table = table[table["gt_id"] == gt_id]
        grid = entity_plot_grid(gt_id)
        separator_row = entity_index * rows_per_entity + 1

        # separator: hidden axes, rigid body name, line across (not above the first one)
        for col in range(1, GRID_COLUMNS + 1):
            figure.update_xaxes(visible=False, row=separator_row, col=col)
            figure.update_yaxes(visible=False, row=separator_row, col=col)
        separator_bottom, separator_top = figure.get_subplot(separator_row, 1).yaxis.domain
        figure.add_annotation(
            text=f"<b>{gt_id}</b>",
            x=0,
            y=separator_bottom,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="bottom",
            showarrow=False,
            font={"size": 20},
        )
        if entity_index > 0:
            figure.add_shape(
                type="line",
                x0=0,
                x1=1,
                y0=separator_top,
                y1=separator_top,
                xref="paper",
                yref="paper",
                line={"width": 2, "color": "black"},
            )

        lowest_rows = lowest_plot_rows(grid)
        for grid_row in range(GRID_ROWS):
            for grid_column in range(GRID_COLUMNS):
                row, col = separator_row + grid_row + 1, grid_column + 1
                column = grid[grid_row][grid_column] if grid_column < len(grid[grid_row]) else None
                if column is None:
                    figure.update_xaxes(visible=False, row=row, col=col)
                    figure.update_yaxes(visible=False, row=row, col=col)
                    continue
                for match_status, (time, values) in lines_per_match_status(entity_table, column).items():
                    has_values = bool(values.notna().any())
                    style = MATCH_STATUS_STYLES[match_status]
                    figure.add_trace(
                        go.Scattergl(
                            x=time,
                            y=values,
                            mode="lines+markers",
                            line={"width": PLOTLY_LINE_WIDTH, "color": style["color"]},
                            marker={"size": PLOTLY_MARKER_SIZE, "color": style["color"]},
                            connectgaps=False,
                            name=style["name"],
                            legendgroup=match_status,
                            showlegend=match_status not in legend_shown and has_values,
                        ),
                        row=row,
                        col=col,
                    )
                    if has_values:
                        legend_shown.add(match_status)
                figure.update_yaxes(title_text=axis_title(column), row=row, col=col)
                if grid_row == lowest_rows[grid_column]:
                    figure.update_xaxes(
                        showticklabels=True, title_text=TIME_AXIS_TITLE, row=row, col=col
                    )
    figure.update_xaxes(matches="x")  # zooming in one subplot zooms all
    figure.update_layout(
        title=title,
        height=PLOTLY_HEIGHT_PER_GRID_ROW * len(gt_ids) * (GRID_ROWS + PLOTLY_SEPARATOR_ROW_HEIGHT),
        legend={
            "orientation": "h",
            "x": 1.0,
            "xanchor": "right",
            "y": 1.0,
            "yanchor": "bottom",
            "itemsizing": "constant",  # legend symbols bigger than the thin lines
        },
    )
    figure.write_html(plot_file, include_plotlyjs=True)


# ---------------------------------------------------------------------------
# png (matplotlib): one file per rigid body
# ---------------------------------------------------------------------------


def plot_png(entity_table, gt_id, title, plot_file):
    """one rigid body, its grid as entity_plot_grid (IMU: two columns), empty grid cells hidden"""
    grid = entity_plot_grid(gt_id)
    grid_columns = len(grid[0])
    figure, axes = plt.subplots(
        GRID_ROWS,
        grid_columns,
        figsize=(MATPLOTLIB_WIDTH_PER_GRID_COLUMN * grid_columns, MATPLOTLIB_HEIGHT),
        sharex=True,
        squeeze=False,
    )
    lowest_rows = lowest_plot_rows(grid)
    for grid_row, row_columns in enumerate(grid):
        for grid_column, column in enumerate(row_columns):
            axis = axes[grid_row, grid_column]
            if column is None:
                axis.set_visible(False)
                continue
            for match_status, (time, values) in lines_per_match_status(entity_table, column).items():
                style = MATCH_STATUS_STYLES[match_status]
                axis.plot(
                    time,
                    values,
                    linewidth=MATPLOTLIB_LINE_WIDTH,
                    marker=".",
                    markersize=MATPLOTLIB_MARKER_SIZE,
                    color=style["color"],
                    label=style["name"],
                )
            axis.set_ylabel(axis_title(column))
            axis.grid(True, linewidth=0.3)
            # time axis title and tick labels at the lowest plot of every column
            if grid_row == lowest_rows[grid_column]:
                axis.set_xlabel(TIME_AXIS_TITLE)
                axis.xaxis.set_tick_params(labelbottom=True)
    handles = [
        plt.Line2D([], [], linewidth=2, color=style["color"], label=style["name"])
        for style in MATCH_STATUS_STYLES.values()
    ]
    # title in the first line, legend in the second (the IMU figure is too narrow for both in one line)
    figure.suptitle(title, x=0.01, ha="left")
    figure.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(1, 0.96), ncol=len(handles), frameon=False
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(plot_file, dpi=MATPLOTLIB_DPI)
    plt.close(figure)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def plot_error_per_entity(version_name, recording_dir, frame_of_reference):
    """one recording, one frame of reference, :return: summary line for the console"""
    evaluation_dir = recording_dir / EVALUATION_DIR_NAME / frame_of_reference
    error_file = evaluation_dir / ERROR_PER_ENTITY_FILE_NAME
    if not error_file.is_file():
        return (
            f"{recording_dir.name} {frame_of_reference}: no {ERROR_PER_ENTITY_FILE_NAME}, "
            "run create_error_per_entity_table.py first"
        )
    table = pd.read_csv(error_file)
    table["time [s]"] = (table["timestamp_ns"] - table["timestamp_ns"].min()) / 1e9
    # the IMU first (it is special), then the speakers counting up
    gt_ids = sorted(table["gt_id"].unique(), key=lambda gt_id: (gt_id != IMU_GT_ID, gt_id))
    title = plot_title(version_name, frame_of_reference, recording_dir.name, table)

    plot_html(table, gt_ids, title, evaluation_dir / f"{ERROR_PER_ENTITY_PLOT_NAME}.html")
    for gt_id in gt_ids:
        plot_png(
            table[table["gt_id"] == gt_id],
            gt_id,
            f"{title} · {gt_id}",
            evaluation_dir / f"{ERROR_PER_ENTITY_PLOT_NAME}_{gt_id}.png",
        )
    return f"{recording_dir.name} {frame_of_reference}: plots written"


def plot_error_per_entity_of_version(version_dir):
    """every recording of version_dir, global and local, one process each, no prompts"""
    # one process per recording and frame of reference
    jobs = [
        (version_dir.name, recording_dir, frame_of_reference)
        for recording_dir in filter_runs(version_dir)
        for frame_of_reference in PRED_AND_GT_FILES
    ]
    with ProcessPoolExecutor(max_workers=len(jobs)) as executor:
        running_jobs = [executor.submit(plot_error_per_entity, *job) for job in jobs]
        # same order as jobs, waits until every process is finished
        for running in running_jobs:
            print(running.result())


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    plot_error_per_entity_of_version(version_dir)


if __name__ == "__main__":
    main()
