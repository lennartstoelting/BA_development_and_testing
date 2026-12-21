"""
HOTA plots of one version (prompted), as in Luiten et al. 2021, Fig. 14 (all values between 0 and 1):

    <recording>/evaluation/<global|local>/hota_over_alpha.html + .png
        HOTA, DetA, AssA, LocA over the localisation threshold α, from hota_per_alpha.csv
        (create_hota_per_alpha_table.py), LocA left out for an α without TP (trackeval sets it to 1 there)
    <version>/deta_vs_assa.html + .png
        one point per recording and frame of reference (mean over α, from hota.csv,
        create_hota_table.py), colour by frame of reference, grey level sets of HOTA = sqrt(DetA AssA)

html: plotly (zoomable), png: matplotlib (quick check), as plot_error_per_entity.py.
"""

import matplotlib

matplotlib.use("Agg")  # only files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from esekf_config import (
    EVALUATION_DIR_NAME,
    PRED_AND_GT_FILES,
    VERSION_RESULTS_DIR,
)
from modules.evaluation.find_and_read_filter_runs_of_version import filter_runs
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    prompt_existing_version,
)

HOTA_PER_ALPHA_FILE_NAME = "hota_per_alpha.csv"
HOTA_FILE_NAME = "hota.csv"
HOTA_OVER_ALPHA_PLOT_NAME = "hota_over_alpha"  # + .html / .png
DETA_VS_ASSA_PLOT_NAME = "deta_vs_assa"  # + .html / .png
ALL_RECORDINGS = "all recordings"

# lines of the α plot, field -> colour
OVER_ALPHA_FIELDS = {
    "HOTA": "black",
    "DetA": "#1f77b4",
    "AssA": "#d62728",
    "LocA": "#2ca02c",
}
# colour of the points of the DetA vs AssA plot per frame of reference
FRAME_OF_REFERENCE_COLORS = {"global": "#1f77b4", "local": "#ff7f0e"}
HOTA_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # grey level sets
LEVEL_SET_COLOR = "lightgrey"
MATPLOTLIB_FIGURE_SIZE = (7, 6)  # [inch]
MATPLOTLIB_DPI = 100
PLOTLY_SIZE = 700  # [px], width and height


def scene_name(recording_name):
    """ "2026-11-24-12-08-11_Infostand" -> "Infostand" """
    return recording_name.rsplit("_", 1)[-1]


# ---------------------------------------------------------------------------
# HOTA over α (one recording, one frame of reference)
# ---------------------------------------------------------------------------


def over_alpha_lines(per_alpha):
    """{field: values over α}, LocA NaN for an α without TP"""
    lines = {field: per_alpha[field].to_numpy(dtype=float) for field in OVER_ALPHA_FIELDS}
    lines["LocA"] = np.where(per_alpha["HOTA_TP"] > 0, lines["LocA"], np.nan)
    return lines


def plot_hota_over_alpha(per_alpha, title, plot_file_without_suffix):
    alpha = per_alpha["alpha"].to_numpy(dtype=float)
    lines = over_alpha_lines(per_alpha)

    figure = go.Figure()
    for field, color in OVER_ALPHA_FIELDS.items():
        figure.add_trace(
            go.Scatter(
                x=alpha, y=lines[field], mode="lines+markers", name=field, line={"color": color}
            )
        )
    figure.update_xaxes(title_text="α", range=[0, 1])
    figure.update_yaxes(title_text="HOTA", range=[0, 1])
    figure.update_layout(title=title, width=PLOTLY_SIZE, height=PLOTLY_SIZE)
    figure.write_html(plot_file_without_suffix.with_suffix(".html"), include_plotlyjs=True)

    figure, axis = plt.subplots(figsize=MATPLOTLIB_FIGURE_SIZE)
    for field, color in OVER_ALPHA_FIELDS.items():
        axis.plot(alpha, lines[field], marker=".", color=color, label=field)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("α")
    axis.set_ylabel("HOTA")
    axis.grid(True, linewidth=0.3)
    axis.legend()
    axis.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(plot_file_without_suffix.with_suffix(".png"), dpi=MATPLOTLIB_DPI)
    plt.close(figure)


# ---------------------------------------------------------------------------
# DetA vs AssA (all recordings and frames of reference of the version)
# ---------------------------------------------------------------------------


def hota_level_set(hota):
    """DetA, AssA of the curve HOTA = sqrt(DetA AssA) = const, inside the unit square"""
    deta = np.linspace(hota**2, 1, 200)
    return deta, hota**2 / deta


def plot_deta_vs_assa(hota_table, title, plot_file_without_suffix):
    points = hota_table[hota_table["recording"] != ALL_RECORDINGS]

    figure = go.Figure()
    for hota in HOTA_LEVELS:
        deta, assa = hota_level_set(hota)
        figure.add_trace(
            go.Scatter(
                x=deta,
                y=assa,
                mode="lines",
                line={"color": LEVEL_SET_COLOR, "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_annotation(
            x=1,
            y=hota**2,
            text=f"{hota:.1f}",
            showarrow=False,
            xanchor="left",
            font={"color": "grey"},
        )
    for frame_of_reference, color in FRAME_OF_REFERENCE_COLORS.items():
        frame_points = points[points["frame_of_reference"] == frame_of_reference]
        figure.add_trace(
            go.Scatter(
                x=frame_points["DetA"],
                y=frame_points["AssA"],
                mode="markers+text",
                marker={"color": color, "size": 10},
                text=[scene_name(recording) for recording in frame_points["recording"]],
                textposition="top center",
                name=frame_of_reference,
                customdata=frame_points["HOTA"],
                hovertemplate="DetA %{x:.3f}<br>AssA %{y:.3f}<br>HOTA %{customdata:.3f}",
            )
        )
    figure.update_xaxes(title_text="DetA", range=[0, 1])
    figure.update_yaxes(title_text="AssA", range=[0, 1], scaleanchor="x")
    figure.update_layout(title=title, width=PLOTLY_SIZE, height=PLOTLY_SIZE)
    figure.write_html(plot_file_without_suffix.with_suffix(".html"), include_plotlyjs=True)

    figure, axis = plt.subplots(figsize=MATPLOTLIB_FIGURE_SIZE)
    for hota in HOTA_LEVELS:
        deta, assa = hota_level_set(hota)
        axis.plot(deta, assa, color=LEVEL_SET_COLOR, linewidth=0.8)
        axis.text(1.01, hota**2, f"{hota:.1f}", color="grey", fontsize=8, va="center")
    for frame_of_reference, color in FRAME_OF_REFERENCE_COLORS.items():
        frame_points = points[points["frame_of_reference"] == frame_of_reference]
        axis.scatter(
            frame_points["DetA"], frame_points["AssA"], color=color, label=frame_of_reference
        )
        for _, point in frame_points.iterrows():
            axis.annotate(
                scene_name(point["recording"]),
                (point["DetA"], point["AssA"]),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=8,
            )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.set_xlabel("DetA")
    axis.set_ylabel("AssA")
    axis.grid(True, linewidth=0.3)
    axis.legend(loc="upper left")
    axis.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(plot_file_without_suffix.with_suffix(".png"), dpi=MATPLOTLIB_DPI)
    plt.close(figure)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def plot_hota_over_alpha_of_recording(version_name, recording_dir, frame_of_reference):
    """one recording, one frame of reference, no prompts"""
    evaluation_dir = recording_dir / EVALUATION_DIR_NAME / frame_of_reference
    hota_file = evaluation_dir / HOTA_PER_ALPHA_FILE_NAME
    if not hota_file.is_file():
        print(
            f"{recording_dir.name} {frame_of_reference}: no {HOTA_PER_ALPHA_FILE_NAME}, "
            "run create_hota_per_alpha_table.py first"
        )
        return
    plot_hota_over_alpha(
        pd.read_csv(hota_file),
        f"{version_name} · {frame_of_reference} · {recording_dir.name} · HOTA over α",
        evaluation_dir / HOTA_OVER_ALPHA_PLOT_NAME,
    )


def plot_deta_vs_assa_of_version(version_dir):
    """the one plot of all recordings of version_dir, from hota.csv, no prompts"""
    hota_file = version_dir / HOTA_FILE_NAME
    if not hota_file.is_file():
        print(f"no {HOTA_FILE_NAME}, run create_hota_table.py first")
        return
    plot_deta_vs_assa(
        pd.read_csv(hota_file),
        f"{version_dir.name} · DetA vs AssA (mean over α)",
        version_dir / DETA_VS_ASSA_PLOT_NAME,
    )


def plot_hota_of_version(version_dir):
    """every plot of version_dir, no prompts"""
    for recording_dir in filter_runs(version_dir):
        for frame_of_reference in PRED_AND_GT_FILES:
            plot_hota_over_alpha_of_recording(version_dir.name, recording_dir, frame_of_reference)
    plot_deta_vs_assa_of_version(version_dir)
    print(CONSOLE_DIVIDER)


def main():
    version_dir = prompt_existing_version(VERSION_RESULTS_DIR)
    plot_hota_of_version(version_dir)


if __name__ == "__main__":
    main()
