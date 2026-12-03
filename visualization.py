"""Plotly charts for NEURONEX occupancy analytics.

Pass measured tables from the database layer to `charts_from_history`.
Demo figures are built only by `demo_figures` and are tagged in the chart
title and in `figure.layout.meta["data_source"]`.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

DEMO_SOURCE = "demo"
MEASURED_SOURCE = "measured"

OCCUPANCY_COLOR = "#4CC9F0"
ENTRY_COLOR = "#3DDC97"
EXIT_COLOR = "#F07167"
HOUR_COLOR = "#7AA2F7"
CAMERA_COLOR = "#C7A4FF"


def demo_occupancy_frame() -> pd.DataFrame:
    """Return a fictional one-day occupancy curve for chart previews."""
    profile = [4, 6, 9, 12, 15, 18, 22, 25, 28, 26, 24, 20, 18, 21, 24, 27, 30, 22, 16, 12, 8]
    rows = []
    for index, occupancy in enumerate(profile):
        minutes = 8 * 60 + index * 30
        hour, minute = divmod(minutes, 60)
        rows.append(
            {
                "timestamp": f"2026-04-01 {hour:02d}:{minute:02d}",
                "occupancy": occupancy,
                "data_source": DEMO_SOURCE,
            }
        )
    return pd.DataFrame(rows)


def demo_entry_exit_frame() -> pd.DataFrame:
    """Return fictional hourly entries and exits for the same preview day."""
    rows = [
        ("08:00", 22, 3),
        ("09:00", 31, 6),
        ("10:00", 18, 9),
        ("11:00", 14, 11),
        ("12:00", 16, 20),
        ("13:00", 19, 12),
        ("14:00", 11, 10),
        ("15:00", 9, 14),
        ("16:00", 8, 18),
        ("17:00", 5, 24),
        ("18:00", 2, 17),
    ]
    return pd.DataFrame(
        {
            "period": [row[0] for row in rows],
            "entries": [row[1] for row in rows],
            "exits": [row[2] for row in rows],
            "data_source": DEMO_SOURCE,
        }
    )


def demo_hourly_frame() -> pd.DataFrame:
    """Average the demo curve inside each clock hour."""
    data = demo_occupancy_frame()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["hour"] = data["timestamp"].dt.strftime("%H:00")
    grouped = data.groupby("hour", as_index=False)["occupancy"].mean().round(1)
    grouped["data_source"] = DEMO_SOURCE
    return grouped


def demo_camera_frame() -> pd.DataFrame:
    """Return a fictional occupancy split across four campus cameras."""
    return pd.DataFrame(
        {
            "camera_name": ["Main Gate", "Library", "Cafeteria", "Lab Block"],
            "occupancy": [12, 18, 9, 6],
            "data_source": DEMO_SOURCE,
        }
    )


def _apply_layout(
    figure: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    demo: bool,
) -> go.Figure:
    figure.update_layout(
        title=dict(text=title, x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#141A24",
        font=dict(color="#E8EEF6", size=13),
        margin=dict(l=52, r=24, t=68, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, gridcolor="#2A3548", zeroline=False),
        yaxis=dict(title=y_title, gridcolor="#2A3548", zeroline=False, rangemode="tozero"),
        meta={"data_source": DEMO_SOURCE if demo else MEASURED_SOURCE},
    )
    return figure


def occupancy_over_time(frame: pd.DataFrame, *, demo: bool = False) -> go.Figure:
    """Line chart of people present across timestamps."""
    required = ["timestamp", "occupancy"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Occupancy chart is missing columns: {', '.join(missing)}")

    data = frame.loc[:, required].copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["occupancy"] = pd.to_numeric(data["occupancy"], errors="coerce")
    data = data.dropna(subset=["occupancy"])
    camera_column = "camera_id" if "camera_id" in frame.columns else None
    if camera_column:
        data[camera_column] = frame[camera_column]
        if "camera_name" in frame.columns:
            data["camera_name"] = frame["camera_name"]
        keys = ["timestamp", camera_column]
        data = data.sort_values("timestamp").groupby(keys, as_index=False).tail(1)
    else:
        data = (
            data.groupby("timestamp", as_index=False)["occupancy"]
            .last()
            .sort_values("timestamp")
        )
    title = "Occupancy over time"
    if demo:
        title = "Occupancy over time (DEMO DATA)"

    figure = go.Figure()
    if camera_column:
        for camera_id, camera_rows in data.groupby(camera_column, sort=True):
            camera_name = (
                camera_rows["camera_name"].dropna().iloc[-1]
                if "camera_name" in camera_rows
                and not camera_rows["camera_name"].dropna().empty
                else camera_id
            )
            figure.add_trace(
                go.Scatter(
                    x=camera_rows["timestamp"],
                    y=camera_rows["occupancy"],
                    mode="lines+markers",
                    name=f"{camera_name} · {camera_id}",
                    line=dict(width=2),
                    marker=dict(size=6),
                )
            )
    else:
        figure.add_trace(
            go.Scatter(
                x=data["timestamp"],
                y=data["occupancy"],
                mode="lines+markers",
                name="People present",
                line=dict(color=OCCUPANCY_COLOR, width=2),
                marker=dict(size=6),
            )
        )
    return _apply_layout(figure, title, "Time", "Per-camera occupancy", demo)


def entry_exit_chart(frame: pd.DataFrame, *, demo: bool = False) -> go.Figure:
    """Grouped bars comparing entries with exits."""
    required = ["period", "entries", "exits"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Entry and exit chart is missing columns: {', '.join(missing)}")

    title = "Entries and exits"
    if demo:
        title = "Entries and exits (DEMO DATA)"

    figure = go.Figure()
    figure.add_trace(
        go.Bar(name="Entries", x=frame["period"], y=frame["entries"], marker_color=ENTRY_COLOR)
    )
    figure.add_trace(
        go.Bar(name="Exits", x=frame["period"], y=frame["exits"], marker_color=EXIT_COLOR)
    )
    figure.update_layout(barmode="group")
    return _apply_layout(figure, title, "Period", "Observed crossings", demo)


def hourly_occupancy_chart(frame: pd.DataFrame, *, demo: bool = False) -> go.Figure:
    """Bar chart of occupancy by hour label."""
    required = ["hour", "occupancy"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Hourly chart is missing columns: {', '.join(missing)}")

    title = "Hourly occupancy"
    if demo:
        title = "Hourly occupancy (DEMO DATA)"

    figure = go.Figure()
    if "camera_id" in frame.columns:
        for camera_id, camera_rows in frame.groupby("camera_id", sort=True):
            figure.add_trace(
                go.Bar(
                    name=str(camera_id),
                    x=camera_rows["hour"],
                    y=camera_rows["occupancy"],
                )
            )
    else:
        figure.add_trace(
            go.Bar(
                name="Occupancy",
                x=frame["hour"],
                y=frame["occupancy"],
                marker_color=HOUR_COLOR,
            )
        )
    if len(figure.data) > 1:
        figure.update_layout(barmode="group")
    return _apply_layout(figure, title, "Hour", "Number of people", demo)


def camera_occupancy_chart(frame: pd.DataFrame, *, demo: bool = False) -> go.Figure:
    """Bar chart of occupancy by camera name."""
    required = ["camera_name", "occupancy"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Camera chart is missing columns: {', '.join(missing)}")

    title = "Camera-wise occupancy"
    if demo:
        title = "Camera-wise occupancy (DEMO DATA)"

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            name="Occupancy",
            x=frame["camera_name"],
            y=frame["occupancy"],
            marker_color=CAMERA_COLOR,
        )
    )
    return _apply_layout(figure, title, "Camera", "Number of people", demo)


def _prepare_measured_history(history: pd.DataFrame) -> pd.DataFrame:
    if history is None or history.empty:
        raise ValueError("There are no measured occupancy rows to chart.")
    if "data_source" in history.columns and (history["data_source"] == DEMO_SOURCE).any():
        raise ValueError("Demo rows cannot be plotted as measured campus data.")
    if "timestamp" not in history.columns or "occupancy" not in history.columns:
        raise ValueError("Measured history needs timestamp and occupancy columns.")

    data = history.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["occupancy"] = pd.to_numeric(data["occupancy"], errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Measured history has an invalid timestamp.")
    if "occupancy_status" not in data.columns:
        data["occupancy_status"] = data["occupancy"].map(
            lambda value: (
                "unknown"
                if pd.isna(value)
                else "inconsistent"
                if value < 0
                else "valid"
            )
        )
    return data


def charts_from_history(history: pd.DataFrame) -> dict[str, go.Figure]:
    """Build the analytics charts from a measured history table.

    Required columns: timestamp, occupancy.
    Optional columns: camera_id, camera_name, entries, exits.
    Occupancy is drawn separately per camera; cameras are never summed into a
    campus total because cross-camera deduplication is not wired into the app.
    """
    data = _prepare_measured_history(history)
    figures = {}
    occupancy_data = data.loc[
        (data["occupancy_status"] == "valid")
        & data["occupancy"].notna()
        & (data["occupancy"] >= 0)
    ].copy()
    if not occupancy_data.empty:
        figures["occupancy"] = occupancy_over_time(occupancy_data, demo=False)
        occupancy_data["hour"] = occupancy_data["timestamp"].dt.strftime("%H:00")
        grouping = ["hour"]
        if "camera_id" in occupancy_data.columns:
            grouping.insert(0, "camera_id")
        hourly_grouped = (
            occupancy_data.groupby(grouping, as_index=False)["occupancy"]
            .mean()
            .round(1)
        )
        figures["hourly"] = hourly_occupancy_chart(hourly_grouped, demo=False)

    if not occupancy_data.empty and "camera_name" in occupancy_data.columns:
        camera_grouped = (
            occupancy_data.groupby(
                ["camera_id", "camera_name"] if "camera_id" in occupancy_data.columns else ["camera_name"],
                as_index=False,
            )["occupancy"]
            .mean()
            .round(1)
        )
        camera_grouped["camera_name"] = camera_grouped.apply(
            lambda row: (
                f"{row['camera_name']} · {row['camera_id']}"
                if "camera_id" in camera_grouped.columns
                else row["camera_name"]
            ),
            axis=1,
        )
        figures["cameras"] = camera_occupancy_chart(camera_grouped, demo=False)

    if "entries" in data.columns and "exits" in data.columns:
        flow = data.copy()
        flow["entries"] = pd.to_numeric(flow["entries"], errors="coerce").fillna(0)
        flow["exits"] = pd.to_numeric(flow["exits"], errors="coerce").fillna(0)
        flow["period"] = flow["timestamp"].dt.strftime("%Y-%m-%d %H:00")
        flow_grouped = flow.groupby("period", as_index=False)[["entries", "exits"]].sum()
        figures["flow"] = entry_exit_chart(flow_grouped, demo=False)

    return figures


def demo_figures() -> dict[str, go.Figure]:
    """Build the labelled preview charts. Do not merge these with live counts."""
    return {
        "occupancy": occupancy_over_time(demo_occupancy_frame(), demo=True),
        "flow": entry_exit_chart(demo_entry_exit_frame(), demo=True),
        "hourly": hourly_occupancy_chart(demo_hourly_frame(), demo=True),
        "cameras": camera_occupancy_chart(demo_camera_frame(), demo=True),
    }
