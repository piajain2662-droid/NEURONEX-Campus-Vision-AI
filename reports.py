"""Build occupancy reports from tables the database layer provides.

These helpers do not create sample campus numbers. An empty history means
there is no report to export.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date, time

import pandas as pd

CAMERA_COLUMNS = [
    "camera_id",
    "name",
    "location",
    "zone_id",
    "door_id",
    "source_type",
    "source_config",
    "status",
    "connection_status",
    "counting_line",
    "entry_direction",
    "exit_direction",
    "confidence",
    "created_at",
    "updated_at",
]


def _copy_history(history: pd.DataFrame) -> pd.DataFrame | None:
    """Return a cleaned history, or None when there is nothing to report."""
    if history is None or history.empty:
        return None
    if "data_source" in history.columns and (history["data_source"] == "demo").any():
        raise ValueError("Demo data cannot be turned into a campus report.")

    required = ["timestamp", "occupancy"]
    missing = [column for column in required if column not in history.columns]
    if missing:
        raise ValueError(f"History is missing columns: {', '.join(missing)}")

    data = history.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    if data["timestamp"].isna().any():
        raise ValueError("Every history row needs a valid timestamp.")
    original_occupancy = data["occupancy"]
    data["occupancy"] = pd.to_numeric(original_occupancy, errors="coerce")
    if (original_occupancy.notna() & data["occupancy"].isna()).any():
        raise ValueError("Occupancy values must be numeric or unknown.")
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
    valid_statuses = {"unknown", "valid", "inconsistent", "unverified"}
    if data["occupancy_status"].isna().any() or not set(
        data["occupancy_status"].dropna()
    ).issubset(valid_statuses):
        raise ValueError("History contains an unsupported occupancy status.")
    if (
        (data["occupancy_status"] == "unknown") & data["occupancy"].notna()
    ).any():
        raise ValueError("Unknown occupancy rows must not contain a numeric value.")
    if (
        (data["occupancy_status"] == "valid")
        & (data["occupancy"].isna() | (data["occupancy"] < 0))
    ).any():
        raise ValueError("Valid occupancy rows must contain a non-negative value.")
    if (
        (data["occupancy_status"] == "inconsistent")
        & (data["occupancy"].isna() | (data["occupancy"] >= 0))
    ).any():
        raise ValueError("Inconsistent occupancy rows must contain a negative value.")
    return data


def filter_occupancy_history(
    history: pd.DataFrame,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    start_time: time | None = None,
    end_time: time | None = None,
    camera_ids: Sequence[str] | None = None,
    zone_ids: Sequence[str] | None = None,
    door_ids: Sequence[str] | None = None,
    session_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Filter real occupancy events by UTC date/time, camera, zone, and door."""
    data = _copy_history(history)
    if data is None:
        return pd.DataFrame(columns=history.columns)

    event_dates = data["timestamp"].dt.date
    if start_date is not None:
        data = data.loc[event_dates >= start_date]
        event_dates = data["timestamp"].dt.date
    if end_date is not None:
        data = data.loc[event_dates <= end_date]

    if start_time is not None or end_time is not None:
        start_minutes = (
            0 if start_time is None else start_time.hour * 60 + start_time.minute
        )
        end_minutes = (
            24 * 60 if end_time is None else end_time.hour * 60 + end_time.minute
        )
        event_minutes = data["timestamp"].dt.hour * 60 + data["timestamp"].dt.minute
        if start_minutes < end_minutes:
            data = data.loc[
                (event_minutes >= start_minutes) & (event_minutes < end_minutes)
            ]
        elif start_minutes > end_minutes:
            data = data.loc[
                (event_minutes >= start_minutes) | (event_minutes < end_minutes)
            ]
        else:
            data = data.iloc[0:0]

    if camera_ids is not None:
        data = data.loc[data["camera_id"].isin(camera_ids)]
    if zone_ids is not None:
        data = data.loc[data["zone_id"].isin(zone_ids)]
    if door_ids is not None:
        data = data.loc[data["door_id"].isin(door_ids)]
    if session_ids is not None and "session_id" in data.columns:
        data = data.loc[data["session_id"].isin(session_ids)]
    return data.reset_index(drop=True)


def _known_occupancy(data: pd.DataFrame) -> pd.DataFrame:
    return data.loc[
        (data["occupancy_status"] == "valid")
        & data["occupancy"].notna()
        & (data["occupancy"] >= 0)
    ].copy()


def _latest_camera_readings(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the last event per camera and processing timestamp, without summing cameras."""
    if data.empty:
        return data.copy()
    if "camera_id" not in data.columns:
        return data.sort_values("timestamp", kind="mergesort").drop_duplicates(
            "timestamp",
            keep="last",
        )
    return data.sort_values("timestamp", kind="mergesort").drop_duplicates(
        ["camera_id", "timestamp"],
        keep="last",
    )


def summarize_history(history: pd.DataFrame) -> dict | None:
    """Return camera-observation occupancy extrema and observed flow totals."""
    data = _copy_history(history)
    if data is None:
        return None

    occupancy = _latest_camera_readings(_known_occupancy(data))
    peak_row = occupancy.loc[occupancy["occupancy"].idxmax()] if not occupancy.empty else None
    entries = (
        pd.to_numeric(data["entries"], errors="coerce").fillna(0)
        if "entries" in data.columns
        else pd.Series(dtype=float)
    )
    exits = (
        pd.to_numeric(data["exits"], errors="coerce").fillna(0)
        if "exits" in data.columns
        else pd.Series(dtype=float)
    )
    summary = {
        "peak_occupancy": None if peak_row is None else int(peak_row["occupancy"]),
        "peak_time": (
            None
            if peak_row is None
            else pd.Timestamp(peak_row["timestamp"]).strftime("%Y-%m-%d %H:%M")
        ),
        "average_occupancy": (
            None if occupancy.empty else round(float(occupancy["occupancy"].mean()), 1)
        ),
        "total_entries": int(entries.sum()) if "entries" in data.columns else None,
        "total_exits": int(exits.sum()) if "exits" in data.columns else None,
        "occupancy_scope": (
            "per-camera observations"
            if data.get("camera_id", pd.Series(dtype=str)).nunique() > 1
            else "selected camera"
        ),
    }
    return summary


def build_daily_summary(history: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize observed camera readings and flow by calendar day."""
    data = _copy_history(history)
    if data is None:
        return None

    data["date"] = data["timestamp"].dt.date.astype(str)
    flow_columns = [column for column in ("entries", "exits") if column in data.columns]
    for column in flow_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
    daily = (
        data.groupby("date", as_index=False)[flow_columns].sum()
        if flow_columns
        else data[["date"]].drop_duplicates().sort_values("date")
    )
    occupancy = _latest_camera_readings(_known_occupancy(data))
    if occupancy.empty:
        daily["average_occupancy"] = None
        daily["peak_occupancy"] = None
        return daily

    daily_occupancy = (
        occupancy.groupby("date", as_index=False)
        .agg(
            average_occupancy=("occupancy", "mean"),
            peak_occupancy=("occupancy", "max"),
        )
    )
    daily_occupancy["average_occupancy"] = daily_occupancy["average_occupancy"].round(1)
    return daily.merge(daily_occupancy, on="date", how="left")


def build_camera_statistics(history: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize a measured history table by camera."""
    data = _copy_history(history)
    if data is None:
        return None
    if "camera_id" not in data.columns:
        raise ValueError("Camera statistics need a camera_id column.")

    if "camera_name" not in data.columns:
        data["camera_name"] = data["camera_id"]

    flow_aggregations = {}
    for column, output in (("entries", "total_entries"), ("exits", "total_exits")):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
            flow_aggregations[output] = (column, "sum")
    flow = (
        data.groupby("camera_id", as_index=False).agg(**flow_aggregations)
        if flow_aggregations
        else data[["camera_id"]].drop_duplicates()
    )
    names = (
        data.groupby("camera_id", as_index=False)
        .agg(camera_name=("camera_name", "last"))
        if "camera_name" in data.columns
        else data[["camera_id"]].drop_duplicates()
    )
    occupancy = _latest_camera_readings(_known_occupancy(data))
    readings = (
        occupancy.groupby("camera_id", as_index=False)
        .agg(
            average_occupancy=("occupancy", "mean"),
            peak_occupancy=("occupancy", "max"),
        )
        if not occupancy.empty
        else pd.DataFrame(columns=["camera_id", "average_occupancy", "peak_occupancy"])
    )
    summary = names.merge(flow, on="camera_id", how="left").merge(
        readings,
        on="camera_id",
        how="left",
    )
    summary["average_occupancy"] = summary["average_occupancy"].round(1)
    return summary.sort_values("camera_id")


def build_zone_statistics(history: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize observed flow by zone without claiming deduplicated zone occupancy."""
    data = _copy_history(history)
    if data is None:
        return None

    for column in ("entries", "exits"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
    aggregations = {}
    if "camera_id" in data.columns:
        aggregations["camera_count"] = ("camera_id", "nunique")
    for column in ("entries", "exits"):
        if column in data.columns:
            aggregations[f"total_{column}"] = (column, "sum")
    flow = (
        data.groupby("zone_id", as_index=False).agg(**aggregations)
        if aggregations
        else data[["zone_id"]].drop_duplicates()
    )
    occupancy = _latest_camera_readings(_known_occupancy(data))
    if occupancy.empty:
        flow["average_camera_occupancy"] = None
        flow["peak_camera_occupancy"] = None
        return flow
    readings = occupancy.groupby("zone_id", as_index=False).agg(
        average_camera_occupancy=("occupancy", "mean"),
        peak_camera_occupancy=("occupancy", "max"),
    )
    readings["average_camera_occupancy"] = readings["average_camera_occupancy"].round(1)
    return flow.merge(readings, on="zone_id", how="left").sort_values("zone_id")


def build_door_statistics(history: pd.DataFrame) -> pd.DataFrame | None:
    """Aggregate observed entry and exit events by zone and door."""
    data = _copy_history(history)
    if data is None:
        return None

    required = ["zone_id", "door_id", "entries", "exits"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Door statistics need columns: {', '.join(missing)}")

    for column in ("entries", "exits"):
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
    return (
        data.groupby(["zone_id", "door_id"], as_index=False)
        .agg(
            total_entries=("entries", "sum"),
            total_exits=("exits", "sum"),
        )
        .sort_values(["zone_id", "door_id"])
    )


def cameras_to_frame(cameras: list[dict]) -> pd.DataFrame:
    """Turn saved camera configurations into a display/export table."""
    if not cameras:
        return pd.DataFrame(columns=CAMERA_COLUMNS)
    rows = []
    for camera in cameras:
        row = dict(camera)
        for column in ("source_config", "counting_line"):
            if isinstance(row.get(column), (dict, list)):
                row[column] = json.dumps(row[column], sort_keys=True)
        rows.append({column: row.get(column) for column in CAMERA_COLUMNS})
    return pd.DataFrame(rows, columns=CAMERA_COLUMNS)


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Encode a real table as CSV. Demo rows are refused."""
    if frame is None or frame.empty:
        raise ValueError("There are no rows to export.")
    if "data_source" in frame.columns and (frame["data_source"] == "demo").any():
        raise ValueError("Demo data cannot be exported as a report.")
    return frame.to_csv(index=False).encode("utf-8")
