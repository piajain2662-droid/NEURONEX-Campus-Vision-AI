"""Build occupancy reports from tables the database layer provides.

These helpers do not create sample campus numbers. An empty history means
there is no report to export.
"""

from __future__ import annotations

import json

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
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Every history row needs a valid timestamp.")
    data["occupancy"] = pd.to_numeric(data["occupancy"], errors="coerce")
    if data["occupancy"].isna().any():
        raise ValueError("Every history row needs a numeric occupancy value.")
    return data


def _campus_totals(data: pd.DataFrame) -> pd.DataFrame:
    """Sum cameras that share a timestamp into one campus reading."""
    aggregations: dict[str, tuple[str, str]] = {"occupancy": ("occupancy", "sum")}
    for column in ("entries", "exits"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
            aggregations[column] = (column, "sum")
    grouped = (
        data.groupby("timestamp", as_index=False)
        .agg(**aggregations)
        .sort_values("timestamp")
    )
    return grouped


def summarize_history(history: pd.DataFrame) -> dict | None:
    """Return peak, average, and flow totals for a measured history table."""
    data = _copy_history(history)
    if data is None:
        return None

    totals = _campus_totals(data)
    peak_index = totals["occupancy"].idxmax()
    peak_row = totals.loc[peak_index]
    summary = {
        "peak_occupancy": int(peak_row["occupancy"]),
        "peak_time": pd.Timestamp(peak_row["timestamp"]).strftime("%Y-%m-%d %H:%M"),
        "average_occupancy": round(float(totals["occupancy"].mean()), 1),
        "total_entries": None,
        "total_exits": None,
    }
    if "entries" in totals.columns:
        summary["total_entries"] = int(totals["entries"].sum())
    if "exits" in totals.columns:
        summary["total_exits"] = int(totals["exits"].sum())
    return summary


def build_daily_summary(history: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize campus occupancy, entries, and exits by calendar day."""
    data = _copy_history(history)
    if data is None:
        return None

    totals = _campus_totals(data)
    totals["date"] = totals["timestamp"].dt.date.astype(str)
    rows: list[dict] = []
    for day, group in totals.groupby("date", sort=True):
        row = {
            "date": day,
            "average_occupancy": round(float(group["occupancy"].mean()), 1),
            "peak_occupancy": int(group["occupancy"].max()),
        }
        if "entries" in group.columns:
            row["total_entries"] = int(group["entries"].sum())
        if "exits" in group.columns:
            row["total_exits"] = int(group["exits"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def build_camera_statistics(history: pd.DataFrame) -> pd.DataFrame | None:
    """Summarize a measured history table by camera."""
    data = _copy_history(history)
    if data is None:
        return None
    if "camera_id" not in data.columns:
        raise ValueError("Camera statistics need a camera_id column.")

    if "camera_name" not in data.columns:
        data["camera_name"] = data["camera_id"]

    for column in ("entries", "exits"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    aggregations: dict[str, tuple[str, str]] = {
        "camera_name": ("camera_name", "last"),
        "average_occupancy": ("occupancy", "mean"),
        "peak_occupancy": ("occupancy", "max"),
    }
    if "entries" in data.columns:
        aggregations["total_entries"] = ("entries", "sum")
    if "exits" in data.columns:
        aggregations["total_exits"] = ("exits", "sum")

    summary = data.groupby("camera_id", as_index=False).agg(**aggregations)
    summary["average_occupancy"] = summary["average_occupancy"].round(1)
    summary["peak_occupancy"] = summary["peak_occupancy"].astype(int)
    return summary.sort_values("camera_id")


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
