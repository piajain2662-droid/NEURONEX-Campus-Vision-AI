"""SQLite persistence for camera configuration, zones, and occupancy records."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Iterator, Mapping

import pandas as pd

HISTORY_COLUMNS = [
    "timestamp",
    "camera_id",
    "camera_name",
    "zone_id",
    "door_id",
    "occupancy",
    "entries",
    "exits",
]

CAMERA_SOURCE_TYPES = ("Uploaded Video", "Webcam", "CCTV Stream")
CAMERA_STATUSES = ("Active", "Inactive")
DIRECTION_OPTIONS = ("A to B", "B to A")
DEFAULT_DATABASE_PATH = Path(__file__).resolve().parent / "data" / "neuronex.sqlite3"

FUTURE_SCHEMA = """
CREATE TABLE IF NOT EXISTS occupancy_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    camera_name TEXT,
    zone_id TEXT NOT NULL,
    door_id TEXT NOT NULL,
    occupancy INTEGER NOT NULL,
    entries INTEGER NOT NULL,
    exits INTEGER NOT NULL
);
"""

_CAMERA_COLUMNS = (
    "camera_id, name, location, zone_id, door_id, source_type, source_config, "
    "status, counting_line, entry_direction, exit_direction, confidence, "
    "created_at, updated_at"
)


def _database_path() -> Path:
    configured_path = os.environ.get("NEURONEX_DB_PATH")
    if configured_path:
        return Path(configured_path).expanduser()
    return DEFAULT_DATABASE_PATH


def _initialize_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS zone_id_sequence (
            sequence_id INTEGER PRIMARY KEY AUTOINCREMENT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS camera_id_sequence (
            sequence_id INTEGER PRIMARY KEY AUTOINCREMENT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS zones (
            zone_id TEXT PRIMARY KEY,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cameras (
            camera_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            location TEXT NOT NULL,
            zone_id TEXT NOT NULL REFERENCES zones(zone_id),
            door_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_config TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('Active', 'Inactive')),
            counting_line TEXT NOT NULL,
            entry_direction TEXT NOT NULL CHECK (entry_direction IN ('A to B', 'B to A')),
            exit_direction TEXT NOT NULL CHECK (exit_direction IN ('A to B', 'B to A')),
            confidence REAL NOT NULL CHECK (confidence >= 0.1 AND confidence <= 0.95),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS occupancy_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            camera_name TEXT,
            zone_id TEXT NOT NULL,
            door_id TEXT NOT NULL,
            occupancy INTEGER NOT NULL CHECK (occupancy >= 0),
            entries INTEGER NOT NULL CHECK (entries >= 0),
            exits INTEGER NOT NULL CHECK (exits >= 0)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_timestamp_idx "
        "ON occupancy_events(timestamp)"
    )


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        _initialize_schema(connection)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required.")
    return value.strip()


def _next_identifier(
    connection: sqlite3.Connection,
    sequence_table: str,
    prefix: str,
) -> str:
    cursor = connection.execute(f"INSERT INTO {sequence_table} DEFAULT VALUES")
    return f"{prefix}-{cursor.lastrowid:04d}"


def _normalize_camera(camera: Mapping[str, object]) -> dict:
    if not isinstance(camera, Mapping):
        raise ValueError("Camera configuration must be a mapping.")

    name = _required_text(camera.get("name"), "Camera name")
    location = _required_text(camera.get("location"), "Camera location")
    zone_id = _required_text(camera.get("zone_id"), "Zone ID")
    door_id = _required_text(camera.get("door_id"), "Door ID")
    source_type = _required_text(camera.get("source_type"), "Camera source type")
    status = _required_text(camera.get("status"), "Camera status")

    if source_type not in CAMERA_SOURCE_TYPES:
        raise ValueError("Choose Uploaded Video, Webcam, or CCTV Stream as the source type.")
    if status not in CAMERA_STATUSES:
        raise ValueError("Camera status must be Active or Inactive.")

    source_config = camera.get("source_config", {})
    if not isinstance(source_config, Mapping):
        raise ValueError("Source configuration must be a JSON object.")

    counting_line = camera.get("counting_line")
    if not isinstance(counting_line, Mapping):
        raise ValueError("Counting line must contain endpoints A and B.")
    try:
        line = {
            key: float(counting_line[key])
            for key in ("x1", "y1", "x2", "y2")
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Counting line must define numeric x1, y1, x2, and y2 values.") from error
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in line.values()):
        raise ValueError("Counting line coordinates must be between 0 and 1.")
    if line["x1"] == line["x2"] and line["y1"] == line["y2"]:
        raise ValueError("Counting line endpoints A and B must be different.")

    entry_direction = _required_text(camera.get("entry_direction"), "Entry direction")
    exit_direction = _required_text(camera.get("exit_direction"), "Exit direction")
    if entry_direction not in DIRECTION_OPTIONS or exit_direction not in DIRECTION_OPTIONS:
        raise ValueError("Entry and exit directions must be A to B or B to A.")
    if entry_direction == exit_direction:
        raise ValueError("Entry and exit directions must be opposite.")

    try:
        confidence = float(camera.get("confidence"))
    except (TypeError, ValueError) as error:
        raise ValueError("Detection confidence must be a number between 0.1 and 0.95.") from error
    if not math.isfinite(confidence) or not 0.1 <= confidence <= 0.95:
        raise ValueError("Detection confidence must be between 0.1 and 0.95.")

    try:
        encoded_source_config = json.dumps(dict(source_config), sort_keys=True)
        encoded_counting_line = json.dumps(line, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Source configuration and counting line must be JSON serializable.") from error

    return {
        "name": name,
        "location": location,
        "zone_id": zone_id,
        "door_id": door_id,
        "source_type": source_type,
        "source_config": encoded_source_config,
        "status": status,
        "counting_line": encoded_counting_line,
        "entry_direction": entry_direction,
        "exit_direction": exit_direction,
        "confidence": confidence,
    }


def _camera_from_row(row: sqlite3.Row) -> dict:
    camera = dict(row)
    camera["source_config"] = json.loads(camera["source_config"])
    camera["counting_line"] = json.loads(camera["counting_line"])
    camera["connection_status"] = "Not connected"
    return camera


def create_zone(name: str, description: str = "") -> dict:
    """Create a zone with a stable, automatically generated ID."""
    clean_name = _required_text(name, "Zone name")
    clean_description = description.strip() if isinstance(description, str) else ""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        zone_id = _next_identifier(connection, "zone_id_sequence", "ZONE")
        try:
            connection.execute(
                "INSERT INTO zones(zone_id, name, description, created_at) VALUES (?, ?, ?, ?)",
                (zone_id, clean_name, clean_description, created_at),
            )
        except sqlite3.IntegrityError as error:
            if "zones.name" in str(error):
                raise ValueError(f"A zone named '{clean_name}' already exists.") from error
            raise

    return get_zone(zone_id)


def get_zone(zone_id: str) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT z.zone_id, z.name, z.description, z.created_at,
                   COUNT(c.camera_id) AS camera_count
            FROM zones AS z
            LEFT JOIN cameras AS c ON c.zone_id = z.zone_id
            WHERE z.zone_id = ?
            GROUP BY z.zone_id
            """,
            (zone_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_zones() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT z.zone_id, z.name, z.description, z.created_at,
                   COUNT(c.camera_id) AS camera_count
            FROM zones AS z
            LEFT JOIN cameras AS c ON c.zone_id = z.zone_id
            GROUP BY z.zone_id
            ORDER BY z.name COLLATE NOCASE, z.zone_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def register_camera(camera: Mapping[str, object]) -> dict:
    """Persist a camera configuration and return its generated camera ID."""
    values = _normalize_camera(camera)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (values["zone_id"],),
        ).fetchone() is None:
            raise ValueError(f"Zone '{values['zone_id']}' does not exist.")

        camera_id = _next_identifier(connection, "camera_id_sequence", "CAM")
        columns = _CAMERA_COLUMNS
        placeholders = ", ".join("?" for _ in range(14))
        connection.execute(
            f"INSERT INTO cameras ({columns}) VALUES ({placeholders})",
            (
                camera_id,
                values["name"],
                values["location"],
                values["zone_id"],
                values["door_id"],
                values["source_type"],
                values["source_config"],
                values["status"],
                values["counting_line"],
                values["entry_direction"],
                values["exit_direction"],
                values["confidence"],
                now,
                now,
            ),
        )

    camera_record = get_camera(camera_id)
    if camera_record is None:
        raise RuntimeError("The camera was inserted but could not be read back.")
    return camera_record


def update_camera(camera_id: str, camera: Mapping[str, object]) -> dict:
    """Update an existing camera without changing its generated ID."""
    clean_camera_id = _required_text(camera_id, "Camera ID")
    values = _normalize_camera(camera)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute(
            "SELECT 1 FROM cameras WHERE camera_id = ?",
            (clean_camera_id,),
        ).fetchone() is None:
            raise ValueError(f"Camera '{clean_camera_id}' does not exist.")
        if connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (values["zone_id"],),
        ).fetchone() is None:
            raise ValueError(f"Zone '{values['zone_id']}' does not exist.")

        assignments = ", ".join(f"{key} = ?" for key in values)
        connection.execute(
            f"UPDATE cameras SET {assignments}, updated_at = ? WHERE camera_id = ?",
            (*values.values(), now, clean_camera_id),
        )

    camera_record = get_camera(clean_camera_id)
    if camera_record is None:
        raise RuntimeError("The camera was updated but could not be read back.")
    return camera_record


def delete_camera(camera_id: str) -> bool:
    """Delete a camera configuration while retaining any historical events."""
    clean_camera_id = _required_text(camera_id, "Camera ID")
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute(
            "DELETE FROM cameras WHERE camera_id = ?",
            (clean_camera_id,),
        )
        deleted = cursor.rowcount > 0
    return deleted


def get_camera(camera_id: str) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            f"SELECT {_CAMERA_COLUMNS} FROM cameras WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
    return _camera_from_row(row) if row is not None else None


def list_cameras() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            f"SELECT {_CAMERA_COLUMNS} FROM cameras ORDER BY camera_id"
        ).fetchall()
    return [_camera_from_row(row) for row in rows]


def get_camera_configuration(camera_id: str) -> dict | None:
    """Return the configuration contract for future detection/tracking modules."""
    camera = get_camera(camera_id)
    if camera is None:
        return None
    return {
        "camera_id": camera["camera_id"],
        "zone_id": camera["zone_id"],
        "door_id": camera["door_id"],
        "source_type": camera["source_type"],
        "source_config": camera["source_config"],
        "counting_line": camera["counting_line"],
        "entry_direction": camera["entry_direction"],
        "exit_direction": camera["exit_direction"],
        "confidence": camera["confidence"],
        "status": camera["status"],
    }


def connection_status() -> dict[str, str | bool]:
    """Describe configured SQLite storage without implying camera connectivity."""
    return {
        "connected": True,
        "backend": "sqlite",
        "detail": (
            "SQLite stores camera and zone configuration. Occupancy history is "
            "shown only when real records are written by a counting integration."
        ),
    }


def is_connected() -> bool:
    """Return True when the local SQLite storage is available."""
    with _connect():
        return True


def empty_history() -> pd.DataFrame:
    """Return the occupancy record contract with no rows."""
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def fetch_occupancy_history() -> pd.DataFrame:
    """Return persisted occupancy records; no sample records are generated."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT timestamp, camera_id, camera_name, zone_id, door_id,
                   occupancy, entries, exits
            FROM occupancy_events
            ORDER BY timestamp, event_id
            """
        ).fetchall()
    return pd.DataFrame.from_records(
        [dict(row) for row in rows],
        columns=HISTORY_COLUMNS,
    )


def _record_integer(record: Mapping[str, object], key: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Occupancy record '{key}' must be a non-negative integer.")
    return int(value)


def save_occupancy_record(record: Mapping[str, object]) -> None:
    """Store a real count event with camera, zone, door, and timestamp context.

    ``occupancy`` represents the current occupancy at the event timestamp.
    """
    if not isinstance(record, Mapping):
        raise ValueError("Occupancy record must be a mapping.")
    camera_id = _required_text(record.get("camera_id"), "Camera ID")
    zone_id = _required_text(record.get("zone_id"), "Zone ID")
    door_id = _required_text(record.get("door_id"), "Door ID")
    camera_name = record.get("camera_name")
    if camera_name is not None:
        camera_name = _required_text(camera_name, "Camera name")

    occupancy_value = record.get("occupancy", record.get("current_occupancy"))
    values = {
        "occupancy": _record_integer({"occupancy": occupancy_value}, "occupancy"),
        "entries": _record_integer(record, "entries"),
        "exits": _record_integer(record, "exits"),
    }

    timestamp_value = record.get("timestamp")
    if timestamp_value is None:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    elif isinstance(timestamp_value, str):
        try:
            timestamp = datetime.fromisoformat(
                timestamp_value.replace("Z", "+00:00")
            ).isoformat(timespec="seconds")
        except ValueError as error:
            raise ValueError("Occupancy record timestamp must be ISO 8601.") from error
    else:
        raise ValueError("Occupancy record timestamp must be an ISO 8601 string.")

    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO occupancy_events(
                timestamp, camera_id, camera_name, zone_id, door_id,
                occupancy, entries, exits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                camera_id,
                camera_name,
                zone_id,
                door_id,
                values["occupancy"],
                values["entries"],
                values["exits"],
            ),
        )
