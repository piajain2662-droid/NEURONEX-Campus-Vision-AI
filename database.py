"""SQLite persistence for camera configuration, zones, and occupancy records."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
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
    "current_occupancy",
    "occupancy_status",
    "total_in",
    "total_out",
    "source_signature",
    "source_frame",
    "session_id",
    "processing_config_signature",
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
    occupancy INTEGER,
    entries INTEGER NOT NULL CHECK (entries >= 0),
    exits INTEGER NOT NULL CHECK (exits >= 0),
    occupancy_status TEXT NOT NULL DEFAULT 'valid'
        CHECK (occupancy_status IN ('unknown', 'valid', 'inconsistent', 'unverified')),
    total_in INTEGER,
    total_out INTEGER,
    source_signature TEXT,
    source_frame INTEGER,
    session_id TEXT,
    processing_config_signature TEXT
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


def _create_occupancy_events_table(
    connection: sqlite3.Connection,
    table_name: str = "occupancy_events",
) -> None:
    connection.execute(
        f"""
        CREATE TABLE {table_name} (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            camera_name TEXT,
            zone_id TEXT NOT NULL,
            door_id TEXT NOT NULL,
            occupancy INTEGER,
            entries INTEGER NOT NULL CHECK (entries >= 0),
            exits INTEGER NOT NULL CHECK (exits >= 0),
            occupancy_status TEXT NOT NULL DEFAULT 'valid'
                CHECK (occupancy_status IN ('unknown', 'valid', 'inconsistent', 'unverified')),
            total_in INTEGER,
            total_out INTEGER,
            source_signature TEXT,
            source_frame INTEGER,
            session_id TEXT,
            processing_config_signature TEXT
        )
        """
    )


def _migrate_occupancy_events(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]: row
        for row in connection.execute("PRAGMA table_info(occupancy_events)")
    }
    existing_table = bool(columns)
    had_occupancy_status = "occupancy_status" in columns
    if not columns:
        _create_occupancy_events_table(connection)
        columns = {
            row["name"]: row
            for row in connection.execute("PRAGMA table_info(occupancy_events)")
        }

    for column, declaration in (
        ("total_in", "INTEGER"),
        ("total_out", "INTEGER"),
        ("occupancy_status", "TEXT NOT NULL DEFAULT 'valid'"),
        ("source_signature", "TEXT"),
        ("source_frame", "INTEGER"),
        ("session_id", "TEXT"),
        ("processing_config_signature", "TEXT"),
    ):
        if column not in columns:
            if column == "occupancy_status" and existing_table:
                declaration = "TEXT NOT NULL DEFAULT 'unverified'"
            connection.execute(
                f"ALTER TABLE occupancy_events ADD COLUMN {column} {declaration}"
            )

    if existing_table and not had_occupancy_status:
        connection.execute(
            "UPDATE occupancy_events SET occupancy_status = 'unverified'"
        )

    table_definition = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'occupancy_events'"
    ).fetchone()
    compact_definition = "".join((table_definition["sql"] or "").lower().split())
    needs_rebuild = bool(columns["occupancy"]["notnull"]) or "check(occupancy>=0)" in compact_definition
    if needs_rebuild:
        connection.execute("DROP TABLE IF EXISTS occupancy_events_migrating")
        _create_occupancy_events_table(connection, "occupancy_events_migrating")
        connection.execute(
            """
            INSERT INTO occupancy_events_migrating(
                event_id, timestamp, camera_id, camera_name, zone_id, door_id,
                occupancy, entries, exits, occupancy_status, total_in, total_out,
                source_signature, source_frame, session_id,
                processing_config_signature
            )
            SELECT event_id, timestamp, camera_id, camera_name, zone_id, door_id,
                   occupancy, entries, exits, COALESCE(occupancy_status, 'valid'),
                   total_in, total_out, source_signature, source_frame,
                   session_id, processing_config_signature
            FROM occupancy_events
            """
        )
        connection.execute("DROP TABLE occupancy_events")
        connection.execute(
            "ALTER TABLE occupancy_events_migrating RENAME TO occupancy_events"
        )

    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_timestamp_idx "
        "ON occupancy_events(timestamp)"
    )
    connection.execute(
        "DROP INDEX IF EXISTS occupancy_event_source_frame_idx"
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS occupancy_event_session_frame_idx
        ON occupancy_events(
            session_id, camera_id, source_signature, source_frame
        )
        WHERE session_id IS NOT NULL
          AND source_signature IS NOT NULL
          AND source_frame IS NOT NULL
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS occupancy_event_legacy_frame_idx
        ON occupancy_events(camera_id, source_signature, source_frame)
        WHERE session_id IS NULL
          AND source_signature IS NOT NULL
          AND source_frame IS NOT NULL
        """
    )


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
        CREATE TABLE IF NOT EXISTS doors (
            door_id TEXT PRIMARY KEY,
            zone_id TEXT NOT NULL REFERENCES zones(zone_id),
            name TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS processing_sessions (
            session_id TEXT PRIMARY KEY,
            camera_id TEXT REFERENCES cameras(camera_id) ON DELETE SET NULL,
            zone_id TEXT REFERENCES zones(zone_id) ON DELETE SET NULL,
            door_id TEXT,
            source_type TEXT NOT NULL,
            source_signature TEXT,
            status TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'completed', 'stopped', 'error')),
            started_at TEXT NOT NULL,
            ended_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS person_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            zone_id TEXT NOT NULL,
            door_id TEXT NOT NULL,
            track_id INTEGER,
            global_id TEXT,
            event_type TEXT NOT NULL
                CHECK (event_type IN ('ENTRY', 'EXIT')),
            session_id TEXT REFERENCES processing_sessions(session_id) ON DELETE SET NULL,
            source_signature TEXT,
            source_frame INTEGER,
            event_key TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS zone_transitions (
            transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            session_id TEXT REFERENCES processing_sessions(session_id) ON DELETE SET NULL,
            camera_id TEXT NOT NULL,
            track_id INTEGER,
            global_id TEXT,
            from_zone_id TEXT REFERENCES zones(zone_id),
            to_zone_id TEXT NOT NULL REFERENCES zones(zone_id),
            event_key TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cross_camera_associations (
            association_id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            global_id TEXT NOT NULL,
            confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
            timestamp TEXT NOT NULL,
            UNIQUE(camera_id, track_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS zone_initial_occupancy (
            zone_id TEXT PRIMARY KEY REFERENCES zones(zone_id) ON DELETE CASCADE,
            initial_occupancy INTEGER,
            status TEXT NOT NULL CHECK (status IN ('known', 'unknown')),
            updated_at TEXT NOT NULL,
            CHECK (
                (status = 'known' AND initial_occupancy IS NOT NULL AND initial_occupancy >= 0)
                OR
                (status = 'unknown' AND initial_occupancy IS NULL)
            )
        )
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO doors(door_id, zone_id, name, created_at)
        SELECT door_id, zone_id, door_id,
               MIN(created_at)
        FROM cameras
        WHERE door_id IS NOT NULL AND TRIM(door_id) <> ''
        GROUP BY door_id, zone_id
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS person_events_timestamp_idx "
        "ON person_events(timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS person_events_camera_zone_idx "
        "ON person_events(camera_id, zone_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS person_events_track_global_idx "
        "ON person_events(track_id, global_id)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS person_event_key_idx "
        "ON person_events(event_key) WHERE event_key IS NOT NULL"
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS person_event_replay_idx
        ON person_events(
            session_id, camera_id, source_signature, source_frame, track_id, event_type
        )
        WHERE session_id IS NOT NULL
          AND source_signature IS NOT NULL
          AND source_frame IS NOT NULL
          AND track_id IS NOT NULL
        """
    )
    connection.execute(
        "DROP INDEX IF EXISTS replay_person_event_idx"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS zone_transitions_timestamp_idx "
        "ON zone_transitions(timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS zone_transitions_zone_idx "
        "ON zone_transitions(from_zone_id, to_zone_id)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS zone_transition_key_idx "
        "ON zone_transitions(event_key) WHERE event_key IS NOT NULL"
    )
    _migrate_occupancy_events(connection)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_zone_idx "
        "ON occupancy_events(zone_id, timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_camera_idx "
        "ON occupancy_events(camera_id, timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_door_idx "
        "ON occupancy_events(door_id, timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS occupancy_events_session_idx "
        "ON occupancy_events(session_id, timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS processing_sessions_camera_idx "
        "ON processing_sessions(camera_id, started_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS cross_camera_associations_global_idx "
        "ON cross_camera_associations(global_id)"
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
        connection.commit()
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


def _validate_event_references(
    connection: sqlite3.Connection,
    camera_id: str,
    zone_id: str,
    door_id: str,
) -> None:
    camera = connection.execute(
        "SELECT zone_id, door_id FROM cameras WHERE camera_id = ?",
        (camera_id,),
    ).fetchone()
    if camera is None:
        raise ValueError(f"Camera '{camera_id}' does not exist.")
    if camera["zone_id"] != zone_id:
        raise ValueError(
            f"Zone '{zone_id}' does not match camera '{camera_id}'."
        )
    if camera["door_id"] != door_id:
        raise ValueError(
            f"Door '{door_id}' does not match camera '{camera_id}'."
        )
    if connection.execute(
        "SELECT 1 FROM zones WHERE zone_id = ?",
        (zone_id,),
    ).fetchone() is None:
        raise ValueError(f"Zone '{zone_id}' does not exist.")
    door = connection.execute(
        "SELECT 1 FROM doors WHERE door_id = ? AND zone_id = ?",
        (door_id, zone_id),
    ).fetchone()
    if door is None:
        raise ValueError(
            f"Door '{door_id}' does not exist in zone '{zone_id}'."
        )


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
        "camera_name": camera["name"],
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


def _normalize_timestamp(value: object) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not isinstance(value, str):
        raise ValueError("Timestamp must be an ISO 8601 string.")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Timestamp must be valid ISO 8601.") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def register_door(door_id: str, zone_id: str, name: str | None = None) -> dict:
    """Register a physical door and associate it with an existing zone."""
    clean_door_id = _required_text(door_id, "Door ID")
    clean_zone_id = _required_text(zone_id, "Zone ID")
    clean_name = name.strip() if isinstance(name, str) and name.strip() else clean_door_id
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (clean_zone_id,),
        ).fetchone() is None:
            raise ValueError(f"Zone '{clean_zone_id}' does not exist.")
        connection.execute(
            """
            INSERT INTO doors(door_id, zone_id, name, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(door_id) DO UPDATE SET
                zone_id = excluded.zone_id,
                name = excluded.name
            """,
            (clean_door_id, clean_zone_id, clean_name, created_at),
        )
        row = connection.execute(
            "SELECT door_id, zone_id, name, created_at FROM doors WHERE door_id = ?",
            (clean_door_id,),
        ).fetchone()
    return dict(row)


def list_doors(zone_id: str | None = None) -> list[dict]:
    with _connect() as connection:
        if zone_id is not None:
            rows = connection.execute(
                """
                SELECT door_id, zone_id, name, created_at
                FROM doors WHERE zone_id = ? ORDER BY door_id
                """,
                (zone_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT door_id, zone_id, name, created_at
                FROM doors ORDER BY zone_id, door_id
                """
            ).fetchall()
    return [dict(row) for row in rows]


def start_processing_session(record: Mapping[str, object]) -> dict:
    """Create a processing session for traceable event and snapshot storage."""
    if not isinstance(record, Mapping):
        raise ValueError("Processing session must be a mapping.")
    source_type = _required_text(record.get("source_type"), "Source type")
    camera_id = record.get("camera_id")
    zone_id = record.get("zone_id")
    door_id = record.get("door_id")
    source_signature = record.get("source_signature")
    if camera_id is not None:
        camera_id = _required_text(camera_id, "Camera ID")
    if zone_id is not None:
        zone_id = _required_text(zone_id, "Zone ID")
    if door_id is not None:
        door_id = _required_text(door_id, "Door ID")
    if source_signature is not None:
        source_signature = _required_text(source_signature, "Source signature")
    session_id = record.get("session_id") or f"SES-{uuid.uuid4().hex}"
    session_id = _required_text(session_id, "Session ID")
    started_at = _normalize_timestamp(record.get("started_at"))
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO processing_sessions(
                session_id, camera_id, zone_id, door_id, source_type,
                source_signature, status, started_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
            """,
            (
                session_id,
                camera_id,
                zone_id,
                door_id,
                source_type,
                source_signature,
                started_at,
            ),
        )
        row = connection.execute(
            "SELECT * FROM processing_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return dict(row)


def finish_processing_session(
    session_id: str,
    status: str = "completed",
) -> dict | None:
    if status not in ("completed", "stopped", "error"):
        raise ValueError("Session status must be completed, stopped, or error.")
    clean_session_id = _required_text(session_id, "Session ID")
    ended_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE processing_sessions
            SET status = ?, ended_at = ?
            WHERE session_id = ?
            """,
            (status, ended_at, clean_session_id),
        )
        if cursor.rowcount == 0:
            return None
        row = connection.execute(
            "SELECT * FROM processing_sessions WHERE session_id = ?",
            (clean_session_id,),
        ).fetchone()
    return dict(row)


def save_entry_exit_event(record: Mapping[str, object]) -> bool:
    """Insert one ENTRY or EXIT event, with optional track/global/session context."""
    if not isinstance(record, Mapping):
        raise ValueError("Event must be a mapping.")
    camera_id = _required_text(record.get("camera_id"), "Camera ID")
    zone_id = _required_text(record.get("zone_id"), "Zone ID")
    door_id = _required_text(record.get("door_id"), "Door ID")
    event_type = record.get("event_type")
    if event_type not in ("ENTRY", "EXIT"):
        raise ValueError("Event type must be ENTRY or EXIT.")
    timestamp = _normalize_timestamp(record.get("timestamp"))
    track_id = record.get("track_id")
    if track_id is not None:
        if isinstance(track_id, bool) or not isinstance(track_id, Integral) or track_id < 0:
            raise ValueError("Track ID must be a non-negative integer.")
        track_id = int(track_id)
    global_id = record.get("global_id")
    if global_id is not None:
        global_id = _required_text(global_id, "Global person ID")
    session_id = record.get("session_id")
    if session_id is not None:
        session_id = _required_text(session_id, "Session ID")
    source_signature = record.get("source_signature")
    if source_signature is not None:
        source_signature = _required_text(source_signature, "Source signature")
    source_frame = record.get(
        "source_frame",
        record.get("source_frame_number"),
    )
    if source_frame is not None:
        if isinstance(source_frame, bool) or not isinstance(source_frame, Integral) or source_frame < 0:
            raise ValueError("Source frame must be a non-negative integer.")
        source_frame = int(source_frame)
    event_key = record.get("event_key")
    if event_key is not None:
        event_key = _required_text(event_key, "Event key")

    with _connect() as connection:
        _validate_event_references(
            connection,
            camera_id,
            zone_id,
            door_id,
        )
        if session_id is not None and connection.execute(
            "SELECT 1 FROM processing_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone() is None:
            raise ValueError(f"Processing session '{session_id}' does not exist.")
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO person_events(
                timestamp, camera_id, zone_id, door_id, track_id, global_id,
                event_type, session_id, source_signature, source_frame, event_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                camera_id,
                zone_id,
                door_id,
                track_id,
                global_id,
                event_type,
                session_id,
                source_signature,
                source_frame,
                event_key,
            ),
        )
    return cursor.rowcount > 0


def save_zone_transition(record: Mapping[str, object]) -> bool:
    if not isinstance(record, Mapping):
        raise ValueError("Zone transition must be a mapping.")
    camera_id = _required_text(record.get("camera_id"), "Camera ID")
    to_zone_id = _required_text(record.get("to_zone_id"), "To zone ID")
    from_zone_id = record.get("from_zone_id")
    if from_zone_id is not None:
        from_zone_id = _required_text(from_zone_id, "From zone ID")
    timestamp = _normalize_timestamp(record.get("timestamp"))
    track_id = record.get("track_id")
    if track_id is not None:
        if isinstance(track_id, bool) or not isinstance(track_id, Integral) or track_id < 0:
            raise ValueError("Track ID must be a non-negative integer.")
        track_id = int(track_id)
    global_id = record.get("global_id")
    if global_id is not None:
        global_id = _required_text(global_id, "Global person ID")
    session_id = record.get("session_id")
    if session_id is not None:
        session_id = _required_text(session_id, "Session ID")
    event_key = record.get("event_key")
    if event_key is not None:
        event_key = _required_text(event_key, "Event key")
    with _connect() as connection:
        camera = connection.execute(
            "SELECT zone_id FROM cameras WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
        if camera is None:
            raise ValueError(f"Camera '{camera_id}' does not exist.")
        if from_zone_id is not None and connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (from_zone_id,),
        ).fetchone() is None:
            raise ValueError(f"From zone '{from_zone_id}' does not exist.")
        if connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (to_zone_id,),
        ).fetchone() is None:
            raise ValueError(f"To zone '{to_zone_id}' does not exist.")
        if session_id is not None and connection.execute(
            "SELECT 1 FROM processing_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone() is None:
            raise ValueError(f"Processing session '{session_id}' does not exist.")
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO zone_transitions(
                timestamp, session_id, camera_id, track_id, global_id,
                from_zone_id, to_zone_id, event_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                session_id,
                camera_id,
                track_id,
                global_id,
                from_zone_id,
                to_zone_id,
                event_key,
            ),
        )
    return cursor.rowcount > 0


def associate_cross_camera_identity(record: Mapping[str, object]) -> bool:
    if not isinstance(record, Mapping):
        raise ValueError("Cross-camera association must be a mapping.")
    camera_id = _required_text(record.get("camera_id"), "Camera ID")
    track_id = record.get("track_id")
    if isinstance(track_id, bool) or not isinstance(track_id, Integral) or track_id < 0:
        raise ValueError("Track ID must be a non-negative integer.")
    global_id = _required_text(record.get("global_id"), "Global person ID")
    confidence = record.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Association confidence must be a number.")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Association confidence must be between 0 and 1.")
    timestamp = _normalize_timestamp(record.get("timestamp"))
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM cameras WHERE camera_id = ?",
            (camera_id,),
        ).fetchone() is None:
            raise ValueError(f"Camera '{camera_id}' does not exist.")
        row = connection.execute(
            """
            SELECT global_id FROM cross_camera_associations
            WHERE camera_id = ? AND track_id = ?
            """,
            (camera_id, int(track_id)),
        ).fetchone()
        if row is not None:
            if row["global_id"] != global_id:
                raise ValueError("A camera track cannot be reassigned to another global ID.")
            return False
        connection.execute(
            """
            INSERT INTO cross_camera_associations(
                camera_id, track_id, global_id, confidence, timestamp
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (camera_id, int(track_id), global_id, confidence, timestamp),
        )
    return True


def get_cross_camera_identity(camera_id: str, track_id: int) -> str | None:
    """Return an explicitly associated global identity; unmatched tracks return None."""
    clean_camera_id = _required_text(camera_id, "Camera ID")
    if isinstance(track_id, bool) or not isinstance(track_id, Integral) or track_id < 0:
        raise ValueError("Track ID must be a non-negative integer.")
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT global_id
            FROM cross_camera_associations
            WHERE camera_id = ? AND track_id = ?
            """,
            (clean_camera_id, int(track_id)),
        ).fetchone()
    return None if row is None else str(row["global_id"])


def list_cross_camera_associations() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT association_id, camera_id, track_id, global_id, confidence, timestamp
            FROM cross_camera_associations
            ORDER BY timestamp, association_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def set_zone_initial_occupancy(
    zone_id: str,
    initial_occupancy: int | None,
) -> dict:
    """Set a known baseline or explicitly mark a zone baseline as unknown."""
    clean_zone_id = _required_text(zone_id, "Zone ID")
    if initial_occupancy is None:
        status = "unknown"
        clean_initial_occupancy = None
    else:
        if (
            isinstance(initial_occupancy, bool)
            or not isinstance(initial_occupancy, Integral)
            or initial_occupancy < 0
        ):
            raise ValueError(
                "Initial occupancy must be a non-negative integer or None."
            )
        status = "known"
        clean_initial_occupancy = int(initial_occupancy)
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM zones WHERE zone_id = ?",
            (clean_zone_id,),
        ).fetchone() is None:
            raise ValueError(f"Zone '{clean_zone_id}' does not exist.")
        connection.execute(
            """
            INSERT INTO zone_initial_occupancy(
                zone_id, initial_occupancy, status, updated_at
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(zone_id) DO UPDATE SET
                initial_occupancy = excluded.initial_occupancy,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                clean_zone_id,
                clean_initial_occupancy,
                status,
                updated_at,
            ),
        )
        row = connection.execute(
            """
            SELECT zone_id, initial_occupancy, status, updated_at
            FROM zone_initial_occupancy
            WHERE zone_id = ?
            """,
            (clean_zone_id,),
        ).fetchone()
    return dict(row)


def get_zone_initial_occupancy(zone_id: str) -> dict | None:
    clean_zone_id = _required_text(zone_id, "Zone ID")
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT zone_id, initial_occupancy, status, updated_at
            FROM zone_initial_occupancy
            WHERE zone_id = ?
            """,
            (clean_zone_id,),
        ).fetchone()
    return None if row is None else dict(row)


def get_current_occupancy(
    zone_id: str | None = None,
    camera_id: str | None = None,
) -> int | None:
    """Return the latest valid or inconsistent occupancy snapshot, or None if unknown."""
    clauses = []
    parameters: list[object] = []
    if zone_id is not None:
        clauses.append("zone_id = ?")
        parameters.append(zone_id)
    if camera_id is not None:
        clauses.append("camera_id = ?")
        parameters.append(camera_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as connection:
        row = connection.execute(
            f"""
            SELECT occupancy, occupancy_status
            FROM occupancy_events
            {where}
            ORDER BY timestamp DESC, event_id DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()
    if row is None:
        if zone_id is not None:
            baseline = get_zone_initial_occupancy(zone_id)
            if baseline is None or baseline["status"] == "unknown":
                return None
            clauses = ["zone_id = ?"]
            parameters = [zone_id]
            if camera_id is not None:
                clauses.append("camera_id = ?")
                parameters.append(camera_id)
            with _connect() as connection:
                flow = connection.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(event_type = 'ENTRY'), 0) AS entries,
                        COALESCE(SUM(event_type = 'EXIT'), 0) AS exits
                    FROM person_events
                    WHERE {' AND '.join(clauses)}
                    """,
                    parameters,
                ).fetchone()
            occupancy = (
                int(baseline["initial_occupancy"])
                + int(flow["entries"])
                - int(flow["exits"])
            )
            return occupancy
        return None
    if (
        row["occupancy_status"] in ("unknown", "inconsistent")
        or row["occupancy"] is None
    ):
        return None
    return int(row["occupancy"])


def get_occupancy_history(
    *,
    zone_id: str | None = None,
    camera_id: str | None = None,
    door_id: str | None = None,
    session_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> pd.DataFrame:
    """Retrieve stored occupancy history using actual records only."""
    clauses = []
    parameters: list[object] = []
    if zone_id is not None:
        clauses.append("zone_id = ?")
        parameters.append(zone_id)
    if camera_id is not None:
        clauses.append("camera_id = ?")
        parameters.append(camera_id)
    if door_id is not None:
        clauses.append("door_id = ?")
        parameters.append(door_id)
    if session_id is not None:
        clauses.append("session_id = ?")
        parameters.append(session_id)
    if start_time is not None:
        clauses.append("timestamp >= ?")
        parameters.append(_normalize_timestamp(start_time))
    if end_time is not None:
        clauses.append("timestamp <= ?")
        parameters.append(_normalize_timestamp(end_time))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT timestamp, camera_id, camera_name, zone_id, door_id,
                   occupancy, occupancy AS current_occupancy,
                   entries, exits, occupancy_status,
                   total_in, total_out, source_signature, source_frame, session_id,
                   processing_config_signature
            FROM occupancy_events
            {where}
            ORDER BY timestamp, event_id
            """,
            parameters,
        ).fetchall()
    columns = [
        "timestamp",
        "camera_id",
        "camera_name",
        "zone_id",
        "door_id",
        "occupancy",
        "current_occupancy",
        "entries",
        "exits",
        "occupancy_status",
        "total_in",
        "total_out",
        "source_signature",
        "source_frame",
        "session_id",
    ]
    return pd.DataFrame.from_records([dict(row) for row in rows], columns=columns)


def get_entry_exit_summary(
    *,
    zone_id: str | None = None,
    camera_id: str | None = None,
    door_id: str | None = None,
    session_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> dict[str, int]:
    """Summarize stored entry and exit events or legacy occupancy deltas."""
    person_clauses = []
    person_parameters: list[object] = []
    occupancy_clauses = []
    occupancy_parameters: list[object] = []
    for column, value in (
        ("zone_id", zone_id),
        ("camera_id", camera_id),
        ("door_id", door_id),
        ("session_id", session_id),
    ):
        if value is not None:
            person_clauses.append(f"{column} = ?")
            person_parameters.append(value)
            if column != "door_id" or column == "door_id":
                occupancy_clauses.append(f"{column} = ?")
                occupancy_parameters.append(value)
    if start_time is not None:
        person_clauses.append("timestamp >= ?")
        person_parameters.append(_normalize_timestamp(start_time))
        occupancy_clauses.append("timestamp >= ?")
        occupancy_parameters.append(_normalize_timestamp(start_time))
    if end_time is not None:
        person_clauses.append("timestamp <= ?")
        person_parameters.append(_normalize_timestamp(end_time))
        occupancy_clauses.append("timestamp <= ?")
        occupancy_parameters.append(_normalize_timestamp(end_time))
    person_where = f"WHERE {' AND '.join(person_clauses)}" if person_clauses else ""
    occupancy_where = (
        f"WHERE {' AND '.join(occupancy_clauses)}" if occupancy_clauses else ""
    )
    with _connect() as connection:
        person_count = connection.execute(
            f"SELECT COUNT(*) AS count FROM person_events {person_where}",
            person_parameters,
        ).fetchone()["count"]
        if person_count:
            row = connection.execute(
                f"""
                SELECT
                    COALESCE(SUM(event_type = 'ENTRY'), 0) AS entries,
                    COALESCE(SUM(event_type = 'EXIT'), 0) AS exits
                FROM person_events
                {person_where}
                """,
                person_parameters,
            ).fetchone()
            return {"entries": int(row["entries"]), "exits": int(row["exits"])}
        row = connection.execute(
            f"""
            SELECT COALESCE(SUM(entries), 0) AS entries,
                   COALESCE(SUM(exits), 0) AS exits
            FROM occupancy_events
            {occupancy_where}
            """,
            occupancy_parameters,
        ).fetchone()
    return {"entries": int(row["entries"]), "exits": int(row["exits"])}


def get_peak_occupancy(
    *,
    zone_id: str | None = None,
    camera_id: str | None = None,
) -> dict[str, object | None]:
    clauses = []
    parameters: list[object] = []
    if zone_id is not None:
        clauses.append("zone_id = ?")
        parameters.append(zone_id)
    if camera_id is not None:
        clauses.append("camera_id = ?")
        parameters.append(camera_id)
    clauses.append("occupancy_status = 'valid'")
    clauses.append("occupancy IS NOT NULL")
    where = f"WHERE {' AND '.join(clauses)}"
    with _connect() as connection:
        row = connection.execute(
            f"""
            SELECT occupancy, timestamp, camera_id, zone_id
            FROM occupancy_events
            {where}
            ORDER BY occupancy DESC, timestamp DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()
    return None if row is None else dict(row)


def get_zone_statistics(zone_id: str | None = None) -> list[dict]:
    history = get_occupancy_history(zone_id=zone_id)
    if history.empty:
        return []
    result = []
    for zone, group in history.groupby("zone_id"):
        valid = group[
            (group["occupancy_status"] == "valid")
            & group["occupancy"].notna()
        ]
        result.append(
            {
                "zone_id": zone,
                "total_entries": int(group["entries"].fillna(0).sum()),
                "total_exits": int(group["exits"].fillna(0).sum()),
                "peak_occupancy": int(valid["occupancy"].max()) if not valid.empty else None,
            }
        )
    return result


def get_camera_statistics(camera_id: str | None = None) -> list[dict]:
    history = get_occupancy_history(camera_id=camera_id)
    if history.empty:
        return []
    result = []
    for camera, group in history.groupby("camera_id"):
        valid = group[
            (group["occupancy_status"] == "valid")
            & group["occupancy"].notna()
        ]
        result.append(
            {
                "camera_id": camera,
                "total_entries": int(group["entries"].fillna(0).sum()),
                "total_exits": int(group["exits"].fillna(0).sum()),
                "peak_occupancy": int(valid["occupancy"].max()) if not valid.empty else None,
            }
        )
    return result


def get_door_statistics(door_id: str | None = None) -> list[dict]:
    history = get_occupancy_history(door_id=door_id)
    if history.empty:
        return []
    result = []
    for door, group in history.groupby("door_id"):
        result.append(
            {
                "door_id": door,
                "total_entries": int(group["entries"].fillna(0).sum()),
                "total_exits": int(group["exits"].fillna(0).sum()),
            }
        )
    return result


def save_occupancy_snapshot(record: Mapping[str, object]) -> bool:
    """Store an occupancy snapshot using the existing occupancy_events history table."""
    return save_occupancy_record(record)


def get_person_events(
    *,
    zone_id: str | None = None,
    camera_id: str | None = None,
    door_id: str | None = None,
    session_id: str | None = None,
) -> list[dict]:
    clauses = []
    parameters: list[object] = []
    for column, value in (
        ("zone_id", zone_id),
        ("camera_id", camera_id),
        ("door_id", door_id),
        ("session_id", session_id),
    ):
        if value is not None:
            clauses.append(f"{column} = ?")
            parameters.append(value)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT event_id, timestamp, camera_id, zone_id, door_id,
                   track_id, global_id, event_type, session_id,
                   source_signature, source_frame, event_key
            FROM person_events
            {where}
            ORDER BY timestamp, event_id
            """,
            parameters,
        ).fetchall()
    events = []
    for row in rows:
        event = dict(row)
        event["source_frame_number"] = event.get("source_frame")
        events.append(event)
    return events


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
                   occupancy, entries, exits,
                   occupancy AS current_occupancy, occupancy_status,
                   total_in, total_out, source_signature, source_frame, session_id,
                   processing_config_signature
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


def _record_signed_integer(record: Mapping[str, object], key: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"Occupancy record '{key}' must be an integer.")
    return int(value)


def save_occupancy_record(record: Mapping[str, object]) -> bool:
    """Store a real count event with camera, zone, door, and timestamp context.

    Returns False when the exact video/frame event was already stored.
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
    occupancy_status = record.get("occupancy_status")
    if occupancy_status is None:
        occupancy_status = (
            "unknown"
            if occupancy_value is None
            else "inconsistent"
            if isinstance(occupancy_value, Integral) and occupancy_value < 0
            else "valid"
        )
    if occupancy_status not in ("unknown", "valid", "inconsistent"):
        raise ValueError("Occupancy status must be unknown, valid, or inconsistent.")
    if occupancy_value is None:
        if occupancy_status != "unknown":
            raise ValueError("Unknown occupancy status requires a null occupancy value.")
        clean_occupancy = None
    else:
        clean_occupancy = _record_signed_integer(
            {"occupancy": occupancy_value},
            "occupancy",
        )
        if occupancy_status == "unknown":
            raise ValueError("Unknown occupancy status requires a null occupancy value.")
        if occupancy_status == "valid" and clean_occupancy < 0:
            raise ValueError("Valid occupancy cannot be negative.")
        if occupancy_status == "inconsistent" and clean_occupancy >= 0:
            raise ValueError("Inconsistent occupancy must be negative.")
    values: dict[str, int | None] = {
        "occupancy": clean_occupancy,
        "entries": _record_integer(record, "entries"),
        "exits": _record_integer(record, "exits"),
    }
    total_in_value = record.get("total_in")
    total_out_value = record.get("total_out")
    if (total_in_value is None) != (total_out_value is None):
        raise ValueError("Occupancy records must include both total_in and total_out.")
    values["total_in"] = (
        None if total_in_value is None else _record_integer(record, "total_in")
    )
    values["total_out"] = (
        None if total_out_value is None else _record_integer(record, "total_out")
    )

    source_signature_value = record.get("source_signature")
    source_frame_value = record.get("source_frame")
    if source_signature_value is None and source_frame_value is not None:
        raise ValueError("A source frame requires a video signature.")
    if source_signature_value is not None:
        source_signature = _required_text(source_signature_value, "Video signature")
        source_frame = _record_integer(
            {"source_frame": source_frame_value},
            "source_frame",
        )
    else:
        source_signature = None
        source_frame = None

    timestamp_value = record.get("timestamp")
    timestamp = _normalize_timestamp(timestamp_value)
    session_id = record.get("session_id")
    if session_id is not None:
        session_id = _required_text(session_id, "Session ID")
    processing_config_signature = record.get("processing_config_signature")
    if processing_config_signature is not None:
        processing_config_signature = _required_text(
            processing_config_signature,
            "Processing config signature",
        )

    with _connect() as connection:
        if session_id is not None and connection.execute(
            "SELECT 1 FROM processing_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone() is None:
            raise ValueError(f"Processing session '{session_id}' does not exist.")
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO occupancy_events(
                timestamp, camera_id, camera_name, zone_id, door_id,
                occupancy, entries, exits, occupancy_status, total_in, total_out,
                source_signature, source_frame, session_id,
                processing_config_signature
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                occupancy_status,
                values["total_in"],
                values["total_out"],
                source_signature,
                source_frame,
                session_id,
                processing_config_signature,
            ),
        )
        if cursor.rowcount:
            return True

        if session_id is not None:
            existing = connection.execute(
                """
                SELECT camera_name, zone_id, door_id, occupancy, entries, exits,
                       occupancy_status, total_in, total_out, session_id,
                       processing_config_signature
                FROM occupancy_events
                WHERE session_id = ? AND camera_id = ?
                  AND source_signature = ? AND source_frame = ?
                """,
                (session_id, camera_id, source_signature, source_frame),
            ).fetchone()
        else:
            existing = connection.execute(
                """
                SELECT camera_name, zone_id, door_id, occupancy, entries, exits,
                       occupancy_status, total_in, total_out, session_id,
                       processing_config_signature
                FROM occupancy_events
                WHERE session_id IS NULL AND camera_id = ?
                  AND source_signature = ? AND source_frame = ?
                """,
                (camera_id, source_signature, source_frame),
            ).fetchone()
        if existing is None:
            raise RuntimeError("The occupancy event was not saved and no duplicate was found.")
        expected = (
            camera_name,
            zone_id,
            door_id,
            values["occupancy"],
            values["entries"],
            values["exits"],
            occupancy_status,
            values["total_in"],
            values["total_out"],
            session_id,
            processing_config_signature,
        )
        actual = tuple(existing[key] for key in (
            "camera_name",
            "zone_id",
            "door_id",
            "occupancy",
            "entries",
            "exits",
            "occupancy_status",
            "total_in",
            "total_out",
            "session_id",
            "processing_config_signature",
        ))
        if actual != expected:
            raise ValueError(
                "This video frame was already recorded with different counting results. "
                "No duplicate event was added."
            )
        return False
