"""NEURONEX campus dashboard and uploaded-video processing loop."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import streamlit as st

import counting
import dashboard
import database
from cross_camera import (
    CrossCameraDeduplicator,
    OccupancyManager,
    OccupancyValidator,
    ZoneManager,
)
from detection import DetectionResult, PersonDetector
from tracking import PersonTracker, TrackedPerson


def initialize_session_state() -> None:
    """Create session values once, without resetting work already in progress."""
    defaults = {
        "video_path": None,
        "video_signature": None,
        "video_name": None,
        "video_error": None,
        "uploader_key": 0,
        "uploader_attached": False,
        "processing_error": None,
        "capture": None,
        "is_processing": False,
        "processing_status": "Waiting for a video",
        "frame_count": 0,
        "current_people": 0,
        "total_detections": 0,
        "current_occupancy": None,
        "total_entries": None,
        "total_exits": None,
        "tracked_ids": None,
        "tracker": None,
        "counter": None,
        "camera_config": None,
        "processing_session_id": None,
        "cross_camera_deduplicator": None,
        "cross_camera_occupancy": None,
        "cross_camera_initial_occupancy": None,
        "zone_manager": None,
        "last_saved_entries": 0,
        "last_saved_exits": 0,
        "occupancy_warning": None,
        "replay_conflict_warning": None,
        "calibrate_starting_occupancy": False,
        "starting_occupancy": 0,
        "integration_warning": None,
        "boxes_notice": None,
        "confidence": dashboard.DEFAULT_CONFIDENCE,
        "page": "Overview",
        "selected_camera_id": None,
        "frame_refresh": dashboard.DEFAULT_FRAME_REFRESH,
        "video_source": dashboard.UPLOADED_SOURCE,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    st.session_state.cameras = database.list_cameras()
    camera_ids = {camera["camera_id"] for camera in st.session_state.cameras}
    if st.session_state.selected_camera_id not in camera_ids:
        st.session_state.selected_camera_id = None


@st.cache_resource
def load_detector() -> PersonDetector:
    """Load one YOLO model and reuse it across Streamlit reruns."""
    return PersonDetector(dashboard.MODEL_NAME)


def release_capture() -> None:
    """Release the open video file, if this session still holds one."""
    capture = st.session_state.get("capture")
    if capture is not None:
        capture.release()
        st.session_state.capture = None


def remove_video_file() -> None:
    """Delete the temporary copy of the uploaded video."""
    video_path = st.session_state.get("video_path")
    if not video_path:
        return
    try:
        os.remove(video_path)
    except FileNotFoundError:
        pass
    st.session_state.video_path = None


def reset_video_state() -> None:
    """Stop playback, delete the temp file, and clear detection totals."""
    release_capture()
    remove_video_file()
    st.session_state.video_signature = None
    st.session_state.video_name = None
    st.session_state.video_error = None
    st.session_state.processing_error = None
    st.session_state.is_processing = False
    st.session_state.frame_count = 0
    st.session_state.current_people = 0
    st.session_state.total_detections = 0
    st.session_state.current_occupancy = None
    st.session_state.total_entries = None
    st.session_state.total_exits = None
    st.session_state.tracked_ids = None
    st.session_state.tracker = None
    st.session_state.counter = None
    st.session_state.camera_config = None
    st.session_state.cross_camera_deduplicator = None
    st.session_state.cross_camera_occupancy = None
    st.session_state.cross_camera_initial_occupancy = None
    st.session_state.zone_manager = None
    if st.session_state.get("processing_session_id"):
        database.finish_processing_session(
            st.session_state.processing_session_id,
            "stopped",
        )
    st.session_state.processing_session_id = None
    st.session_state.last_saved_entries = 0
    st.session_state.last_saved_exits = 0
    st.session_state.occupancy_warning = None
    st.session_state.replay_conflict_warning = None
    st.session_state.replay_conflict_warning = None
    st.session_state.integration_warning = None
    st.session_state.boxes_notice = None
    st.session_state.processing_status = "Waiting for a video"


def save_and_validate_upload(uploaded_file) -> None:
    """Store an upload outside the project and confirm OpenCV can read a frame."""
    suffix = Path(uploaded_file.name).suffix.lower()
    video_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=suffix,
            prefix="neuronex_",
            delete=False,
        ) as temporary_video:
            temporary_video.write(uploaded_file.getvalue())
            video_path = temporary_video.name

        capture = cv2.VideoCapture(video_path)
        try:
            if not capture.isOpened():
                raise ValueError("OpenCV could not open this video.")
            has_frame, _ = capture.read()
            if not has_frame:
                raise ValueError("The uploaded video does not contain a readable frame.")
        finally:
            capture.release()

        st.session_state.video_path = video_path
        st.session_state.video_error = None
        st.session_state.processing_status = "Ready to start"
    except (OSError, ValueError, cv2.error) as error:
        if video_path:
            try:
                os.remove(video_path)
            except FileNotFoundError:
                pass
        st.session_state.video_path = None
        st.session_state.video_error = str(error)
        st.session_state.processing_status = "Invalid video"


def sync_uploaded_video(uploaded_file) -> None:
    """Validate a sidebar upload when the file changes, and clear it when removed."""
    attached = uploaded_file is not None
    if st.session_state.uploader_attached and not attached:
        reset_video_state()
        st.session_state.uploader_attached = False
        return

    st.session_state.uploader_attached = attached
    if uploaded_file is None:
        return

    suffix = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if suffix not in dashboard.SUPPORTED_VIDEO_TYPES:
        reset_video_state()
        st.session_state.uploader_attached = True
        st.session_state.video_error = "Choose an MP4, AVI, or MOV video file."
        st.session_state.processing_status = "Invalid video"
        return

    signature = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    if signature == st.session_state.video_signature:
        return

    reset_video_state()
    st.session_state.uploader_attached = True
    st.session_state.video_signature = signature
    st.session_state.video_name = uploaded_file.name
    save_and_validate_upload(uploaded_file)


def tracker_frame_rate(video_fps: float) -> int:
    """Use the source video's FPS when it is available, with a safe fallback."""
    try:
        fps = float(video_fps)
    except (TypeError, ValueError):
        return 30
    if not math.isfinite(fps) or fps <= 0:
        return 30
    return max(1, round(fps))


def pixel_counting_line(camera_config: dict, frame_width: int, frame_height: int):
    """Convert normalized saved line coordinates to this video's pixel space."""
    line = camera_config["counting_line"]
    return (
        (round(line["x1"] * (frame_width - 1)), round(line["y1"] * (frame_height - 1))),
        (round(line["x2"] * (frame_width - 1)), round(line["y2"] * (frame_height - 1))),
    )


def create_runtime_processors(
    frame_rate: int,
    frame_width: int,
    frame_height: int,
    camera_config: dict | None,
    initial_occupancy: int | None = None,
) -> None:
    """Create per-video ByteTrack and, when configured, line-counting state."""
    st.session_state.tracker = None
    st.session_state.counter = None
    st.session_state.camera_config = camera_config
    st.session_state.integration_warning = None
    st.session_state.boxes_notice = None
    st.session_state.tracked_ids = None
    st.session_state.current_occupancy = None
    st.session_state.total_entries = None
    st.session_state.total_exits = None
    st.session_state.last_saved_entries = 0
    st.session_state.last_saved_exits = 0
    st.session_state.occupancy_warning = None
    st.session_state.cross_camera_deduplicator = CrossCameraDeduplicator()
    st.session_state.cross_camera_occupancy = OccupancyManager()
    st.session_state.zone_manager = None

    effective_initial_occupancy = initial_occupancy
    if camera_config is not None:
        if effective_initial_occupancy is not None:
            database.set_zone_initial_occupancy(
                camera_config["zone_id"],
                effective_initial_occupancy,
            )
        else:
            baseline = database.get_zone_initial_occupancy(
                camera_config["zone_id"]
            )
            if baseline is not None and baseline["status"] == "known":
                effective_initial_occupancy = int(
                    baseline["initial_occupancy"]
                )
            else:
                database.set_zone_initial_occupancy(
                    camera_config["zone_id"],
                    None,
                )

        source_config = camera_config.get("source_config") or {}
        polygon = (
            source_config.get("zone_polygon")
            if isinstance(source_config, dict)
            else None
        )
        if isinstance(polygon, list) and len(polygon) >= 3:
            try:
                normalized_points = [
                    (float(point[0]), float(point[1]))
                    for point in polygon
                ]
                if all(
                    0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
                    for x, y in normalized_points
                ):
                    pixel_polygon = [
                        (
                            round(x * (frame_width - 1)),
                            round(y * (frame_height - 1)),
                        )
                        for x, y in normalized_points
                    ]
                    st.session_state.zone_manager = ZoneManager(
                        {
                            camera_config["camera_id"]: {
                                "zone_id": camera_config["zone_id"],
                                "polygon": pixel_polygon,
                            }
                        }
                    )
            except (TypeError, ValueError, IndexError):
                st.session_state.integration_warning = (
                    "Zone polygon configuration is invalid; zone transitions "
                    "will remain disabled."
                )

    st.session_state.cross_camera_initial_occupancy = effective_initial_occupancy

    for association in database.list_cross_camera_associations():
        confidence = association.get("confidence")
        if (
            confidence is not None
            and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or float(confidence) < 0.80
            )
        ):
            continue
        st.session_state.cross_camera_deduplicator.register_match(
            association["camera_id"],
            association["track_id"],
            association["global_id"],
        )

    if camera_config is not None:
        try:
            st.session_state.cross_camera_occupancy.calibrate_zone(
                camera_config["zone_id"],
                effective_initial_occupancy,
            ) if effective_initial_occupancy is not None else None
        except ValueError as error:
            st.session_state.integration_warning = str(error)
            st.session_state.cross_camera_occupancy = None

    try:
        st.session_state.tracker = PersonTracker(
            frame_rate=frame_rate,
            lost_track_buffer=max(1, frame_rate),
        )
    except (ImportError, RuntimeError, TypeError, ValueError) as error:
        st.session_state.integration_warning = (
            f"ByteTrack is unavailable; person detection will continue without tracking: {error}"
        )
        return

    if camera_config is None:
        st.session_state.integration_warning = (
            "Tracking is enabled. Select a saved camera profile with a zone, door, "
            "and counting line to enable entry/exit counts and occupancy."
        )
        return

    line_start, line_end = pixel_counting_line(
        camera_config,
        frame_width,
        frame_height,
    )
    entry_direction = (
        "positive"
        if camera_config["entry_direction"] == "A to B"
        else "negative"
    )
    try:
        st.session_state.counter = counting.LineCounter(
            line_start=line_start,
            line_end=line_end,
            entry_direction=entry_direction,
            deadband=max(1.0, min(frame_width, frame_height) * 0.01),
            initial_occupancy=effective_initial_occupancy,
        )
    except ValueError as error:
        st.session_state.integration_warning = (
            f"Tracking is enabled, but line counting could not start: {error}"
        )
        return

    st.session_state.current_occupancy = effective_initial_occupancy
    st.session_state.total_entries = 0
    st.session_state.total_exits = 0


def _require_count(
    stats: dict,
    key: str,
    *,
    allow_none: bool = False,
    allow_negative: bool = False,
) -> int | None:
    if not isinstance(stats, dict) or key not in stats:
        raise TypeError(f"LineCounter.update must return a dictionary with '{key}'.")
    value = stats[key]
    if allow_none and value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value < 0 and not allow_negative)
    ):
        constraint = "a number" if allow_negative else "a non-negative number"
        raise TypeError(f"LineCounter.update field '{key}' must be {constraint}.")
    return int(value)


def apply_tracking_and_counting(detections: DetectionResult) -> list[TrackedPerson]:
    """Update ByteTrack/LineCounter and persist only new crossing deltas."""
    tracker = st.session_state.tracker
    if tracker is None:
        return []

    try:
        tracks = tracker.update(detections)
        if not isinstance(tracks, list):
            raise TypeError("PersonTracker.update must return a list of tracks.")
        st.session_state.tracked_ids = len(tracks)
    except (RuntimeError, TypeError, ValueError) as error:
        st.session_state.tracker = None
        st.session_state.counter = None
        st.session_state.tracked_ids = None
        st.session_state.integration_warning = (
            f"Person detection continues, but tracking stopped because ByteTrack failed: {error}"
        )
        return []

    camera_config = st.session_state.camera_config
    zone_manager = getattr(st.session_state, "zone_manager", None)
    deduplicator = getattr(
        st.session_state,
        "cross_camera_deduplicator",
        None,
    )
    if (
        zone_manager is not None
        and camera_config is not None
        and isinstance(camera_config.get("source_config"), dict)
    ):
        targets = camera_config["source_config"].get(
            "zone_transition_targets"
        )
        if isinstance(targets, dict):
            source_signature = getattr(
                st.session_state,
                "video_signature",
                None,
            )
            frame_number = int(
                getattr(st.session_state, "frame_count", 0)
            )
            timestamp = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            for track in tracks:
                transition = zone_manager.update_position(
                    camera_config["camera_id"],
                    track.track_id,
                    track.center,
                )
                if not transition:
                    continue
                event_type = transition["event"]
                target_zone = targets.get(event_type)
                if not isinstance(target_zone, str) or not target_zone:
                    continue
                global_id = (
                    deduplicator.get_global_id(
                        camera_config["camera_id"],
                        track.track_id,
                    )
                    if deduplicator is not None
                    else None
                )
                if event_type == "ENTRY":
                    from_zone = None
                    to_zone = target_zone
                else:
                    from_zone = camera_config["zone_id"]
                    to_zone = target_zone
                database.save_zone_transition(
                    {
                        "camera_id": camera_config["camera_id"],
                        "track_id": track.track_id,
                        "global_id": global_id,
                        "from_zone_id": from_zone,
                        "to_zone_id": to_zone,
                        "session_id": getattr(
                            st.session_state,
                            "processing_session_id",
                            None,
                        ),
                        "timestamp": timestamp,
                        "event_key": (
                            f"{source_signature}:{frame_number}:"
                            f"{camera_config['camera_id']}:"
                            f"{track.track_id}:{event_type}"
                        ) if source_signature else None,
                    }
                )

    counter = st.session_state.counter
    camera_config = st.session_state.camera_config
    if counter is None or camera_config is None:
        return tracks

    try:
        stats = counter.update(tracks)
        occupancy = _require_count(
            stats,
            "current_occupancy",
            allow_none=True,
            allow_negative=True,
        )
        entries = _require_count(stats, "total_in")
        exits = _require_count(stats, "total_out")
        if entries is None or exits is None:
            raise TypeError("LineCounter.update must return numeric entry and exit totals.")
        occupancy_status = stats.get("occupancy_status")
        if occupancy_status not in ("unknown", "valid", "inconsistent"):
            raise TypeError("LineCounter.update returned an invalid occupancy status.")
    except (RuntimeError, TypeError, ValueError) as error:
        st.session_state.counter = None
        st.session_state.current_occupancy = None
        st.session_state.total_entries = None
        st.session_state.total_exits = None
        st.session_state.integration_warning = (
            f"Tracking continues, but line counting stopped because LineCounter failed: {error}"
        )
        return tracks

    st.session_state.current_occupancy = (
        None
        if occupancy_status == "inconsistent"
        else occupancy
    )
    st.session_state.total_entries = entries
    st.session_state.total_exits = exits
    st.session_state.occupancy_warning = (
        "Occupancy is inconsistent. More exits than the configured initial "
        "occupancy and recorded entries were detected. Verify the "
        "counting-line direction and initial occupancy baseline."
        if occupancy_status == "inconsistent"
        else None
    )
    entries_delta = entries - st.session_state.last_saved_entries
    exits_delta = exits - st.session_state.last_saved_exits
    if entries_delta or exits_delta:
        source_signature = getattr(st.session_state, "video_signature", None)
        try:
            database.save_occupancy_record(
                {
                    "camera_id": camera_config["camera_id"],
                    "camera_name": camera_config["camera_name"],
                    "zone_id": camera_config["zone_id"],
                    "door_id": camera_config["door_id"],
                    "entries": entries_delta,
                    "exits": exits_delta,
                    "current_occupancy": occupancy,
                    "occupancy_status": occupancy_status,
                    "total_in": entries,
                    "total_out": exits,
                    "source_signature": source_signature,
                    "source_frame": (
                        getattr(st.session_state, "frame_count", 0)
                        if source_signature
                        else None
                    ),
                    "session_id": getattr(
                        st.session_state,
                        "processing_session_id",
                        None,
                    ),
                    "processing_config_signature": hashlib.sha256(
                        json.dumps(
                            {
                                "camera_id": camera_config["camera_id"],
                                "counting_line": camera_config.get("counting_line"),
                                "entry_direction": camera_config.get("entry_direction"),
                                "exit_direction": camera_config.get("exit_direction"),
                                "confidence": camera_config.get("confidence"),
                                "initial_occupancy": getattr(
                                    st.session_state,
                                    "cross_camera_initial_occupancy",
                                    None,
                                ),
                            },
                            sort_keys=True,
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            )
        except ValueError as error:
            if "different counting results" in str(error):
                st.session_state.replay_conflict_warning = str(error)
                st.session_state.integration_warning = str(error)
            else:
                raise
        if source_signature:
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            frame_number = int(getattr(st.session_state, "frame_count", 0))
            session_id = getattr(st.session_state, "processing_session_id", None)
            crossing_events = counter.pop_events()
            deduplicator = getattr(
                st.session_state,
                "cross_camera_deduplicator",
                None,
            )
            occupancy_manager = getattr(
                st.session_state,
                "cross_camera_occupancy",
                None,
            )
            for index, crossing in enumerate(crossing_events):
                track_id = int(crossing["track_id"])
                event_type = str(crossing["event_type"])
                global_id = (
                    deduplicator.get_global_id(
                        camera_config["camera_id"],
                        track_id,
                    )
                    if deduplicator is not None
                    else None
                )
                event_key = (
                    f"{source_signature}:{frame_number}:"
                    f"{camera_config['camera_id']}:{track_id}:"
                    f"{event_type}:{index}"
                )
                database.save_entry_exit_event(
                    {
                        "camera_id": camera_config["camera_id"],
                        "zone_id": camera_config["zone_id"],
                        "door_id": camera_config["door_id"],
                        "track_id": track_id,
                        "global_id": global_id,
                        "event_type": event_type,
                        "timestamp": timestamp,
                        "session_id": session_id,
                        "source_signature": source_signature,
                        "source_frame": frame_number,
                        "event_key": event_key,
                    }
                )
                if occupancy_manager is not None and global_id:
                    occupancy_manager.process_event(
                        {
                            "event": event_type,
                            "zone": camera_config["zone_id"],
                        },
                        global_id,
                    )
                    initial_occupancy = getattr(
                        st.session_state,
                        "cross_camera_initial_occupancy",
                        None,
                    )
                    zone_statistics = occupancy_manager.get_statistics(
                        camera_config["zone_id"]
                    )
                    if (
                        initial_occupancy is not None
                        and zone_statistics["occupancy"] is not None
                    ):
                        validation = OccupancyValidator.validate(
                            initial_occupancy,
                            zone_statistics["entries"],
                            zone_statistics["exits"],
                            zone_statistics["occupancy"],
                        )
                        if not validation["valid"]:
                            st.session_state.occupancy_warning = (
                                "Cross-camera occupancy validation found an inconsistency."
                            )
        st.session_state.last_saved_entries = entries
        st.session_state.last_saved_exits = exits
    return tracks


def annotate_frame(
    frame,
    detections: DetectionResult,
    tracks: list[TrackedPerson],
    camera_config: dict | None,
):
    """Draw person confidence, track IDs, and the configured line on a frame."""
    annotated = frame.copy()
    frame_height, frame_width = annotated.shape[:2]
    thickness = max(1, round(min(frame_width, frame_height) / 400))
    font_scale = max(0.35, min(frame_width, frame_height) / 720)

    for box, confidence in zip(detections.boxes, detections.confidences):
        x1, y1, x2, y2 = (int(round(float(value))) for value in box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 100), thickness)
        cv2.putText(
            annotated,
            f"Person {float(confidence):.2f}",
            (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 220, 100),
            thickness,
            cv2.LINE_AA,
        )

    for track in tracks:
        x1, y1, x2, y2 = (int(round(value)) for value in track.bbox)
        cv2.putText(
            annotated,
            f"ID {track.track_id}",
            (x1, min(frame_height - 2, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 190, 0),
            thickness,
            cv2.LINE_AA,
        )

    if camera_config is not None:
        start, end = pixel_counting_line(camera_config, frame_width, frame_height)
        cv2.line(annotated, start, end, (0, 255, 255), thickness)
    return annotated


def start_processing() -> None:
    """Load the model, reset counts, and open the uploaded video at frame one."""
    st.session_state.processing_error = None
    if st.session_state.video_source != dashboard.UPLOADED_SOURCE:
        st.session_state.processing_error = "Only an uploaded video can be processed in this version."
        st.session_state.processing_status = "Unable to start processing"
        return
    if not st.session_state.video_path:
        st.session_state.processing_error = "Upload a video before starting processing."
        st.session_state.processing_status = "Unable to start processing"
        return

    capture = None
    try:
        release_capture()
        load_detector()
        capture = cv2.VideoCapture(st.session_state.video_path)
        if not capture.isOpened():
            capture.release()
            capture = None
            raise ValueError("The video could not be opened for processing.")

        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_width <= 0 or frame_height <= 0:
            capture.release()
            raise ValueError("The video does not report valid frame dimensions.")

        camera_id = st.session_state.get("selected_camera_id")
        camera_config = (
            database.get_camera_configuration(camera_id)
            if camera_id
            else None
        )
        session_record = database.start_processing_session(
            {
                "camera_id": camera_config["camera_id"] if camera_config else None,
                "zone_id": camera_config["zone_id"] if camera_config else None,
                "door_id": camera_config["door_id"] if camera_config else None,
                "source_type": "Uploaded Video",
                "source_signature": st.session_state.video_signature,
            }
        )
        st.session_state.processing_session_id = session_record["session_id"]
        create_runtime_processors(
            tracker_frame_rate(capture.get(cv2.CAP_PROP_FPS)),
            frame_width,
            frame_height,
            camera_config,
            (
                int(st.session_state.get("starting_occupancy", 0))
                if st.session_state.get("calibrate_starting_occupancy", False)
                else None
            ),
        )
        st.session_state.capture = capture
        st.session_state.frame_count = 0
        st.session_state.current_people = 0
        st.session_state.total_detections = 0
        st.session_state.is_processing = True
        confidence = float(st.session_state.confidence)
        st.session_state.processing_status = f"Processing at {confidence:.0%} confidence"
        capture = None
    except Exception as error:
        if capture is not None:
            capture.release()
        release_capture()
        st.session_state.is_processing = False
        st.session_state.processing_status = "Unable to start processing"
        st.session_state.processing_error = str(error)


def process_next_frame(
    frame_slot,
    people_metric,
    total_metric,
    frames_metric,
    tracked_metric,
    entries_metric,
    exits_metric,
    occupancy_metric,
    status_slot,
) -> None:
    """Read one frame, draw person detections, and refresh the live metrics."""
    capture = st.session_state.capture
    if capture is None:
        st.session_state.is_processing = False
        st.session_state.processing_status = "Processing stopped"
        st.rerun(scope="app")

    try:
        has_frame, frame = capture.read()
        if not has_frame:
            release_capture()
            if st.session_state.processing_session_id:
                database.finish_processing_session(
                    st.session_state.processing_session_id,
                    "completed",
                )
                st.session_state.processing_session_id = None
            st.session_state.is_processing = False
            st.session_state.processing_status = "Processing complete"
            st.rerun(scope="app")

        confidence = float(st.session_state.confidence)
        detector = load_detector()
        detections = detector.detect(frame, confidence_threshold=confidence)
        st.session_state.frame_count += 1
        tracks = apply_tracking_and_counting(detections)
        annotated_frame = annotate_frame(
            frame,
            detections,
            tracks,
            st.session_state.camera_config,
        )
        display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        st.session_state.current_people = len(detections.boxes)
        st.session_state.total_detections += len(detections.boxes)
        st.session_state.processing_status = "Processing video"

        frame_slot.image(display_frame, channels="RGB", use_container_width=True)
        people_metric.metric("People in current frame", st.session_state.current_people)
        total_metric.metric("Total person detections", st.session_state.total_detections)
        frames_metric.metric("Frames processed", st.session_state.frame_count)
        if tracked_metric is not None:
            tracked_metric.metric(
                "Tracked IDs in frame",
                dashboard.format_count(st.session_state.tracked_ids),
            )
        entries_metric.metric(
            "Entries in this clip",
            dashboard.format_count(st.session_state.total_entries),
        )
        exits_metric.metric(
            "Exits in this clip",
            dashboard.format_count(st.session_state.total_exits),
        )
        occupancy_metric.metric(
            "Occupancy estimate",
            dashboard.format_count(st.session_state.current_occupancy),
        )
        status_slot.markdown(f"**Status:** {st.session_state.processing_status}")
    except Exception as error:
        release_capture()
        if st.session_state.processing_session_id:
            database.finish_processing_session(
                st.session_state.processing_session_id,
                "error",
            )
            st.session_state.processing_session_id = None
        st.session_state.is_processing = False
        st.session_state.processing_status = "Processing error"
        st.session_state.processing_error = str(error)
        st.rerun(scope="app")


def render_live_monitoring() -> None:
    """Uploaded-video detection page. Webcam and CCTV are shown as unavailable."""
    st.header("Live Monitoring")
    st.caption(
        "Run YOLOv8n person detection on an uploaded campus video. "
        "Start Processing and Stop Processing control that file only."
    )
    source = dashboard.render_source_selector()
    dashboard.render_live_context()

    if st.session_state.video_error:
        st.error(f"Video validation failed: {st.session_state.video_error}")
    elif st.session_state.video_path and st.session_state.video_name:
        st.success(f"Uploaded video ready: {st.session_state.video_name}")
    else:
        st.info("Upload an MP4, AVI, or MOV file from the sidebar, then start processing.")

    with st.expander("Starting occupancy calibration (optional)"):
        st.checkbox(
            "I have manually counted the people present at the start of this clip",
            key="calibrate_starting_occupancy",
        )
        st.number_input(
            "People present at clip start",
            min_value=0,
            step=1,
            key="starting_occupancy",
            disabled=not st.session_state.calibrate_starting_occupancy,
        )
        st.caption(
            "If unchecked, occupancy remains unknown while entry and exit events are still "
            "recorded. A negative result from a calibrated baseline is marked inconsistent "
            "instead of being clamped."
        )
        if st.session_state.camera_config is not None:
            baseline = database.get_zone_initial_occupancy(
                st.session_state.camera_config["zone_id"]
            )
            if baseline is not None and baseline["status"] == "known":
                st.caption(
                    f"Persistent baseline: {baseline['initial_occupancy']} "
                    "people for this zone."
                )
            else:
                st.caption(
                    "Persistent baseline: unknown. Occupancy is N/A."
                )

    start_column, stop_column, status_column = st.columns([1, 1, 3])
    can_start = bool(st.session_state.video_path) and source == dashboard.UPLOADED_SOURCE
    with start_column:
        start_clicked = st.button(
            "Start Processing",
            type="primary",
            disabled=not can_start or st.session_state.is_processing,
            use_container_width=True,
        )
    with stop_column:
        stop_clicked = st.button(
            "Stop Processing",
            disabled=not st.session_state.is_processing,
            use_container_width=True,
        )
    with status_column:
        status_slot = st.empty()
        status_slot.markdown(f"**Status:** {st.session_state.processing_status}")

    if start_clicked:
        start_processing()
    if stop_clicked:
        release_capture()
        if st.session_state.processing_session_id:
            database.finish_processing_session(
                st.session_state.processing_session_id,
                "stopped",
            )
            st.session_state.processing_session_id = None
        st.session_state.is_processing = False
        st.session_state.processing_status = "Processing stopped"
        status_slot.markdown(f"**Status:** {st.session_state.processing_status}")

    if st.session_state.processing_error:
        st.error(f"Could not process the video: {st.session_state.processing_error}")
    if st.session_state.integration_warning:
        st.warning(st.session_state.integration_warning)
    if st.session_state.occupancy_warning:
        st.warning(st.session_state.occupancy_warning)

    st.subheader("Person detection")
    st.caption(
        "People in the current frame is the number of person boxes in that frame. "
        "Total person detections adds those frame counts together. "
        "It is not a count of unique people. Confidence scores are printed on the boxes."
    )
    st.caption(
        "Entry and exit values are scoped to this uploaded clip and selected saved camera profile. "
        "Occupancy is N/A until a starting count is manually calibrated. Reprocessing the same "
        "video is idempotent by camera and source frame; conflicting results are reported rather "
        "than duplicated. Independent cameras are not globally deduplicated."
    )
    frame_slot = st.empty()
    show_tracks = dashboard.module_flags()["tracking"] or st.session_state.tracked_ids is not None
    if show_tracks:
        people_column, total_column, frames_column, tracked_column = st.columns(4)
        tracked_metric = tracked_column.empty()
        tracked_metric.metric("Tracked IDs in frame", dashboard.format_count(st.session_state.tracked_ids))
    else:
        people_column, total_column, frames_column = st.columns(3)
        tracked_metric = None

    people_metric = people_column.empty()
    total_metric = total_column.empty()
    frames_metric = frames_column.empty()
    people_metric.metric("People in current frame", st.session_state.current_people)
    total_metric.metric("Total person detections", st.session_state.total_detections)
    frames_metric.metric("Frames processed", st.session_state.frame_count)

    entries_column, exits_column, occupancy_column = st.columns(3)
    entries_metric = entries_column.empty()
    exits_metric = exits_column.empty()
    occupancy_metric = occupancy_column.empty()
    entries_metric.metric(
        "Entries in this clip",
        dashboard.format_count(st.session_state.total_entries),
    )
    exits_metric.metric(
        "Exits in this clip",
        dashboard.format_count(st.session_state.total_exits),
    )
    occupancy_metric.metric(
        "Occupancy estimate",
        dashboard.format_count(st.session_state.current_occupancy),
    )

    if not st.session_state.is_processing and not st.session_state.video_path:
        frame_slot.info("The processed frames will appear here after you start an uploaded video.")

    if st.session_state.is_processing:
        interval = float(st.session_state.frame_refresh)

        @st.fragment(run_every=interval)
        def video_frame() -> None:
            if st.session_state.is_processing:
                process_next_frame(
                    frame_slot,
                    people_metric,
                    total_metric,
                    frames_metric,
                    tracked_metric,
                    entries_metric,
                    exits_metric,
                    occupancy_metric,
                    status_slot,
                )

        video_frame()


def main() -> None:
    st.set_page_config(
        page_title="NEURONEX – Campus Vision AI",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_session_state()
    dashboard.apply_theme()

    _page, uploaded_file, clear_clicked = dashboard.render_sidebar()
    if clear_clicked:
        reset_video_state()
        st.session_state.uploader_key += 1
        st.session_state.uploader_attached = False
        st.rerun()

    sync_uploaded_video(uploaded_file)
    page = st.session_state.page

    if page == "Overview":
        dashboard.render_overview()
    elif page == "Live Monitoring":
        render_live_monitoring()
    elif page == "Analytics":
        dashboard.render_analytics()
    elif page == "Camera Management":
        dashboard.render_cameras()
    elif page == "Reports":
        dashboard.render_reports()
    elif page == "Settings":
        dashboard.render_settings()
    else:
        st.error("That page is not available.")
        dashboard.render_overview()


if __name__ == "__main__":
    main()
