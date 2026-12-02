"""NEURONEX campus dashboard.

The Streamlit shell, video upload, and YOLO person-detection loop live here.
Tracking and counting are used only when tracking.py and counting.py expose
the classes described in INTEGRATION_CONTRACT.md. Until then, the original
per-frame person detection keeps working.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import streamlit as st

import dashboard
import database
from detection import PersonDetector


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
        "integration_warning": None,
        "boxes_notice": None,
        "confidence": dashboard.DEFAULT_CONFIDENCE,
        "page": "Overview",
        "selected_camera_id": None,
        "show_demo_charts": True,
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


def create_runtime_processors() -> None:
    """Create tracker and counter objects when those classes exist.

    Missing classes are normal while the AI modules are still placeholders.
    A failure to construct one of them is reported and detection continues.
    """
    st.session_state.tracker = None
    st.session_state.counter = None
    st.session_state.integration_warning = None
    st.session_state.boxes_notice = None
    st.session_state.tracked_ids = None
    st.session_state.current_occupancy = None
    st.session_state.total_entries = None
    st.session_state.total_exits = None

    try:
        import tracking
    except Exception as error:
        st.session_state.integration_warning = f"Could not import tracking.py: {error}"
        tracking = None

    try:
        import counting
    except Exception as error:
        st.session_state.integration_warning = f"Could not import counting.py: {error}"
        counting = None

    if tracking is not None and hasattr(tracking, "PersonTracker"):
        try:
            st.session_state.tracker = tracking.PersonTracker()
        except Exception as error:
            st.session_state.integration_warning = (
                f"PersonTracker could not be created, so tracking was skipped: {error}"
            )

    if counting is not None and hasattr(counting, "OccupancyCounter"):
        try:
            st.session_state.counter = counting.OccupancyCounter()
        except Exception as error:
            st.session_state.integration_warning = (
                f"OccupancyCounter could not be created, so counting was skipped: {error}"
            )


def _require_count(stats: dict, key: str) -> int:
    if not isinstance(stats, dict) or key not in stats:
        raise TypeError(f"OccupancyCounter.update must return a dictionary with '{key}'.")
    value = stats[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"OccupancyCounter.update field '{key}' must be a number.")
    return int(value)


def apply_tracking_and_counting(detector: PersonDetector, annotated_frame, frame, detections):
    """Pass structured boxes to optional tracker and counter implementations.

    The annotated YOLO frame is returned unchanged when those modules are absent.
    """
    tracker = st.session_state.tracker
    if tracker is None or detections is None:
        return annotated_frame

    try:
        tracks = tracker.update(list(detections))
        if not isinstance(tracks, list):
            raise TypeError("PersonTracker.update must return a list of tracks.")
        st.session_state.tracked_ids = len(tracks)

        import tracking as tracking_module

        draw_tracks = getattr(tracking_module, "draw_tracks", None)
        if callable(draw_tracks):
            annotated_frame = draw_tracks(annotated_frame, tracks)

        counter = st.session_state.counter
        if counter is not None:
            frame_height, frame_width = frame.shape[:2]
            stats = counter.update(tracks, frame_width, frame_height)
            st.session_state.current_occupancy = _require_count(stats, "occupancy")
            st.session_state.total_entries = _require_count(stats, "entries")
            st.session_state.total_exits = _require_count(stats, "exits")
    except Exception as error:
        st.session_state.tracker = None
        st.session_state.counter = None
        st.session_state.tracked_ids = None
        st.session_state.integration_warning = (
            "Person detection is still running. Tracking and counting were stopped "
            f"for this video because their module raised an error: {error}"
        )
    return annotated_frame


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

    try:
        load_detector()
        release_capture()
        capture = cv2.VideoCapture(st.session_state.video_path)
        if not capture.isOpened():
            capture.release()
            raise ValueError("The video could not be opened for processing.")

        create_runtime_processors()
        st.session_state.capture = capture
        st.session_state.frame_count = 0
        st.session_state.current_people = 0
        st.session_state.total_detections = 0
        st.session_state.is_processing = True
        confidence = float(st.session_state.confidence)
        st.session_state.processing_status = f"Processing at {confidence:.0%} confidence"
    except Exception as error:
        release_capture()
        st.session_state.is_processing = False
        st.session_state.processing_status = "Unable to start processing"
        st.session_state.processing_error = str(error)


def process_next_frame(frame_slot, people_metric, total_metric, frames_metric, tracked_metric, status_slot) -> None:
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
            st.session_state.is_processing = False
            st.session_state.processing_status = "Processing complete"
            st.rerun(scope="app")

        confidence = float(st.session_state.confidence)
        detector = load_detector()
        detected = detector.detect_people(frame, confidence)
        if not isinstance(detected, tuple) or len(detected) not in (2, 3):
            raise RuntimeError(
                "detect_people must return (frame, count) or (frame, count, detections)."
            )

        annotated_frame, people_count = detected[0], detected[1]
        if len(detected) == 3:
            detections = detected[2]
        elif hasattr(detector, "last_detections"):
            detections = detector.last_detections
        else:
            detections = None
            if st.session_state.tracker is not None and st.session_state.boxes_notice is None:
                st.session_state.boxes_notice = (
                    "PersonTracker is available, but detection.py does not return structured boxes yet. "
                    "Tracking is waiting for that output. Person detection continues."
                )

        annotated_frame = apply_tracking_and_counting(detector, annotated_frame, frame, detections)
        display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        st.session_state.frame_count += 1
        st.session_state.current_people = int(people_count)
        st.session_state.total_detections += int(people_count)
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
        status_slot.markdown(f"**Status:** {st.session_state.processing_status}")
    except Exception as error:
        release_capture()
        st.session_state.is_processing = False
        st.session_state.processing_status = "Detection error"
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
        st.session_state.is_processing = False
        st.session_state.processing_status = "Processing stopped"
        status_slot.markdown(f"**Status:** {st.session_state.processing_status}")

    if st.session_state.processing_error:
        st.error(f"Could not process the video: {st.session_state.processing_error}")
    if st.session_state.integration_warning:
        st.warning(st.session_state.integration_warning)

    st.subheader("Person detection")
    st.caption(
        "People in the current frame is the number of person boxes in that frame. "
        "Total person detections adds those frame counts together. "
        "It is not a count of unique people. Confidence scores are printed on the boxes."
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
