"""Streamlit layout for the NEURONEX campus dashboard.

This module draws the interface. Video decoding and YOLO inference stay in
app.py. Chart math lives in visualization.py, and report tables live in
reports.py.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import database
import reports
import visualization

MODEL_NAME = "yolov8n.pt"
PERSON_CLASS_ID = 0
SUPPORTED_VIDEO_TYPES = ["mp4", "avi", "mov"]
DEFAULT_CONFIDENCE = 0.45
CONFIDENCE_MIN = 0.10
CONFIDENCE_MAX = 0.95
CONFIDENCE_STEP = 0.05
DEFAULT_FRAME_REFRESH = 0.1

NAV_PAGES = [
    "Overview",
    "Live Monitoring",
    "Analytics",
    "Camera Management",
    "Reports",
    "Settings",
]
CAMERA_STATUSES = list(database.CAMERA_STATUSES)
CAMERA_SOURCE_TYPES = list(database.CAMERA_SOURCE_TYPES)
UPLOADED_SOURCE = "Uploaded video"
FUTURE_SOURCES = ["Webcam", "CCTV stream"]

TAGLINE = (
    "Intelligent Campus Surveillance | Real-Time Occupancy | AI-Powered Monitoring"
)


def apply_theme() -> None:
    """Apply the dark surveillance-dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(1100px 420px at 8% -10%, rgba(36, 92, 138, 0.28), transparent 55%),
                #0e1117;
        }
        section[data-testid="stSidebar"] {
            background-color: #12161d;
            border-right: 1px solid #2a3548;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.4rem;
            max-width: 1180px;
        }
        .nx-logo {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            margin: 0.2rem 0 0.15rem 0;
            color: #f4f7fb;
        }
        .nx-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin: 0;
            color: #f4f7fb;
        }
        .nx-subtitle {
            color: #b7c3d6;
            margin: 0.35rem 0 0.8rem 0;
            font-size: 1.02rem;
        }
        .nx-card {
            background: #171c25;
            border: 1px solid #2c384c;
            border-radius: 12px;
            padding: 16px 18px 14px 18px;
            min-height: 132px;
        }
        .nx-kicker {
            color: #93a4bd;
            font-size: 0.74rem;
            letter-spacing: 0.08em;
            margin: 0;
        }
        .nx-value {
            color: #f4f7fb;
            font-size: 2rem;
            font-weight: 680;
            line-height: 1.15;
            margin: 8px 0 6px 0;
        }
        .nx-detail {
            color: #8b9bb3;
            font-size: 0.86rem;
            margin: 0;
        }
        .nx-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            margin-right: 8px;
            border: 1px solid transparent;
        }
        .nx-ok { color: #d9ffe9; background: #163528; border-color: #2f7a52; }
        .nx-run { color: #dff6ff; background: #143246; border-color: #2f6f91; }
        .nx-idle { color: #fff4d6; background: #3a3114; border-color: #8a7030; }
        .nx-error { color: #ffe1dc; background: #3d1d1c; border-color: #8d4038; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def activity_status() -> str:
    """Return Processing, Idle, or Error for the current session."""
    if st.session_state.video_error or st.session_state.processing_error:
        return "Error"
    if st.session_state.is_processing:
        return "Processing"
    return "Idle"


def health_status() -> str:
    """Return System Online unless the current session has an error."""
    if activity_status() == "Error":
        return "Error"
    return "System Online"


def _pill(label: str) -> str:
    kind = {
        "System Online": "ok",
        "Processing": "run",
        "Idle": "idle",
        "Error": "error",
    }[label]
    return f'<span class="nx-pill nx-{kind}">{html.escape(label)}</span>'


def render_status_pills() -> None:
    """Show whether the app is up and whether a video is being processed."""
    st.markdown(
        _pill(health_status()) + _pill(activity_status()),
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[tuple[str, str, str]]) -> None:
    """Draw equal metric cards. Values must already be display text."""
    columns = st.columns(len(cards))
    for column, (label, value, detail) in zip(columns, cards):
        with column:
            st.markdown(
                (
                    '<div class="nx-card">'
                    f'<p class="nx-kicker">{html.escape(label)}</p>'
                    f'<p class="nx-value">{html.escape(value)}</p>'
                    f'<p class="nx-detail">{html.escape(detail)}</p>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def format_count(value: int | None) -> str:
    """Show a real count, or N/A when the producing module is not connected."""
    if value is None:
        return "N/A"
    return str(int(value))


def selected_camera() -> dict | None:
    """Return the camera configuration chosen in the sidebar, if any."""
    selected_id = st.session_state.get("selected_camera_id")
    for camera in st.session_state.cameras:
        if camera["camera_id"] == selected_id:
            return camera
    return None


def active_camera_count() -> int:
    """Count configurations marked Active. This is not a live hardware count."""
    return sum(1 for camera in st.session_state.cameras if camera["status"] == "Active")


def module_flags() -> dict[str, bool]:
    """Check which teammate classes exist without running a model."""
    import counting
    import detection
    import tracking

    return {
        "detection": hasattr(detection, "PersonDetector"),
        "tracking": hasattr(tracking, "PersonTracker"),
        "counting": hasattr(counting, "OccupancyCounter"),
    }


def _camera_choices() -> list[str]:
    return [camera["camera_id"] for camera in st.session_state.cameras]





def render_sidebar() -> tuple[str, object, bool]:
    """Draw navigation and the controls that apply on every page.

    Returns the selected page, the uploaded file object (or None), and
    whether the user asked to clear the upload.
    """
    with st.sidebar:
        st.markdown('<p class="nx-logo">NEURONEX</p>', unsafe_allow_html=True)
        st.caption(TAGLINE)
        st.divider()

        st.markdown("**Navigate**")
        page = st.radio(
            "Dashboard pages",
            NAV_PAGES,
            key="page",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Camera**")
        camera_ids = _camera_choices()
        if not camera_ids:
            st.selectbox("Camera", ["No cameras configured"], disabled=True)
            st.caption("Add a camera on the Camera Management page. Hardware is not connected.")
        else:
            if st.session_state.get("selected_camera_id") not in camera_ids:
                st.session_state.selected_camera_id = camera_ids[0]
            st.selectbox(
                "Camera",
                camera_ids,
                key="selected_camera_id",
            )
            st.caption("This selects a saved configuration. It does not open a camera feed.")

        st.divider()
        st.markdown("**Detection**")
        st.slider(
            "Detection confidence",
            min_value=CONFIDENCE_MIN,
            max_value=CONFIDENCE_MAX,
            step=CONFIDENCE_STEP,
            key="confidence",
            help="Person detections below this confidence are ignored. The model uses YOLO class 0.",
        )

        st.divider()
        st.markdown("**Video upload**")
        uploaded_file = st.file_uploader(
            "Upload an MP4, AVI, or MOV file",
            type=SUPPORTED_VIDEO_TYPES,
            key=f"video_uploader_{st.session_state.uploader_key}",
            help="The file is processed locally. It is not treated as a live CCTV feed.",
        )
        clear_clicked = st.button(
            "Clear uploaded video",
            use_container_width=True,
            disabled=not st.session_state.video_path and not st.session_state.video_error,
        )
        if st.session_state.video_path and st.session_state.video_name:
            st.caption(f"Loaded: {st.session_state.video_name}")
        elif st.session_state.video_error:
            st.caption("The last upload could not be used.")

        st.divider()
        st.markdown("**Application status**")
        render_status_pills()
        st.caption(st.session_state.processing_status)

    return page, uploaded_file, clear_clicked


def render_overview() -> None:
    """Landing page with occupancy KPIs and the current detection session."""
    st.markdown(
        '<p class="nx-title">NEURONEX CAMPUS VISION AI</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="nx-subtitle">Smart Campus Monitoring and Occupancy Analytics</p>',
        unsafe_allow_html=True,
    )
    render_status_pills()
    st.caption(TAGLINE)
    st.write("")

    occupancy_detail = "Waiting for the counting module"
    if st.session_state.current_occupancy is not None:
        occupancy_detail = "Reported by the counting module for this video"

    entries_detail = "Waiting for the counting module"
    exits_detail = "Waiting for the counting module"
    if st.session_state.total_entries is not None:
        entries_detail = "Cumulative entries reported for this processing run"
    if st.session_state.total_exits is not None:
        exits_detail = "Cumulative exits reported for this processing run"

    render_kpi_row(
        [
            ("CURRENT OCCUPANCY", format_count(st.session_state.current_occupancy), occupancy_detail),
            ("TOTAL ENTRIES", format_count(st.session_state.total_entries), entries_detail),
            ("TOTAL EXITS", format_count(st.session_state.total_exits), exits_detail),
            (
                "ACTIVE CAMERAS",
                str(active_camera_count()),
                "Marked Active in Camera Management. No hardware is connected.",
            ),
        ]
    )

    st.write("")
    session_column, module_column = st.columns(2)
    with session_column:
        with st.container(border=True):
            st.markdown("**This session's person detection**")
            st.caption(
                "These values come from YOLO detections on the uploaded video. "
                "Total person detections adds every frame together, so it is not "
                "the number of unique people and it is not campus occupancy."
            )
            current, total, frames = st.columns(3)
            current.metric("People in last frame", st.session_state.current_people)
            total.metric("Total person detections", st.session_state.total_detections)
            frames.metric("Frames processed", st.session_state.frame_count)

    with module_column:
        with st.container(border=True):
            st.markdown("**Integration status**")
            flags = module_flags()
            st.write(
                "Detection: connected — YOLOv8n person detection"
                if flags["detection"]
                else "Detection: PersonDetector was not found"
            )
            st.write(
                "Tracking: PersonTracker is available"
                if flags["tracking"]
                else "Tracking: waiting for PersonTracker in tracking.py"
            )
            st.write(
                "Counting: OccupancyCounter is available"
                if flags["counting"]
                else "Counting: waiting for OccupancyCounter in counting.py"
            )
            st.write(f"Database: {database.connection_status()['detail']}")

    if st.session_state.boxes_notice:
        st.info(st.session_state.boxes_notice)
    if st.session_state.integration_warning:
        st.warning(st.session_state.integration_warning)

    camera = selected_camera()
    if camera is None:
        st.caption(
            "No camera configuration is selected. Open Live Monitoring to process an uploaded video, "
            "or add cameras under Camera Management."
        )
    else:
        st.caption(
            f"Selected configuration: {camera['camera_id']} · {camera['name']} · {camera['location']}. "
            f"Status: {camera['status']}. Last active: {camera['last_active']}."
        )


def render_source_selector() -> str:
    """Let the user see future sources without starting a fake live feed."""
    source = st.radio(
        "Video source",
        [UPLOADED_SOURCE, *FUTURE_SOURCES],
        key="video_source",
        horizontal=True,
    )
    if source != UPLOADED_SOURCE:
        st.info(
            f"{source} monitoring is not available in this version. "
            "Upload an MP4, AVI, or MOV file from the sidebar to run person detection. "
            "An uploaded file is recorded footage, not a live CCTV or webcam feed. "
            "A later version can pass webcam or stream frames into the same per-frame detector."
        )
    else:
        st.caption(
            "Source: uploaded video file. Bounding boxes and confidence scores are drawn by YOLOv8n. "
            "This page does not claim the file is a live camera."
        )
    return source


def render_live_context() -> None:
    """Explain which camera configuration is selected while a file is processed."""
    camera = selected_camera()
    if camera is None:
        st.caption("No camera configuration is selected. Processing still runs on the uploaded file.")
        return
    st.caption(
        f"Camera configuration in view: {camera['camera_id']} · {camera['name']} "
        f"({camera['location']}). The picture below is the uploaded file, not a feed from this camera."
    )


def render_analytics() -> None:
    """Show measured charts when history exists, otherwise a labelled demo."""
    st.header("Analytics")
    st.caption("Occupancy trends, entry and exit flow, peak times, and camera distribution.")
    status = database.connection_status()
    history = database.fetch_occupancy_history()

    if history.empty:
        st.info(
            f"{status['detail']} Charts on this page stay empty until counting results "
            "are stored. Demo charts, when enabled, are a separate preview and are not "
            "mixed with detection results."
        )
    else:
        st.subheader("Campus records")
        _render_measured_analytics(history)
        st.caption("Demo charts stay hidden once measured records are available.")
        return

    if not st.session_state.show_demo_charts:
        st.caption("The demo preview is turned off. Enable it under Settings if you want sample charts.")
        return

    st.warning(
        "DEMO DATA. The date 1 April 2026 and every number in this section are fictional. "
        "They are not this session's YOLO counts and they are not campus measurements."
    )
    figures = visualization.demo_figures()
    for figure in figures.values():
        if figure.layout.meta.get("data_source") != visualization.DEMO_SOURCE:
            st.error("A demo chart was not labelled. It was not displayed.")
            return

    summary = reports.summarize_history(visualization.demo_occupancy_frame().drop(columns=["data_source"]))
    # The demo frame is refused if data_source remains. The dropped copy is still
    # fictional, so it is shown only inside this labelled section and never exported.
    _render_peak_block(summary, demo=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(figures["occupancy"], use_container_width=True)
        st.plotly_chart(figures["hourly"], use_container_width=True)
    with right:
        st.plotly_chart(figures["flow"], use_container_width=True)
        st.plotly_chart(figures["cameras"], use_container_width=True)


def _render_measured_analytics(history: pd.DataFrame) -> None:
    try:
        figures = visualization.charts_from_history(history)
        summary = reports.summarize_history(history)
        daily = reports.build_daily_summary(history)
        cameras = reports.build_camera_statistics(history)
    except ValueError as error:
        st.error(f"Measured history could not be charted: {error}")
        return

    _render_peak_block(summary, demo=False)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(figures["occupancy"], use_container_width=True)
        st.plotly_chart(figures["hourly"], use_container_width=True)
    with right:
        if "flow" in figures:
            st.plotly_chart(figures["flow"], use_container_width=True)
        else:
            st.info("Entry and exit columns are not in the history table yet.")
        if "cameras" in figures:
            st.plotly_chart(figures["cameras"], use_container_width=True)
        else:
            st.info("Camera names are not in the history table yet.")

    if daily is not None:
        st.markdown("**Daily occupancy summary**")
        st.dataframe(daily, use_container_width=True, hide_index=True)
    if cameras is not None:
        st.markdown("**Camera-wise statistics**")
        st.dataframe(cameras, use_container_width=True, hide_index=True)


def _render_peak_block(summary: dict | None, *, demo: bool) -> None:
    if summary is None:
        st.info("Peak occupancy is unavailable until history contains rows.")
        return
    heading = "Peak occupancy (DEMO DATA)" if demo else "Peak occupancy"
    st.markdown(f"**{heading}**")
    render_kpi_row(
        [
            ("MAXIMUM OCCUPANCY", str(summary["peak_occupancy"]), "Highest people-present value in this series"),
            ("TIME OF PEAK", summary["peak_time"], "Timestamp of that maximum"),
            ("AVERAGE OCCUPANCY", str(summary["average_occupancy"]), "Average people present across the series"),
        ]
    )
    st.write("")


def _camera_form_fields(
    zones: list[dict],
    key_prefix: str,
    camera: dict | None = None,
) -> dict:
    """Render the common registration/edit fields inside a Streamlit form."""
    current = camera or {}
    zone_ids = [zone["zone_id"] for zone in zones]
    zone_names = {zone["zone_id"]: zone["name"] for zone in zones}
    current_zone = current.get("zone_id")
    zone_index = zone_ids.index(current_zone) if current_zone in zone_ids else 0
    source_type = current.get("source_type", CAMERA_SOURCE_TYPES[0])
    source_index = CAMERA_SOURCE_TYPES.index(source_type)
    status = current.get("status", "Active")
    status_index = CAMERA_STATUSES.index(status)
    source_config = json.dumps(current.get("source_config", {}), indent=2)
    counting_line = current.get("counting_line") or {
        "x1": 0.5,
        "y1": 0.1,
        "x2": 0.5,
        "y2": 0.9,
    }

    name = st.text_input(
        "Camera name",
        value=current.get("name", ""),
        max_chars=60,
        key=f"{key_prefix}_name",
    )
    location = st.text_input(
        "Camera location",
        value=current.get("location", ""),
        max_chars=100,
        key=f"{key_prefix}_location",
    )
    zone_id = st.selectbox(
        "Assigned zone",
        zone_ids,
        index=zone_index,
        format_func=lambda value: f"{value} · {zone_names[value]}",
        key=f"{key_prefix}_zone",
    )
    door_id = st.text_input(
        "Assigned door ID",
        value=current.get("door_id", ""),
        max_chars=60,
        key=f"{key_prefix}_door",
    )
    source_type = st.selectbox(
        "Camera source type",
        CAMERA_SOURCE_TYPES,
        index=source_index,
        key=f"{key_prefix}_source_type",
    )
    source_config = st.text_area(
        "Camera source configuration (JSON object)",
        value=source_config,
        height=100,
        help=(
            'Example: {"device_index": 0} for a webcam or '
            '{"stream_url": "rtsp://..."} for a stream. Stored only; '
            "this page does not open or test any source. Do not include passwords."
        ),
        key=f"{key_prefix}_source_config",
    )
    status = st.selectbox(
        "Configuration status",
        CAMERA_STATUSES,
        index=status_index,
        key=f"{key_prefix}_status",
        help="Active is an administrative setting; it does not mean the camera is connected.",
    )

    st.caption(
        "Counting-line coordinates are normalized to the video frame: (0, 0) is top-left "
        "and (1, 1) is bottom-right. A and B label the configured line endpoints."
    )
    coordinate_columns = st.columns(4)
    coordinates = {}
    for column, coordinate, label in zip(
        coordinate_columns,
        ("x1", "y1", "x2", "y2"),
        ("A · X", "A · Y", "B · X", "B · Y"),
    ):
        with column:
            coordinates[coordinate] = st.number_input(
                label,
                min_value=0.0,
                max_value=1.0,
                value=float(counting_line[coordinate]),
                step=0.01,
                format="%.2f",
                key=f"{key_prefix}_{coordinate}",
            )

    direction_columns = st.columns(2)
    with direction_columns[0]:
        entry_direction = st.selectbox(
            "Entry direction",
            database.DIRECTION_OPTIONS,
            index=database.DIRECTION_OPTIONS.index(
                current.get("entry_direction", database.DIRECTION_OPTIONS[0])
            ),
            key=f"{key_prefix}_entry_direction",
        )
    with direction_columns[1]:
        exit_direction = st.selectbox(
            "Exit direction",
            database.DIRECTION_OPTIONS,
            index=database.DIRECTION_OPTIONS.index(
                current.get("exit_direction", database.DIRECTION_OPTIONS[1])
            ),
            key=f"{key_prefix}_exit_direction",
        )

    confidence = st.slider(
        "Detection confidence",
        min_value=CONFIDENCE_MIN,
        max_value=CONFIDENCE_MAX,
        value=float(current.get("confidence", DEFAULT_CONFIDENCE)),
        step=CONFIDENCE_STEP,
        key=f"{key_prefix}_confidence",
    )

    return {
        "name": name,
        "location": location,
        "zone_id": zone_id,
        "door_id": door_id,
        "source_type": source_type,
        "source_config_text": source_config,
        "status": status,
        "counting_line": coordinates,
        "entry_direction": entry_direction,
        "exit_direction": exit_direction,
        "confidence": confidence,
    }


def _camera_form_payload(values: dict) -> dict:
    try:
        source_config = json.loads(values["source_config_text"])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Source configuration must be valid JSON (line {error.lineno}, column {error.colno})."
        ) from error
    if not isinstance(source_config, dict):
        raise ValueError("Source configuration must be a JSON object.")

    return {
        **{key: value for key, value in values.items() if key != "source_config_text"},
        "source_config": source_config,
    }


def _show_zone_table(zones: list[dict], cameras: list[dict]) -> None:
    if not zones:
        st.info("No zones have been created yet. Create a zone before registering a camera.")
        return

    camera_ids_by_zone: dict[str, list[str]] = {zone["zone_id"]: [] for zone in zones}
    for camera in cameras:
        camera_ids_by_zone.setdefault(camera["zone_id"], []).append(camera["camera_id"])

    zone_rows = [
        {
            "Zone ID": zone["zone_id"],
            "Zone name": zone["name"],
            "Description": zone["description"] or "—",
            "Configured cameras": ", ".join(camera_ids_by_zone[zone["zone_id"]]) or "None",
        }
        for zone in zones
    ]
    st.dataframe(pd.DataFrame(zone_rows), use_container_width=True, hide_index=True)


def render_cameras() -> None:
    """Manage persistent camera and zone configuration without claiming connectivity."""
    st.header("Camera Management")
    st.caption(
        "Register cameras, assign them to zones and doors, and configure counting geometry. "
        "These are saved configurations only: webcam and CCTV sources are not opened or tested."
    )

    notice = st.session_state.pop("camera_management_notice", None)
    if notice:
        st.success(notice)

    cameras = database.list_cameras()
    zones = database.list_zones()
    st.session_state.cameras = cameras

    active_count = sum(camera["status"] == "Active" for camera in cameras)
    monitored_zone_count = len({camera["zone_id"] for camera in cameras})
    metric_columns = st.columns(4)
    metric_columns[0].metric("Total cameras", len(cameras))
    metric_columns[1].metric("Active cameras", active_count)
    metric_columns[2].metric("Inactive cameras", len(cameras) - active_count)
    metric_columns[3].metric("Total monitored zones", monitored_zone_count)
    st.caption(
        "Monitored zones counts registered zones with at least one configured camera; "
        "it does not indicate a live camera connection."
    )

    st.subheader("Zone management")
    _show_zone_table(zones, cameras)
    with st.expander("Create a zone"):
        with st.form("create_zone_form"):
            zone_name = st.text_input("Zone name", max_chars=60)
            zone_description = st.text_area("Zone information", max_chars=300)
            create_zone_clicked = st.form_submit_button("Create zone", type="primary")
        if create_zone_clicked:
            try:
                zone = database.create_zone(zone_name, zone_description)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.camera_management_notice = (
                    f"Created {zone['zone_id']} · {zone['name']}."
                )
                st.rerun()

    st.subheader("Registered cameras")
    if cameras:
        camera_frame = reports.cameras_to_frame(cameras)
        st.dataframe(camera_frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download camera configuration CSV",
            data=reports.to_csv_bytes(camera_frame),
            file_name="neuronex_cameras.csv",
            mime="text/csv",
        )
    else:
        st.info("No cameras have been registered yet.")

    if not zones:
        return

    st.subheader("Register a camera")
    with st.expander("Add camera configuration", expanded=not cameras):
        st.caption("Camera IDs are generated on save. All settings are stored in the local SQLite database.")
        with st.form("register_camera_form"):
            values = _camera_form_fields(zones, "register_camera")
            register_clicked = st.form_submit_button("Register camera", type="primary")
        if register_clicked:
            try:
                camera = database.register_camera(_camera_form_payload(values))
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.camera_management_notice = (
                    f"Registered {camera['camera_id']} · {camera['name']}."
                )
                st.rerun()

    if not cameras:
        return

    st.subheader("Edit or remove a camera")
    camera_ids = _camera_choices()
    selected_id = st.selectbox(
        "Camera to edit",
        camera_ids,
        key="camera_edit_id",
    )
    selected_camera_record = database.get_camera(selected_id)
    if selected_camera_record is None:
        st.error(f"Camera '{selected_id}' no longer exists.")
        return

    with st.form(f"edit_camera_form_{selected_id}"):
        values = _camera_form_fields(zones, f"edit_{selected_id}", selected_camera_record)
        save_camera_clicked = st.form_submit_button("Save camera changes", type="primary")
    if save_camera_clicked:
        try:
            updated_camera = database.update_camera(
                selected_id,
                _camera_form_payload(values),
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.camera_management_notice = (
                f"Saved changes to {updated_camera['camera_id']}."
            )
            st.rerun()

    st.caption(
        f"Connection state: {selected_camera_record['connection_status']}. "
        "Registration and Active status do not establish physical connectivity."
    )
    with st.form(f"delete_camera_form_{selected_id}"):
        confirm_delete = st.checkbox(
            f"Confirm removal of {selected_id}",
            key=f"confirm_delete_{selected_id}",
        )
        delete_camera_clicked = st.form_submit_button("Remove camera")
    if delete_camera_clicked:
        if not confirm_delete:
            st.warning("Confirm the selected camera before removing its configuration.")
        elif database.delete_camera(selected_id):
            st.session_state.camera_management_notice = (
                f"Removed camera {selected_id}. Historical count records are retained."
            )
            st.rerun()
        else:
            st.error(f"Camera '{selected_id}' no longer exists.")


def _download_report(label: str, frame: pd.DataFrame | None, file_name: str) -> None:
    if frame is None or frame.empty:
        return
    st.download_button(
        label,
        data=reports.to_csv_bytes(frame),
        file_name=file_name,
        mime="text/csv",
    )


def render_reports() -> None:
    """Show occupancy reports when history exists, and explain when it does not."""
    st.header("Reports")
    st.caption("Daily occupancy, flow totals, and camera statistics from stored history.")
    status = database.connection_status()
    history = database.fetch_occupancy_history()

    if history.empty:
        st.info(
            "Reports need database integration. "
            f"{status['detail']} "
            "This page will not generate sample occupancy numbers. "
            "YOLO frame detections from Live Monitoring are not unique-person counts, "
            "so they are not exported as an occupancy report."
        )
        st.markdown("**What a connected report will include**")
        st.markdown(
            "- Daily occupancy summary\n"
            "- Total entries and total exits\n"
            "- Peak occupancy and average occupancy\n"
            "- Camera-wise statistics\n"
            "- CSV download of those measured tables"
        )
        return

    try:
        summary = reports.summarize_history(history)
        daily = reports.build_daily_summary(history)
        cameras = reports.build_camera_statistics(history)
    except ValueError as error:
        st.error(f"The stored history could not be reported: {error}")
        return

    if summary is None:
        st.info("The history table has no rows to summarize.")
        return

    render_kpi_row(
        [
            ("TOTAL ENTRIES", format_count(summary["total_entries"]), "Sum of interval entries in the stored history"),
            ("TOTAL EXITS", format_count(summary["total_exits"]), "Sum of interval exits in the stored history"),
            ("PEAK OCCUPANCY", str(summary["peak_occupancy"]), summary["peak_time"]),
            ("AVERAGE OCCUPANCY", str(summary["average_occupancy"]), "Average people present across stored timestamps"),
        ]
    )
    st.write("")
    st.markdown("**Daily occupancy summary**")
    st.dataframe(daily, use_container_width=True, hide_index=True)
    _download_report("Download daily summary CSV", daily, "neuronex_daily_summary.csv")

    st.markdown("**Camera-wise statistics**")
    st.dataframe(cameras, use_container_width=True, hide_index=True)
    _download_report("Download camera statistics CSV", cameras, "neuronex_camera_statistics.csv")

    st.markdown("**Stored history**")
    st.dataframe(history, use_container_width=True, hide_index=True)
    _download_report("Download history CSV", history, "neuronex_occupancy_history.csv")


def render_settings() -> None:
    """Show the live configuration and the preferences the dashboard actually uses."""
    st.header("Settings")
    st.caption("Values on this page are the ones the running app is using.")

    st.subheader("Detection confidence")
    st.metric("Current threshold", f"{float(st.session_state.confidence):.0%}")
    st.caption(
        "Change it with the Detection confidence slider in the sidebar. "
        f"Allowed range: {CONFIDENCE_MIN:.0%} to {CONFIDENCE_MAX:.0%}. "
        "The next processed frame uses the new value. Detections are limited to YOLO person class "
        f"{PERSON_CLASS_ID}."
    )

    st.subheader("Model information")
    weights = Path(MODEL_NAME)
    if weights.exists():
        weights_text = f"`{MODEL_NAME}` is in the project folder and will be loaded from there."
    else:
        weights_text = (
            f"`{MODEL_NAME}` is not in the project folder. "
            "Ultralytics downloads it the first time processing starts."
        )
    ultralytics_version = _package_version("ultralytics")
    st.markdown(
        f"- Model: YOLOv8n\n"
        f"- Weights: {weights_text}\n"
        f"- Person class id: `{PERSON_CLASS_ID}`\n"
        f"- Ultralytics: `{ultralytics_version}`\n"
        f"- OpenCV frames are passed in as BGR images and shown after conversion to RGB."
    )

    st.subheader("Video processing")
    st.markdown(
        "- Accepted uploads: MP4, AVI, and MOV\n"
        "- Uploaded bytes are written to a temporary file outside the project and deleted when you clear or replace them\n"
        "- Start Processing reads the file from the first frame\n"
        "- Stop Processing releases the video capture\n"
        "- The first start loads YOLOv8n and can take a minute"
    )
    st.slider(
        "Preview refresh interval (seconds)",
        min_value=0.1,
        max_value=1.0,
        step=0.1,
        key="frame_refresh",
        help="How often Live Monitoring asks for the next frame. Each displayed frame is still sent to YOLO.",
    )

    st.subheader("Dashboard preferences")
    st.checkbox(
        "Show demo analytics when no database history exists",
        key="show_demo_charts",
        help="Demo charts are labelled DEMO DATA and are hidden as soon as real history exists.",
    )
    st.caption("Theme: dark. Colours are set for this dashboard and are not switched at runtime.")

    st.subheader("Application information")
    st.markdown(
        f"- Name: NEURONEX – Campus Vision AI\n"
        f"- Tagline: {TAGLINE}\n"
        f"- Interface: Streamlit `{st.__version__}`\n"
        f"- Python: `{sys.version.split()[0]}`\n"
        f"- Pandas: `{_package_version('pandas')}`\n"
        f"- Plotly: `{_package_version('plotly')}`\n"
        "- Dashboard owner: frontend, visualization, and integration\n"
        "- AI modules: `detection.py`, `tracking.py`, and `counting.py`\n"
        "- Integration notes: `INTEGRATION_CONTRACT.md`"
    )


def _package_version(package_name: str) -> str:
    try:
        module = __import__(package_name)
    except ImportError:
        return "not installed"
    return str(getattr(module, "__version__", "installed"))
