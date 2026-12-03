# NEURONEX – Campus Vision AI

A Streamlit campus-monitoring prototype that detects people in uploaded video with the pretrained YOLOv8n model, tracks people within that video using ByteTrack, and counts crossings of a configured virtual line. Camera and zone configuration and observed crossing events are stored in SQLite. Camera registration does not connect to physical hardware.

## Requirements

- Python 3.10 or newer
- Internet access the first time YOLOv8n weights need to be downloaded

## Install and run (Windows PowerShell)

Run these commands from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell prevents environment activation, either allow it for the current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or call `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\streamlit.exe run app.py` directly.

## Try a sample video

1. Start the app using the command above and open the local URL printed by Streamlit.
2. Upload a short MP4, AVI, or MOV clip containing people.
3. Optionally register a camera with a zone, door, counting line, and entry direction on **Camera Management**, then select that saved profile in the sidebar. A profile is configuration only; the uploaded file is still the only video source processed.
4. Adjust the detection confidence in the sidebar.
5. Select **Start Processing**. The dashboard displays person boxes with confidence scores and track IDs, per-frame detection totals, line-crossing entries and exits, and an occupancy estimate.
6. Select **Stop Processing** to pause. Selecting **Start Processing** again begins that video from the first frame.

On its first run, Ultralytics may download `yolov8n.pt`. If the model cannot be loaded (for example, because it is unavailable and cannot be downloaded), the dashboard reports the error. Tracking also requires the declared `supervision` and `trackers` dependencies; if unavailable, detection continues and the dashboard reports that tracking/counting are disabled.

## Module overview

- `app.py` validates and temporarily stores the uploaded video, sends frames to the detector, adapts the selected camera's normalized counting line to the video frame, and presents the live metrics. Operators may calibrate the starting occupancy for each processing run; otherwise occupancy remains unknown.
- `detection.py` loads YOLOv8n and returns class-0 person boxes and confidence scores.
- `tracking.py` adapts detections to ByteTrack and returns track IDs; `counting.py` counts each track's crossings of the configured line.
- `dashboard.py` contains the Streamlit pages and camera/zone management UI; Analytics reads timestamped occupancy events from SQLite and supports date, UTC time-of-day, camera, zone, and door filters.
- `database.py` preserves existing event records during schema migration, marks legacy occupancy values unverified unless a calibration status was recorded, records unknown or inconsistent occupancy explicitly, and deduplicates replayed uploaded-video events by camera, video signature, and source frame. Existing cumulative totals are not inferred.
- `reports.py` formats the stored camera and occupancy data. No webcam or CCTV stream is opened by camera registration.
- SQLite configuration and occupancy records are stored in `data/neuronex.sqlite3` by default. Set `NEURONEX_DB_PATH` to use another local database file. Local database files are excluded from Git.

Temporary uploads are stored outside the repository and removed when replaced or cleared. Model weights and local video files are excluded by `.gitignore`.

## Current limitations

- Entry and exit totals apply only to the selected camera profile and uploaded clip. Occupancy remains unknown unless an operator supplies a manually counted starting value. If exits exceed that baseline plus entries, the negative reading is retained and marked inconsistent rather than clamped.
- Track IDs and counts are local to one video-processing run. The `cross_camera/` package accepts explicit identity matches but has no automatic appearance matcher and is not connected to the video pipeline. The dashboard therefore reports per-camera observations, not a deduplicated campus-wide headcount.
- Analytics timestamps are the UTC time when a crossing is processed; uploaded video recording timestamps are not inferred. Replaying a video with identical results does not add duplicate events; if the same source frame produces different counts, processing reports a conflict.
- A line crossing is only counted when a track crosses the configured finite line segment. Poor detection, occlusion, or tracking ID changes can affect results.
- Camera source settings are saved as configuration only; physical connectivity and stream health are not tested.
- Processing runs locally and speed depends on the computer and available hardware. The tracker receives the video's reported FPS (or a 30 FPS fallback), but low-resolution and low-FPS accuracy/performance have not been benchmarked. Synthetic checks verify the tracker interface and normalized line scaling; they do not establish real-world detection accuracy.
