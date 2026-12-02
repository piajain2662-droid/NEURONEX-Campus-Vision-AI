# NEURONEX – Campus Vision AI

A Streamlit campus-monitoring prototype that detects people in uploaded video with the pretrained YOLOv8n model and stores camera and zone configuration in SQLite. Camera registration does not connect to physical hardware. Tracking and entry/exit counting algorithms are not implemented, and the dashboard does not invent occupancy measurements.

## Requirements

- Python 3.9 or newer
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
3. Adjust the detection confidence in the sidebar.
4. Select **Start processing**. The dashboard displays annotated frames, the people detected in the current frame, cumulative person detections across processed frames, and the number of frames processed.
5. Select **Stop processing** to pause. Selecting **Start processing** again begins that video from the first frame.

On its first run, Ultralytics may download `yolov8n.pt`. If the model cannot be loaded (for example, because it is unavailable and cannot be downloaded), the dashboard reports the error.

## Module overview

- `app.py` provides the Streamlit interface, validates and temporarily stores the uploaded video, and sends decoded frames to the detector.
- `detection.py` loads YOLOv8n, filters inference to person class `0`, draws the detections and returns the annotated frame and count.
- `dashboard.py` contains the camera and zone management UI; `database.py` persists those configurations and provides an occupancy-record contract for future counting integration.
- `tracking.py` and `counting.py` remain placeholders. No webcam or CCTV stream is opened by camera registration.
- SQLite configuration and occupancy records are stored in `data/neuronex.sqlite3` by default. Set `NEURONEX_DB_PATH` to use another local database file. Local database files are excluded from Git.

Temporary uploads are stored outside the repository and removed when replaced or cleared. Model weights and local video files are excluded by `.gitignore`.

## Current limitations

- Counts are per-frame detections, not unique people; a person in multiple frames contributes multiple detections.
- Tracking and entry/exit counting are not implemented, so this version does not calculate unique headcounts or live zone occupancy.
- Camera source settings are saved as configuration only; physical connectivity and stream health are not tested.
- Processing runs locally and speed depends on the computer and available hardware.
