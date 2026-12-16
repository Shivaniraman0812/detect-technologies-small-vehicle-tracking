# Small Vehicle Detection & Tracking

Custom multi-object tracking for bicycles and motorcycles in traffic footage. The detector is pretrained YOLOv8n; tracking, motion estimation, association and track lifecycle are implemented in this repository.

## Assignment input

`data/processed.mp4` is the tracking input: **1280 x 720, 10 FPS, 479 frames, 47.9 seconds**. The supplied original `data/source.mp4` is **848 x 478 at approximately 31.24 FPS**. It was resampled to 10 FPS and upscaled to 1280 x 720. Upscaling changes dimensions but does not restore detail; this is a limitation for targets smaller than about 40 x 40 pixels.

The footage was supplied by the project author. Original public URL, creator and licence/permission information were not available when this README was prepared. Confirm permission and add attribution before external redistribution.

## Design

1. **Detection:** Ultralytics YOLOv8n, COCO bicycle (class 1) and motorcycle (class 3), confidence 0.15, inference size 960. The lightweight detector was selected for commodity CPU execution. Small-object recall is not assumed; it must be measured on annotated frames.
2. **Appearance:** normalized 24 x 16 HSV histogram (384 values), updated with an exponential moving average. This is a lightweight cue, not a learned re-identification embedding.
3. **Motion model:** custom 8-state constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]`, with Joseph-form covariance update and camera-motion compensation.
4. **Association:** custom cost combines Mahalanobis distance, IoU, normalized centre distance, scale consistency and HSV appearance. SciPy Hungarian assignment solves the global matching problem. Class, spatial, motion and appearance gates reject implausible pairs; a second pass attempts recovery of recently missed confirmed tracks.
5. **Track lifecycle:** tentative tracks require consecutive hits; confirmed tracks survive a configurable missed-frame window. Persistent duplicate retirement uses geometric evidence plus appearance compatibility. Geometry-only duplicate suppression is avoided to protect distinct vehicles during crossings.
6. **Moving-only output:** all detections, including stationary ones, are sent to the identity tracker. A separate camera-compensated movement filter controls whether matched tracks are drawn. This separation can disagree with the identity association and is a known limitation; stationary vehicles are not intended to be displayed as moving tracks.

The core tracker is original project code. It does not use ByteTrack, DeepSORT, SORT, Norfair or OpenCV tracker APIs.

## Setup (Windows PowerShell)

Python 3.11 is recommended. A compatible CPU PyTorch build and Ultralytics are required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `yolov8n.pt` model weights are included in the project root.

## Run

```powershell
python main.py --input .\data\processed.mp4 --output .\outputs\tracked_motion_filtered.mp4 --device cpu --strict-input
```

Optional tuning:

```powershell
python main.py --confidence 0.15 --imgsz 960 --max-age 10 --min-hits 3
```

The program checks input format, reports CPU/cores/RAM when available, prints throughput and association counters, then reopens the output to verify frame count, dimensions and FPS. `--strict-input` stops execution if the input is not 1280 x 720, 10 FPS and at least 30 seconds. End-to-end FPS includes detection, camera estimation, tracking, drawing and writing; it is machine-dependent.

## Tests

```powershell
python -m pytest -q
```

The automated tests cover track lifecycle and recovery, crossing vehicles with distinct appearance descriptors, duplicate-track suppression, camera compensation and stationary/moving classification. Unit tests do not prove real-video IDF1/MOTA or detection recall.

## Measured performance and limitations

A previous run on the author's CPU-only Windows environment processed 479 frames in 108.21 seconds (**4.43 FPS**). The precise CPU model and RAM were not captured in that run; rerun the updated command to record them. This result is below the 10 FPS input rate, so it is offline processing rather than real-time throughput. Do not report 10 FPS processing performance unless a new measurement demonstrates it.

Known failure modes:
- YOLOv8n can miss distant or very small two-wheelers.
- HSV histograms can confuse similarly coloured vehicles or change when the rider/vehicle crop changes.
- Occlusion and close crossings can cause temporary ID switches or fragmented tracks.
- The independent motion filter and identity tracker can disagree.
- Camera-motion estimator acceptance is not a measure of transform accuracy.

With another week, prioritize annotated small-object recall measurement, a shared association/motion decision, identity-switch evaluation (IDSW/IDF1), and CPU profiling/optimization.

## Reproducibility

Input source file: `data/source.mp4` (same supplied original footage). Processed tracking input: `data/processed.mp4`. Model: Ultralytics YOLOv8n COCO pretrained weights (`yolov8n.pt`). Record the exact package versions, hardware and final run output at submission time.
