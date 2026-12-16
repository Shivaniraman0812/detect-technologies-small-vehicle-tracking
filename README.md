
# Small Vehicle Detection and Tracking

## Overview

This project focuses on detecting and tracking small moving vehicles, particularly two-wheelers, in traffic video footage. The objective was to maintain stable track IDs across frames while avoiding tracks for stationary or parked vehicles.

The input video is processed at 1280 × 720 resolution and 10 FPS. The system uses a pretrained YOLOv8n detector and a custom tracking pipeline implemented using Python, OpenCV, NumPy and SciPy.

The tracker was designed specifically for this task rather than relying on an existing tracking library.

## 1. Detection

I used YOLOv8n pretrained on the COCO dataset as the object detector.

The detector is configured to identify:
- Bicycle (COCO class ID: 1)
- Motorcycle (COCO class ID: 3)

The confidence threshold is set to 0.15, with an inference image size of 960.

YOLOv8n was selected because it provides a reasonable balance between detection capability and computational cost.

The model weights are not included in the repository. When the application is run for the first time, Ultralytics automatically downloads `yolov8n.pt` if the weights are not already available.

## 2. Small Object Handling

Small vehicles are difficult to detect because they occupy very few pixels, particularly when they are far from the camera.

To improve detection:
- The input video is processed at 1280 × 720 resolution.
- YOLO inference uses an image size of 960.
- A relatively low confidence threshold is used to retain weaker detections.
- Detection results are filtered to the relevant vehicle classes.

Upscaling the original footage improves the processing resolution but does not recover image details that were not present in the source.

## 3. Custom Tracking Approach

The tracking pipeline was implemented from scratch.

### Kalman Filter

An 8-dimensional constant-velocity Kalman filter is used to estimate vehicle position, bounding-box dimensions and their velocities.

The state contains:

`[cx, cy, w, h, vx, vy, vw, vh]`

This helps predict vehicle positions when detections are temporarily unavailable.

A Joseph-form covariance update is used for numerical stability.

### Data Association

The Hungarian algorithm is used to associate detections with existing tracks.

The association cost considers:
- Intersection over Union (IoU)
- Mahalanobis distance
- Normalized centre distance
- Bounding-box scale consistency
- HSV appearance similarity

Spatial and appearance constraints help reduce incorrect associations, especially when vehicles move close to one another.

### Appearance Features

HSV colour histograms are used as lightweight appearance descriptors.

The histograms help distinguish vehicles with similar positions but different visual characteristics. An exponential moving average is used to update appearance information over time.

### Camera Motion Compensation

Lucas-Kanade optical flow and RANSAC-based affine estimation are used to estimate camera movement between frames.

This helps separate apparent movement caused by camera motion from actual vehicle movement.

### Track Lifecycle

The tracker includes:
- Track creation
- Track confirmation after consecutive detections
- Prediction during missed detections
- Track removal after a configurable number of missed frames
- Duplicate track retirement using geometric and appearance evidence

### Stationary Vehicle Filtering

A separate camera-compensated motion filter determines whether a vehicle should be displayed as moving.

Detections are still passed to the tracker when vehicles become stationary. This helps preserve their identity if they start moving again.

The display filter is separate from the tracking lifecycle.

## 4. Project Structure

```text
detect-technologies-small-vehicle-tracking/
│
├── data/
│   ├── source.mp4
│   ├── processed.mp4
│   └── samples/
│
├── outputs/
│   └── final_submission_video.mp4
│
├── src/
│   ├── appearance.py
│   ├── association.py
│   ├── camera_motion.py
│   ├── detector.py
│   ├── kalman_filter.py
│   ├── motion_filter.py
│   ├── tracker.py
│   └── video_utils.py
│
├── tests/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation and Setup

### Requirements

- Python 3.11
- pip
- CPU or NVIDIA GPU
- Internet connection for the initial YOLO weight download

Clone the repository:

```bash
git clone https://github.com/Shivaniraman0812/detect-technologies-small-vehicle-tracking.git

cd detect-technologies-small-vehicle-tracking
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### YOLO Model Weights

No manual model download is required.

The detector uses:

```python
YOLO("yolov8n.pt")
```

Ultralytics automatically downloads the pretrained weights when they are not available locally.

The weights are cached by Ultralytics and do not need to be committed to GitHub.

## 6. Running the Project

Place the input video at the expected location:

```text
data/processed.mp4
```

Run:

```bash
python main.py
```

The annotated output video and processing results are saved in the outputs directory according to the paths configured in the application.

## 7. Running Tests

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

The test suite covers tracking behaviour, camera motion, crossing vehicles, occlusion and duplicate track handling.

The latest recorded test run completed successfully:

```text
Ran 15 tests
OK
```

## 8. Performance

The following measurements were recorded during processing on a CPU-based system.

| Metric | Result |
|---|---:|
| Input resolution | 1280 × 720 |
| Input FPS | 10 |
| Total frames | 479 |
| Raw detections | 1,132 |
| Moving detections | 485 |
| Frames with raw detections | 457 |
| Frames with moving detections | 333 |
| Unique track IDs created | 166 |
| Confirmed track appearances | 355 |
| Processing time | 109.03 seconds |
| End-to-end throughput | 4.39 FPS |
| Matched pairs | 926 |
| Duplicate tracks retired | 5 |

The processing speed is below the input frame rate, so the current CPU implementation does not operate in real time.

Track appearances and unique track IDs are different measurements. The number of unique IDs should not be interpreted as the number of unique physical vehicles.

## 9. Limitations and Failure Cases

Some limitations observed during development:

- Very distant two-wheelers can be missed because of their small size.
- Similar-looking vehicles can sometimes be incorrectly associated.
- Occlusion and vehicle crossings can lead to ID fragmentation.
- Duplicate detections can occasionally create additional tracks.
- Camera motion estimation can be inaccurate in difficult frames.
- The stationary-vehicle filter can occasionally disagree with actual vehicle movement.
- CPU inference limits processing speed to below the input frame rate.

No ground-truth annotations were available for this run, so metrics such as IDF1, MOTA and detection precision/recall have not been reported.

## 10. Improvements With More Development Time

If I had another week to improve the system, I would focus on:

1. Evaluating the tracker against manually annotated ground-truth data.
2. Improving small-object detection using tiled inference or a higher-resolution detector.
3. Improving appearance matching for visually similar two-wheelers.
4. Testing more robust camera motion estimation.
5. Reducing ID switches during longer occlusions and vehicle crossings.
6. Profiling individual pipeline stages to improve throughput.

## 11. Design Decisions

I chose a lightweight detector and implemented the tracking components independently to have direct control over association, motion prediction and track lifecycle.

The main challenge was balancing stable identity assignment with the requirement to avoid displaying stationary vehicles as moving targets.

The current implementation is a working baseline, but there are still cases involving small objects, occlusion and similar-looking vehicles that need further evaluation.

## Author

Developed as part of the Detect Technologies technical assessment.

GitHub Repository:

https://github.com/Shivaniraman0812/detect-technologies-small-vehicle-tracking
