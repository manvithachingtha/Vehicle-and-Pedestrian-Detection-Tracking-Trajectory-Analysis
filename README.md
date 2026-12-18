# Vehicle and Pedestrian Detection, Tracking & Trajectory Analysis

## 1. Project Overview

This project implements a computer vision-based traffic monitoring and trajectory analysis system using **YOLO11 and ByteTrack**.

It detects and tracks vehicles and pedestrians from traffic videos streamed directly from YouTube using yt-dlp and OpenCV, without downloading the original video.

The system identifies different vehicle categories, counts unique tracked objects, extracts their movement trajectories, and performs preliminary PET and TTC analysis.

## 2. Objectives

- Detect vehicles and pedestrians in traffic videos.
- Track detected objects across consecutive video frames.
- Count cars, motorcycles, buses, trucks, and pedestrians.
- Extract object trajectories and movement coordinates.
- Visualize object trajectories.
- Estimate Post-Encroachment Time (PET).
- Estimate Time-to-Collision (TTC).
- Generate an annotated traffic video and analysis reports.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| YOLO11 | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing |
| yt-dlp | YouTube stream extraction |
| Deno | JavaScript runtime for YouTube extraction |
| NumPy | Numerical computations |
| Pandas | Data processing |
| Matplotlib | Trajectory visualization |

## 4. Object Detection Classes

The system detects five COCO object classes:

| Object | YOLO Class ID |
|---|---:|
| Person | 0 |
| Car | 2 |
| Motorcycle | 3 |
| Bus | 5 |
| Truck | 7 |

## 5. Project Structure

```text
AI/
│
├── vehicle_pedestrian_analysis.py
├── yolo11n.pt
├── requirements.txt
├── README.md
│
├── results/
│   ├── annotated_traffic.mp4
│   ├── trajectories.csv
│   ├── trajectory_plot.png
│   ├── PET_results.csv
│   └── TTC_results.csv
│
└── .venv/
```

## 6. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Install Deno

Deno is used by yt-dlp for YouTube JavaScript challenge solving.

```powershell
irm https://deno.land/install.ps1 | iex
```

Verify installation:

```powershell
deno --version
```

### Step 6: YOLO Model

The project uses the YOLO11 nano model (`yolo11n.pt`).

The model can be downloaded automatically when the Python script initializes it, or placed in the project directory.

## 7. Requirements

Create a `requirements.txt` file:

```text
ultralytics
opencv-python
yt-dlp[default]
numpy
pandas
matplotlib
```

Install:

```bash
pip install -r requirements.txt
```

## 8. Running the Project

Activate the virtual environment and run:

```powershell
python vehicle_pedestrian_analysis.py
```

The program performs the following operations:

1. Extracts the YouTube video stream.
2. Opens the video using OpenCV.
3. Loads the YOLO11 model.
4. Detects vehicles and pedestrians.
5. Tracks objects using ByteTrack.
6. Maintains tracking IDs.
7. Counts unique tracked objects by category.
8. Extracts trajectory coordinates.
9. Performs preliminary PET and TTC calculations.
10. Saves the annotated video and analysis results.

## 9. Experimental Results

The system was tested on an approximately 18-minute YouTube traffic video.

### Vehicle Detection and Counting Results

| Vehicle Category | Count |
|---|---:|
| Cars | 486 |
| Motorcycles | 134 |
| Buses | 30 |
| Trucks | 217 |
| **Total Vehicles** | **867** |

### Pedestrian Detection Results

| Category | Count |
|---|---:|
| Pedestrians | 253 |

### Overall Tracking Results

| Metric | Result |
|---|---:|
| Total Vehicles | 867 |
| Total Pedestrians | 253 |
| **Total Tracked Objects** | **1,120** |

The total number of tracked objects is calculated as:

**Total Tracked Objects = Total Vehicles + Total Pedestrians**

867 + 253 = **1,120**

These counts represent unique tracking IDs observed during video processing. They are not necessarily counts of vehicles crossing a particular road location.

## 10. Output Files

| File | Description |
|---|---|
| `annotated_traffic.mp4` | Processed video with detection boxes, tracking IDs, and object counts |
| `trajectories.csv` | Object IDs, timestamps, classes, and trajectory coordinates |
| `trajectory_plot.png` | Visualization of tracked object trajectories |
| `PET_results.csv` | Preliminary PET estimates |
| `TTC_results.csv` | Preliminary TTC estimates |

## 11. PET Analysis

**Post-Encroachment Time (PET)** estimates the time difference between two road users passing through a shared conflict point.

The project uses extracted object trajectories to identify potential intersections and estimate the time difference between passages.

## 12. TTC Analysis

**Time-to-Collision (TTC)** estimates the time until two moving road users could potentially reach a collision state.

The current implementation uses tracked object positions and estimated pixel velocities to identify potential future proximity.

**Research limitation:** The current PET and TTC calculations are preliminary pixel-based estimates. They are not calibrated real-world traffic safety measurements. Camera calibration, road-plane mapping, and validated conflict-point models are required for research-grade measurements.

## 13. Limitations

- Object counts depend on detection and tracking accuracy.
- Tracking ID switches may result in duplicate counts.
- Unique tracked-object counts do not directly represent traffic volume.
- PET and TTC estimates are preliminary and pixel-based.
- Processing speed depends on hardware and video resolution.
- YouTube stream availability may change.

## 14. Future Improvements

- Implement virtual-line crossing for traffic volume estimation.
- Improve tracking consistency and reduce ID switches.
- Perform camera calibration for real-world distance estimation.
- Improve PET and TTC calculations.
- Estimate vehicle speeds.
- Develop a real-time traffic monitoring dashboard.

## 15. Author

**Manvitha Chintha**

B.Tech Information Technology  
National Institute of Technology Srinagar

## 16. License

This project is intended for educational and research purposes.
