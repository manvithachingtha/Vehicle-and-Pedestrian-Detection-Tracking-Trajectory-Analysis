
# Vehicle and Pedestrian Detection, Tracking & Trajectory Analysis

## Overview

This project uses **YOLO11 and ByteTrack** to detect, track, and analyze vehicles and pedestrians from traffic videos.

The system processes a YouTube video directly through its streaming URL without downloading the original video. It identifies different road users, assigns tracking IDs, calculates their trajectories, and generates traffic statistics and preliminary traffic-safety metrics.

## Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks.
- **Pedestrian Detection:** Identifies people in traffic videos.
- **Object Tracking:** Uses ByteTrack to maintain object IDs across video frames.
- **Vehicle Counting:** Counts unique tracked cars, motorcycles, buses, and trucks.
- **Pedestrian Counting:** Counts unique tracked pedestrians.
- **Trajectory Extraction:** Records the movement coordinates of tracked objects.
- **Trajectory Visualization:** Generates trajectory plots.
- **PET Analysis:** Estimates Post-Encroachment Time (PET) from intersecting trajectories.
- **TTC Analysis:** Calculates preliminary Time-to-Collision (TTC) estimates using object movement.
- **Annotated Video:** Generates a processed video with bounding boxes, tracking IDs, and live counts.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and annotation |
| yt-dlp | YouTube video stream extraction |
| Deno | JavaScript runtime for YouTube extraction |
| NumPy | Numerical operations |
| Pandas | Data processing and CSV generation |
| Matplotlib | Trajectory visualization |

## Object Classes

The project detects the following COCO classes:

| Object | YOLO Class ID |
|---|---:|
| Person | 0 |
| Car | 2 |
| Motorcycle | 3 |
| Bus | 5 |
| Truck | 7 |

## Project Structure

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

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI
```

Alternatively, download the project and open its folder in VS Code.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Install Deno

Deno is used by yt-dlp to solve YouTube's JavaScript challenges.

Install Deno using PowerShell:

```powershell
irm https://deno.land/install.ps1 | iex
```

Restart PowerShell if necessary and verify:

```powershell
deno --version
```

### 6. Download the YOLO11 Model

The project uses the YOLO11 nano model.

```bash
yolo detect predict model=yolo11n.pt
```

Alternatively, the Python script can automatically download the model when it is initialized.

## Requirements

Create a `requirements.txt` file containing:

```text
ultralytics
opencv-python
yt-dlp[default]
numpy
pandas
matplotlib
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Open PowerShell in the project directory.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the Python script:

```powershell
python vehicle_pedestrian_analysis.py
```

The system will:

1. Extract the YouTube video stream.
2. Open the video using OpenCV.
3. Load the YOLO11 detection model.
4. Detect vehicles and pedestrians.
5. Track objects using ByteTrack.
6. Generate object counts and trajectories.
7. Calculate preliminary PET and TTC estimates.
8. Save the annotated video and analysis results.

## Output Files

| Output | Description |
|---|---|
| `annotated_traffic.mp4` | Traffic video with detection boxes, tracking IDs, and counts |
| `trajectories.csv` | Object IDs, classes, timestamps, and trajectory coordinates |
| `trajectory_plot.png` | Visualization of tracked object trajectories |
| `PET_results.csv` | Preliminary Post-Encroachment Time estimates |
| `TTC_results.csv` | Preliminary Time-to-Collision estimates |

## Traffic Statistics

The system generates counts for:

- Total cars
- Total motorcycles
- Total buses
- Total trucks
- Total vehicles
- Total pedestrians
- Total unique tracked objects

Counts are based on unique tracking IDs observed throughout the video. Tracking ID switches may cause occasional duplicate counts.

## PET and TTC Analysis

### Post-Encroachment Time (PET)

PET estimates the time difference between two road users passing through a shared conflict point.

The project identifies potential intersections between object trajectories and estimates the time difference between their passages.

### Time-to-Collision (TTC)

TTC analysis uses the recent positions of tracked objects to estimate relative movement and potential future proximity.

**Note:** The current PET and TTC calculations are preliminary, pixel-based estimates. They are not calibrated real-world safety measurements. Accurate research-grade measurements require camera calibration, road-plane mapping, and validated conflict-point and collision models.

## Important Notes

- The original YouTube video is streamed rather than downloaded.
- An internet connection is required.
- The video is processed frame by frame.
- Processing time depends on video length and computer performance.
- The annotated output video and analysis files are saved locally.
- YouTube stream availability and format selection may change.

## Future Improvements

- Implement virtual-line crossing for more accurate traffic volume counts.
- Improve tracking consistency and reduce ID switches.
- Apply camera calibration for real-world distance estimation.
- Improve PET and TTC calculations with validated traffic-conflict models.
- Add vehicle speed estimation.
- Develop a real-time traffic monitoring dashboard.

## Author

**Manvitha Chintha**

B.Tech Information Technology  
National Institute of Technology Srinagar

## License

This project is intended for educational and research purposes.
