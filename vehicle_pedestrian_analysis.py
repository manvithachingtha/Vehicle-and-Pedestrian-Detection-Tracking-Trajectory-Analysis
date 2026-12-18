
import os
import cv2
import yt_dlp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO
from collections import defaultdict
from itertools import combinations


# ============================================================
# 1. CONFIGURATION
# ============================================================

YOUTUBE_URL = "https://www.youtube.com/watch?v=ITyVsORux74"

MODEL_PATH = "yolo11n.pt"
OUTPUT_VIDEO = "annotated_traffic.mp4"

RESULTS_DIR = "results"

CONFIDENCE = 0.35

# COCO class IDs
# 0 = Person
# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck

TARGET_CLASSES = [0, 2, 3, 5, 7]

CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

VEHICLE_CLASSES = [2, 3, 5, 7]

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 2. GET YOUTUBE STREAM WITHOUT DOWNLOADING VIDEO
# ============================================================

def get_youtube_stream():

    print("\nExtracting YouTube video stream...")

    ydl_opts = {
        "format": "134",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "js_runtimes": {
            "deno": {
                "path": "deno"
            }
        },
        "remote_components": ["ejs:github"]
    }

    try:

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            info = ydl.extract_info(
                YOUTUBE_URL,
                download=False
            )

            video_url = info["url"]

            headers = info.get("http_headers", {})

            header_string = "".join(
                f"{key}: {value}\r\n"
                for key, value in headers.items()
            )

            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"headers;{header_string}"
            )

        print("Stream URL extracted successfully!")

        cap = cv2.VideoCapture(
            video_url,
            cv2.CAP_FFMPEG
        )

        if not cap.isOpened():

            print("Could not open YouTube stream.")

            return None

        print("YouTube stream opened successfully!")

        return cap

    except Exception as error:

        print("YouTube streaming error:", error)

        return None


# ============================================================
# 3. LINE SEGMENT INTERSECTION
# ============================================================

def calculate_intersection(p1, p2, p3, p4):

    x1, y1 = p1
    x2, y2 = p2

    x3, y3 = p3
    x4, y4 = p4

    denominator = (
        (x1 - x2) * (y3 - y4)
        - (y1 - y2) * (x3 - x4)
    )

    if denominator == 0:
        return None

    t = (
        (x1 - x3) * (y3 - y4)
        - (y1 - y3) * (x3 - x4)
    ) / denominator

    u = -(
        (x1 - x2) * (y1 - y3)
        - (y1 - y2) * (x1 - x3)
    ) / denominator

    if 0 <= t <= 1 and 0 <= u <= 1:

        intersection_x = x1 + t * (x2 - x1)
        intersection_y = y1 + t * (y2 - y1)

        return intersection_x, intersection_y

    return None


# ============================================================
# 4. POST-ENCROACHMENT TIME (PRELIMINARY PIXEL ESTIMATE)
# ============================================================

def calculate_pet(trajectories):

    print("\nCalculating preliminary PET estimates...")

    results = []

    track_ids = list(trajectories.keys())

    for id1, id2 in combinations(track_ids, 2):

        path1 = trajectories[id1]
        path2 = trajectories[id2]

        if len(path1) < 2 or len(path2) < 2:
            continue

        minimum_pet = None

        for i in range(len(path1) - 1):

            p1 = path1[i]
            p2 = path1[i + 1]

            for j in range(len(path2) - 1):

                p3 = path2[j]
                p4 = path2[j + 1]

                intersection = calculate_intersection(
                    (p1["x"], p1["y"]),
                    (p2["x"], p2["y"]),
                    (p3["x"], p3["y"]),
                    (p4["x"], p4["y"])
                )

                if intersection is None:
                    continue

                # Approximate time at intersection
                # using the closest segment endpoint.

                time1 = (
                    p1["time"]
                    if np.hypot(
                        p1["x"] - intersection[0],
                        p1["y"] - intersection[1]
                    ) < np.hypot(
                        p2["x"] - intersection[0],
                        p2["y"] - intersection[1]
                    )
                    else p2["time"]
                )

                time2 = (
                    p3["time"]
                    if np.hypot(
                        p3["x"] - intersection[0],
                        p3["y"] - intersection[1]
                    ) < np.hypot(
                        p4["x"] - intersection[0],
                        p4["y"] - intersection[1]
                    )
                    else p4["time"]
                )

                pet = abs(time1 - time2)

                if minimum_pet is None or pet < minimum_pet:
                    minimum_pet = pet

        if minimum_pet is not None:

            results.append({
                "Track_ID_1": id1,
                "Track_ID_2": id2,
                "PET_seconds": minimum_pet
            })

    return pd.DataFrame(results)


# ============================================================
# 5. TIME TO COLLISION (PRELIMINARY PIXEL ESTIMATE)
# ============================================================

def calculate_ttc(trajectories):

    print("\nCalculating preliminary TTC estimates...")

    results = []

    for id1, id2 in combinations(trajectories.keys(), 2):

        path1 = trajectories[id1]
        path2 = trajectories[id2]

        if len(path1) < 2 or len(path2) < 2:
            continue

        a1 = path1[-2]
        a2 = path1[-1]

        b1 = path2[-2]
        b2 = path2[-1]

        dt1 = a2["time"] - a1["time"]
        dt2 = b2["time"] - b1["time"]

        if dt1 <= 0 or dt2 <= 0:
            continue

        velocity1 = np.array([
            (a2["x"] - a1["x"]) / dt1,
            (a2["y"] - a1["y"]) / dt1
        ])

        velocity2 = np.array([
            (b2["x"] - b1["x"]) / dt2,
            (b2["y"] - b1["y"]) / dt2
        ])

        relative_position = np.array([
            b2["x"] - a2["x"],
            b2["y"] - a2["y"]
        ])

        relative_velocity = velocity2 - velocity1

        velocity_squared = np.dot(
            relative_velocity,
            relative_velocity
        )

        if velocity_squared == 0:
            continue

        ttc = -np.dot(
            relative_position,
            relative_velocity
        ) / velocity_squared

        if ttc <= 0:
            continue

        future_distance = np.linalg.norm(
            relative_position + relative_velocity * ttc
        )

        if future_distance <= 30:

            results.append({
                "Track_ID_1": id1,
                "Track_ID_2": id2,
                "TTC_seconds": ttc,
                "Future_distance_pixels": future_distance
            })

    return pd.DataFrame(results)


# ============================================================
# 6. MAIN PROGRAM
# ============================================================

def main():

    print("\n======================================")
    print(" VEHICLE AND PEDESTRIAN ANALYSIS")
    print("======================================")

    # Load YOLO model

    print("\nLoading YOLO11 model...")

    model = YOLO(MODEL_PATH)

    print("YOLO model loaded successfully!")

    # Open YouTube stream

    cap = get_youtube_stream()

    if cap is None:
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("\nVideo information:")
    print("Width:", width)
    print("Height:", height)
    print("FPS:", fps)

    # Create output video

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    output = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    if not output.isOpened():

        print("Could not create output video.")

        cap.release()
        return

    # Tracking information

    trajectories = defaultdict(list)

    unique_ids = {
        class_id: set()
        for class_id in TARGET_CLASSES
    }

    track_class = {}

    frame_number = 0

    # ========================================================
    # 7. PROCESS VIDEO FRAMES
    # ========================================================

    try:

        while True:

            success, frame = cap.read()

            if not success:

                print("\nVideo stream ended or frame unavailable.")

                break

            frame_number += 1

            current_time = frame_number / fps

            # YOLO detection + ByteTrack

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE,
                classes=TARGET_CLASSES,
                verbose=False
            )

            result = results[0]

            annotated_frame = frame.copy()

            # =================================================
            # 8. PROCESS DETECTIONS
            # =================================================

            if result.boxes is not None and result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().numpy()

                ids = result.boxes.id.int().cpu().numpy()

                classes = result.boxes.cls.int().cpu().numpy()

                confidences = result.boxes.conf.cpu().numpy()

                for box, track_id, class_id, confidence in zip(
                    boxes,
                    ids,
                    classes,
                    confidences
                ):

                    x1, y1, x2, y2 = map(int, box)

                    track_id = int(track_id)
                    class_id = int(class_id)

                    class_name = CLASS_NAMES.get(
                        class_id,
                        "Unknown"
                    )

                    # Bottom-center point

                    center_x = int((x1 + x2) / 2)
                    center_y = int(y2)

                    # Save unique object ID

                    unique_ids[class_id].add(track_id)

                    track_class[track_id] = class_id

                    # Save trajectory

                    trajectories[track_id].append({
                        "frame": frame_number,
                        "time": current_time,
                        "x": center_x,
                        "y": center_y,
                        "class_id": class_id,
                        "class_name": class_name
                    })

                    # Bounding box colour

                    if class_id == 0:
                        color = (255, 0, 255)
                    else:
                        color = (0, 255, 0)

                    # Draw bounding box

                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    # Draw ID and class

                    label = (
                        f"{class_name} ID:{track_id} "
                        f"{confidence:.2f}"
                    )

                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )

                    # Draw current trajectory point

                    cv2.circle(
                        annotated_frame,
                        (center_x, center_y),
                        4,
                        (0, 0, 255),
                        -1
                    )

            # =================================================
            # 9. DRAW TRAJECTORY HISTORY
            # =================================================

            for track_id, path in trajectories.items():

                if len(path) < 2:
                    continue

                recent_path = path[-100:]

                points = np.array([
                    [item["x"], item["y"]]
                    for item in recent_path
                ], dtype=np.int32)

            # =================================================
            # 10. COUNT VEHICLES AND PEDESTRIANS
            # =================================================

            car_count = len(unique_ids[2])

            motorcycle_count = len(unique_ids[3])

            bus_count = len(unique_ids[5])

            truck_count = len(unique_ids[7])

            pedestrian_count = len(unique_ids[0])

            total_vehicles = (
                car_count
                + motorcycle_count
                + bus_count
                + truck_count
            )

            # =================================================
            # 11. DISPLAY COUNTS ON VIDEO
            # =================================================

            overlay_lines = [
                f"Cars: {car_count}",
                f"Motorcycles: {motorcycle_count}",
                f"Buses: {bus_count}",
                f"Trucks: {truck_count}",
                f"Total Vehicles: {total_vehicles}",
                f"Pedestrians: {pedestrian_count}",
                f"Frame: {frame_number}"
            ]

            y_position = 30

            for line in overlay_lines:

                cv2.putText(
                    annotated_frame,
                    line,
                    (15, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                y_position += 28

            # Save annotated frame

            output.write(annotated_frame)

            # Display live video

            cv2.imshow(
                "Vehicle and Pedestrian Trajectory Analysis",
                annotated_frame
            )

            # Press Q to stop

            if cv2.waitKey(1) & 0xFF == ord("q"):

                print("\nProcessing stopped by user.")

                break

            # Progress display

            if frame_number % 100 == 0:

                print(
                    f"Processed {frame_number} frames..."
                )

    finally:

        cap.release()

        output.release()

        cv2.destroyAllWindows()

    # ========================================================
    # 12. SAVE TRAJECTORY DATA
    # ========================================================

    print("\nSaving trajectory data...")

    trajectory_rows = []

    for track_id, path in trajectories.items():

        for point in path:

            trajectory_rows.append({
                "Track_ID": track_id,
                "Frame": point["frame"],
                "Time": point["time"],
                "X": point["x"],
                "Y": point["y"],
                "Class_ID": point["class_id"],
                "Class_Name": point["class_name"]
            })

    trajectory_df = pd.DataFrame(trajectory_rows)

    trajectory_path = os.path.join(
        RESULTS_DIR,
        "trajectories.csv"
    )

    trajectory_df.to_csv(
        trajectory_path,
        index=False
    )

    # ========================================================
    # 13. GENERATE TRAJECTORY GRAPH
    # ========================================================

    print("Generating trajectory graph...")

    plt.figure(figsize=(12, 7))

    for track_id, path in trajectories.items():

        if len(path) < 2:
            continue

        x_values = [item["x"] for item in path]

        y_values = [item["y"] for item in path]

        class_name = path[0]["class_name"]

        plt.plot(
            x_values,
            y_values,
            linewidth=1,
            label=f"{class_name} ID {track_id}"
        )

    plt.gca().invert_yaxis()

    plt.xlabel("X Coordinate (pixels)")

    plt.ylabel("Y Coordinate (pixels)")

    plt.title("Vehicle and Pedestrian Trajectories")

    plt.grid(True)

    # Avoid an unreadable legend with too many objects.

    plt.tight_layout()

    graph_path = os.path.join(
        RESULTS_DIR,
        "trajectory_plot.png"
    )

    plt.savefig(graph_path, dpi=200)

    plt.close()

    # ========================================================
    # 14. CALCULATE PET
    # ========================================================

    pet_df = calculate_pet(trajectories)

    pet_path = os.path.join(
        RESULTS_DIR,
        "PET_results.csv"
    )

    pet_df.to_csv(
        pet_path,
        index=False
    )

    # ========================================================
    # 15. CALCULATE TTC
    # ========================================================

    ttc_df = calculate_ttc(trajectories)

    ttc_path = os.path.join(
        RESULTS_DIR,
        "TTC_results.csv"
    )

    ttc_df.to_csv(
        ttc_path,
        index=False
    )

    # ========================================================
    # 16. FINAL SUMMARY
    # ========================================================

    car_count = len(unique_ids[2])

    motorcycle_count = len(unique_ids[3])

    bus_count = len(unique_ids[5])

    truck_count = len(unique_ids[7])

    pedestrian_count = len(unique_ids[0])

    total_vehicles = (
        car_count
        + motorcycle_count
        + bus_count
        + truck_count
    )

    total_objects = sum(
        len(ids)
        for ids in unique_ids.values()
    )

    print("\n======================================")
    print("          FINAL RESULTS")
    print("======================================")

    print("\nVEHICLE COUNTS")

    print("Cars:", car_count)

    print("Motorcycles:", motorcycle_count)

    print("Buses:", bus_count)

    print("Trucks:", truck_count)

    print("Total Vehicles:", total_vehicles)

    print("\nPEDESTRIAN COUNT")

    print("Pedestrians:", pedestrian_count)

    print("\nTOTAL TRACKED OBJECTS")

    print(total_objects)

    print("\nSAFETY ANALYSIS")

    print("PET records:", len(pet_df))

    print("TTC records:", len(ttc_df))

    print("\nOUTPUT FILES")

    print("Annotated video:", OUTPUT_VIDEO)

    print("Trajectories:", trajectory_path)

    print("Trajectory graph:", graph_path)

    print("PET results:", pet_path)

    print("TTC results:", ttc_path)

    print("\n======================================")
    print("       ANALYSIS COMPLETED")
    print("======================================")


# ============================================================
# 17. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
