
import cv2
import numpy as np
import torch
import time
import csv
import subprocess
import imageio_ffmpeg

from pathlib import Path
from ultralytics import YOLO
from threading import Lock


# Project configuration
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best.pt"

DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

IMAGE_SIZE = 640
DISPLAY_CONF = 0.35
TRACK_CONF = 0.10

HEATMAP_RADIUS = 35
HEATMAP_ALPHA = 0.45
HEATMAP_SIGMA = 12

MODEL = None
MODEL_LOCK = Lock()


class AnalysisCancelled(Exception):
    pass


# Precompute the circular density kernel
DENSITY_KERNEL = np.zeros(
    (2 * HEATMAP_RADIUS + 1, 2 * HEATMAP_RADIUS + 1),
    dtype=np.float32
)

cv2.circle(
    DENSITY_KERNEL,
    (HEATMAP_RADIUS, HEATMAP_RADIUS),
    HEATMAP_RADIUS,
    1.0,
    -1
)


# Load the trained model only once
def get_model():
    global MODEL

    if MODEL is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        MODEL = YOLO(str(MODEL_PATH))

        print(f"Model loaded. Device: {DEVICE}")
        print(f"FP16 enabled: {USE_HALF}")

    return MODEL


# Reset tracking between uploaded videos
def reset_tracker(model):

    predictor = getattr(model, "predictor", None)

    if predictor is not None:

        trackers = getattr(predictor, "trackers", [])

        for tracker in trackers:
            tracker.reset()


# Classify local crowd density
def classify_crowd_density(density):

    peak = float(density.max())

    if peak >= 2.5:
        return "HIGH", (0, 0, 255), peak

    if peak >= 1.5:
        return "MEDIUM", (0, 255, 255), peak

    return "LOW", (0, 255, 0), peak


# Resize large videos for faster processing
def resize_frame(frame):

    height, width = frame.shape[:2]

    scale = min(
        1.0,
        IMAGE_SIZE / max(width, height)
    )

    new_width = max(
        2, int(width * scale) // 2 * 2
    )

    new_height = max(
        2, int(height * scale) // 2 * 2
    )

    if (new_width, new_height) != (width, height):

        frame = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return frame


# Generate optimized crowd density heatmap
def generate_heatmap(frame, people):

    height, width = frame.shape[:2]

    density = np.zeros(
        (height, width),
        dtype=np.float32
    )

    # Skip unnecessary calculations for empty frames
    if not people:
        return frame, density

    radius = HEATMAP_RADIUS

    # Accumulate density only in affected regions
    for x1, y1, x2, y2, _ in people:

        foot_x = (x1 + x2) // 2
        foot_y = y2

        left = max(0, foot_x - radius)
        right = min(width, foot_x + radius + 1)

        top = max(0, foot_y - radius)
        bottom = min(height, foot_y + radius + 1)

        k_left = left - (foot_x - radius)
        k_right = k_left + (right - left)

        k_top = top - (foot_y - radius)
        k_bottom = k_top + (bottom - top)

        density[top:bottom, left:right] += (
            DENSITY_KERNEL[
                k_top:k_bottom,
                k_left:k_right
            ]
        )

    # Preserve Gaussian smoothing
    density = cv2.GaussianBlur(
        density,
        (0, 0),
        sigmaX=HEATMAP_SIGMA,
        sigmaY=HEATMAP_SIGMA
    )

    normalized = np.clip(
        density / 3.0,
        0,
        1
    )

    heatmap = np.zeros_like(frame)

    # Green channel
    heatmap[:, :, 1] = (
        np.minimum(
            1,
            2 * (1 - normalized)
        ) * 255
    ).astype(np.uint8)

    # Red channel
    heatmap[:, :, 2] = (
        np.minimum(
            1,
            2 * normalized
        ) * 255
    ).astype(np.uint8)

    alpha = (
        np.clip(density, 0, 1)
        * HEATMAP_ALPHA
    )[:, :, None]

    output = (
        frame.astype(np.float32) * (1 - alpha)
        + heatmap.astype(np.float32) * alpha
    ).astype(np.uint8)

    return output, density


# Draw bounding boxes and tracking IDs
def draw_people(frame, people):

    for x1, y1, x2, y2, display_id in people:

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

        if display_id is not None:

            label = f"ID {display_id}"

            x = max(
                0,
                (x1 + x2) // 2 - 15
            )

            y = max(12, y1 - 5)

            cv2.putText(
                frame,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                3
            )

            cv2.putText(
                frame,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

    return frame


# Draw crowd management information
def draw_information(frame, count, level, color):

    height, width = frame.shape[:2]

    cv2.rectangle(
        frame,
        (8, 8),
        (220, 82),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"People: {count}",
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Density: {level}",
        (16, 51),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )

    messages = {
        "LOW": "Normal density",
        "MEDIUM": "Monitor crowded areas",
        "HIGH": "Crowded area detected"
    }

    cv2.putText(
        frame,
        messages[level],
        (16, 71),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        color,
        1
    )

    # Density legend
    legend_x = width - 112

    cv2.rectangle(
        frame,
        (legend_x - 5, 5),
        (width - 5, 75),
        (0, 0, 0),
        -1
    )

    legend = [
        ("Low", (0, 255, 0)),
        ("Medium", (0, 255, 255)),
        ("High", (0, 0, 255))
    ]

    for i, (label, legend_color) in enumerate(legend):

        y = 10 + i * 20

        cv2.rectangle(
            frame,
            (legend_x, y),
            (legend_x + 12, y + 12),
            legend_color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (legend_x + 20, y + 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

    return frame


# Convert output to browser-compatible MP4
def convert_video(
    input_path,
    output_path,
    should_stop
):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(output_path)
    ]

    process = subprocess.Popen(command)

    try:

        while process.poll() is None:

            if should_stop():
                raise AnalysisCancelled()

            time.sleep(0.1)

        if process.returncode != 0:
            raise RuntimeError(
                "Video conversion failed."
            )

    finally:

        if process.poll() is None:
            process.terminate()
            process.wait()


# Main video analysis function
def analyze_video(
    input_path,
    output_path,
    update_progress,
    should_stop
):

    input_path = Path(input_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_video = output_path.with_name(
        output_path.stem + "_temp.mp4"
    )

    csv_path = output_path.with_suffix(".csv")

    start_time = time.perf_counter()

    # Performance measurements
    timings = {
        "model_loading": 0.0,
        "frame_reading": 0.0,
        "detection_tracking": 0.0,
        "heatmap": 0.0,
        "drawing": 0.0,
        "video_writing": 0.0,
        "video_conversion": 0.0
    }

    # Allow only one GPU analysis at a time
    with MODEL_LOCK:

        if should_stop():
            raise AnalysisCancelled()

        stage_start = time.perf_counter()

        model = get_model()
        reset_tracker(model)

        timings["model_loading"] = (
            time.perf_counter() - stage_start
        )

        cap = cv2.VideoCapture(str(input_path))
        writer = None

        analytics = []
        id_mapping = {}

        next_id = 1
        frame_index = 0
        total_count = 0
        peak_count = 0

        crowd_counts = {
            "LOW": 0,
            "MEDIUM": 0,
            "HIGH": 0
        }

        try:

            if not cap.isOpened():
                raise RuntimeError(
                    "Could not open the uploaded video."
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not np.isfinite(fps) or fps <= 0:
                fps = 30.0

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            print("\n" + "=" * 50)
            print("VIDEO ANALYSIS STARTED")
            print(f"Video FPS: {fps:.2f}")
            print(f"Total frames: {total_frames}")
            print(f"Device: {DEVICE}")
            print(f"FP16: {USE_HALF}")
            print("=" * 50)

            while True:

                # Check cancellation before each frame
                if should_stop():
                    raise AnalysisCancelled()

                # Read and resize frame
                stage_start = time.perf_counter()

                success, frame = cap.read()

                if not success:
                    break

                frame = resize_frame(frame)

                timings["frame_reading"] += (
                    time.perf_counter() - stage_start
                )

                height, width = frame.shape[:2]

                if writer is None:

                    writer = cv2.VideoWriter(
                        str(temporary_video),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():
                        raise RuntimeError(
                            "Could not create output video."
                        )

                # Detection and tracking
                stage_start = time.perf_counter()

                results = model.track(
                    frame,
                    persist=True,
                    tracker="botsort.yaml",
                    conf=TRACK_CONF,
                    imgsz=IMAGE_SIZE,
                    device=DEVICE,
                    half=USE_HALF,
                    classes=[0],
                    verbose=False
                )

                boxes = results[0].boxes
                people = []

                if boxes is not None and len(boxes) > 0:

                    coordinates = (
                        boxes.xyxy.cpu().numpy()
                    )

                    scores = boxes.conf.cpu().numpy()

                    track_ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else [None] * len(boxes)
                    )

                    for box, score, track_id in zip(
                        coordinates,
                        scores,
                        track_ids
                    ):

                        if score < DISPLAY_CONF:
                            continue

                        x1, y1, x2, y2 = map(
                            int,
                            box
                        )

                        x1 = max(
                            0, min(x1, width - 1)
                        )

                        x2 = max(
                            0, min(x2, width - 1)
                        )

                        y1 = max(
                            0, min(y1, height - 1)
                        )

                        y2 = max(
                            0, min(y2, height - 1)
                        )

                        display_id = None

                        if track_id is not None:

                            if track_id not in id_mapping:

                                id_mapping[track_id] = (
                                    next_id
                                )

                                next_id += 1

                            display_id = (
                                id_mapping[track_id]
                            )

                        people.append(
                            (
                                x1,
                                y1,
                                x2,
                                y2,
                                display_id
                            )
                        )

                timings["detection_tracking"] += (
                    time.perf_counter() - stage_start
                )

                # Stop after current inference if requested
                if should_stop():
                    raise AnalysisCancelled()

                # Generate optimized heatmap
                stage_start = time.perf_counter()

                frame, density = generate_heatmap(
                    frame,
                    people
                )

                level, color, peak_density = (
                    classify_crowd_density(density)
                )

                timings["heatmap"] += (
                    time.perf_counter() - stage_start
                )

                count = len(people)

                # Draw visualization
                stage_start = time.perf_counter()

                frame = draw_people(
                    frame,
                    people
                )

                frame = draw_information(
                    frame,
                    count,
                    level,
                    color
                )

                timings["drawing"] += (
                    time.perf_counter() - stage_start
                )

                # Write processed frame
                stage_start = time.perf_counter()

                writer.write(frame)

                timings["video_writing"] += (
                    time.perf_counter() - stage_start
                )

                # Update visitor statistics
                total_count += count

                peak_count = max(
                    peak_count,
                    count
                )

                crowd_counts[level] += 1

                analytics.append({
                    "Frame": frame_index,
                    "Time_Seconds": round(
                        frame_index / fps,
                        3
                    ),
                    "People_Count": count,
                    "Peak_Density": round(
                        peak_density,
                        4
                    ),
                    "Crowd_Level": level
                })

                frame_index += 1

                elapsed = (
                    time.perf_counter() - start_time
                )

                stats = {
                    "current_count": count,
                    "average_count": round(
                        total_count / frame_index,
                        2
                    ),
                    "peak_count": peak_count,
                    "crowd_level": level,
                    "processed_frames": frame_index,
                    "total_frames": total_frames,
                    "processing_fps": round(
                        frame_index / max(elapsed, 0.001),
                        2
                    ),
                    "elapsed_seconds": round(
                        elapsed,
                        2
                    ),
                    "device": (
                        "GPU" if USE_HALF else "CPU"
                    ),
                    "video_fps": fps
                }

                progress = min(
                    95,
                    frame_index
                    / max(total_frames, 1)
                    * 95
                )

                update_progress(
                    progress,
                    stats
                )

        finally:

            cap.release()

            if writer is not None:
                writer.release()

        if frame_index == 0:
            raise RuntimeError(
                "No valid video frames were found."
            )

        if should_stop():
            raise AnalysisCancelled()

        # Save frame-level analytics
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            csv_writer = csv.DictWriter(
                file,
                fieldnames=analytics[0].keys()
            )

            csv_writer.writeheader()
            csv_writer.writerows(analytics)

        # Convert video for browser playback
        update_progress(96, stats)

        stage_start = time.perf_counter()

        convert_video(
            temporary_video,
            output_path,
            should_stop
        )

        timings["video_conversion"] = (
            time.perf_counter() - stage_start
        )

        temporary_video.unlink(missing_ok=True)

        elapsed = (
            time.perf_counter() - start_time
        )

        stats["elapsed_seconds"] = round(
            elapsed,
            2
        )

        stats["processing_fps"] = round(
            frame_index / max(elapsed, 0.001),
            2
        )

        stats["crowd_distribution"] = {
            key: round(
                value / frame_index * 100,
                2
            )
            for key, value in crowd_counts.items()
        }

        stats["performance"] = {
            key: round(value, 3)
            for key, value in timings.items()
        }

        update_progress(100, stats)

        # Print detailed performance report
        print("\n" + "=" * 50)
        print("ANALYSIS PERFORMANCE REPORT")
        print("=" * 50)

        for name, duration in timings.items():

            percentage = (
                duration / max(elapsed, 0.001)
                * 100
            )

            print(
                f"{name:<22}: "
                f"{duration:>8.2f} s "
                f"({percentage:.1f}%)"
            )

        print("-" * 50)

        print(f"Processed frames: {frame_index}")

        print(
            f"Processing FPS: "
            f"{stats['processing_fps']:.2f}"
        )

        print(
            f"Analysis completed in "
            f"{elapsed:.2f} seconds."
        )

        print("=" * 50 + "\n")

        return stats
