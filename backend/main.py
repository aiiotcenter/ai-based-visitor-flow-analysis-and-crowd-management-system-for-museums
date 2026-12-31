
import uuid
import shutil
import threading

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.analysis import analyze_video, AnalysisCancelled


# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = ROOT_DIR / "backend" / "uploads"
OUTPUT_DIR = ROOT_DIR / "backend" / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Initialize FastAPI
app = FastAPI(
    title="Museum Crowd Analytics API",
    description="AI-Based Visitor Monitoring System",
    version="1.0.0"
)


# Allow requests from React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Store analysis jobs
jobs = {}
jobs_lock = threading.Lock()

ALLOWED_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm"
}


# Backend health check
@app.get("/")
def home():
    return {
        "message": "Museum Crowd Analytics API",
        "status": "running"
    }


# Background analysis worker
def run_analysis(job_id, input_path, output_path):

    def update_progress(progress, stats):
        with jobs_lock:
            jobs[job_id]["progress"] = progress
            jobs[job_id]["stats"] = stats.copy()

    def should_stop():
        with jobs_lock:
            return jobs[job_id]["stop_requested"]

    try:
        stats = analyze_video(
            input_path=input_path,
            output_path=output_path,
            update_progress=update_progress,
            should_stop=should_stop
        )

        with jobs_lock:
            if jobs[job_id]["stop_requested"]:
                raise AnalysisCancelled()

            jobs[job_id]["status"] = "completed"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["stats"] = stats
            jobs[job_id]["video_url"] = f"/video/{job_id}"

    except AnalysisCancelled:

        with jobs_lock:
            jobs[job_id]["status"] = "cancelled"

        print(f"Analysis cancelled: {job_id}")

    except Exception as error:

        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(error)

        print(f"Analysis error: {error}")

    finally:
        # Remove uploaded temporary input
        input_path.unlink(missing_ok=True)

        # Remove incomplete output files
        with jobs_lock:
            completed = jobs[job_id]["status"] == "completed"

        if not completed:
            output_path.unlink(missing_ok=True)
            output_path.with_suffix(".csv").unlink(
                missing_ok=True
            )

            output_path.with_name(
                output_path.stem + "_temp.mp4"
            ).unlink(missing_ok=True)


# Upload video and start analysis
@app.post("/analyze")
def start_analysis(video: UploadFile = File(...)):

    extension = Path(
        video.filename or ""
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    job_id = uuid.uuid4().hex

    input_path = UPLOAD_DIR / f"{job_id}{extension}"
    output_path = OUTPUT_DIR / f"{job_id}.mp4"

    with jobs_lock:

        # Prevent multiple simultaneous GPU analyses
        if any(
            job["status"] in {
                "uploading", "processing", "stopping"
            }
            for job in jobs.values()
        ):
            raise HTTPException(
                status_code=409,
                detail="Another analysis is already running."
            )

        jobs[job_id] = {
            "status": "uploading",
            "progress": 0,
            "stats": None,
            "video_url": None,
            "error": None,
            "stop_requested": False
        }

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        with jobs_lock:
            jobs[job_id]["status"] = "processing"

        worker = threading.Thread(
            target=run_analysis,
            args=(job_id, input_path, output_path),
            daemon=True
        )

        worker.start()

    except Exception as error:

        input_path.unlink(missing_ok=True)

        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(error)

        raise HTTPException(
            status_code=500,
            detail="Could not start analysis."
        )

    finally:
        video.file.close()

    return {
        "job_id": job_id,
        "status": "processing"
    }


# Return analysis progress and statistics
@app.get("/status/{job_id}")
def get_status(job_id: str):

    with jobs_lock:

        if job_id not in jobs:
            raise HTTPException(
                status_code=404,
                detail="Analysis job not found."
            )

        return jobs[job_id].copy()


# Stop a running analysis
@app.post("/stop/{job_id}")
def stop_analysis(job_id: str):

    with jobs_lock:

        if job_id not in jobs:
            raise HTTPException(
                status_code=404,
                detail="Analysis job not found."
            )

        if jobs[job_id]["status"] == "processing":
            jobs[job_id]["stop_requested"] = True
            jobs[job_id]["status"] = "stopping"

        return {
            "job_id": job_id,
            "status": jobs[job_id]["status"]
        }


# Locate completed output
def get_completed_output(job_id):

    with jobs_lock:

        if job_id not in jobs:
            raise HTTPException(
                status_code=404,
                detail="Analysis job not found."
            )

        if jobs[job_id]["status"] != "completed":
            raise HTTPException(
                status_code=409,
                detail="Analysis is not completed."
            )

    return OUTPUT_DIR / f"{job_id}.mp4"


# Play analyzed video in the browser
@app.get("/video/{job_id}")
def get_video(job_id: str):

    video_path = get_completed_output(job_id)

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video not found."
        )

    return FileResponse(
        path=video_path,
        media_type="video/mp4"
    )


# Download analyzed video
@app.get("/download/{job_id}")
def download_video(job_id: str):

    video_path = get_completed_output(job_id)

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video not found."
        )

    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename="museum_crowd_analysis.mp4"
    )


# Download visitor analytics as CSV
@app.get("/analytics/{job_id}")
def download_analytics(job_id: str):

    csv_path = get_completed_output(
        job_id
    ).with_suffix(".csv")

    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Analytics file not found."
        )

    return FileResponse(
        path=csv_path,
        media_type="text/csv",
        filename="visitor_analytics.csv"
    )


# Return frame-level analytics for synchronized playback
@app.get("/timeline/{job_id}")
def get_timeline(job_id: str):

    import csv

    csv_path = get_completed_output(
        job_id
    ).with_suffix(".csv")

    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Analytics file not found."
        )

    timeline = []

    total_count = 0
    peak_count = 0

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for index, row in enumerate(reader):

            count = int(row["People_Count"])

            total_count += count
            peak_count = max(peak_count, count)

            timeline.append({
                "frame": int(row["Frame"]),
                "time": float(row["Time_Seconds"]),
                "current_count": count,
                "average_count": round(
                    total_count / (index + 1), 2
                ),
                "peak_count": peak_count,
                "crowd_level": row["Crowd_Level"],
                "peak_density": float(
                    row["Peak_Density"]
                )
            })

    with jobs_lock:
        stats = jobs[job_id]["stats"].copy()

    return {
        "video_fps": stats.get("video_fps", 30),
        "analysis_time": stats["elapsed_seconds"],
        "processing_fps": stats["processing_fps"],
        "total_frames": len(timeline),
        "timeline": timeline
    }
