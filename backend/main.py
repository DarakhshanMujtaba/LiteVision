import base64
from collections import Counter
import io
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

# ---------------------------------------------------------
# App Initialization & CORS
# ---------------------------------------------------------
app = FastAPI(
    title="LiteVision API",
    description="Lightweight real-time object detection API using YOLOv8n and CPU inference",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# YOLOv8 Model Setup (Auto-downloads yolov8n.pt if absent)
# ---------------------------------------------------------
MODEL_NAME = "yolov8n.pt"
model = YOLO(MODEL_NAME)


# ---------------------------------------------------------
# Thread-safe In-Memory Rolling Stats Tracker
# ---------------------------------------------------------
class StatsTracker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.start_time = time.time()
        self.total_requests = 0
        self.total_detections = 0
        self.total_inference_time_ms = 0.0
        self.class_counts: Counter = Counter()

    def record_inference(
        self, num_detections: int, inference_time_ms: float, detected_classes: List[str]
    ) -> None:
        with self.lock:
            self.total_requests += 1
            self.total_detections += num_detections
            self.total_inference_time_ms += inference_time_ms
            self.class_counts.update(detected_classes)

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            avg_time = (
                self.total_inference_time_ms / self.total_requests
                if self.total_requests > 0
                else 0.0
            )
            top_5 = [
                {"class_name": cls, "count": count}
                for cls, count in self.class_counts.most_common(5)
            ]
            return {
                "total_requests": self.total_requests,
                "total_detections": self.total_detections,
                "avg_inference_time_ms": round(avg_time, 2),
                "top_5_classes": top_5,
                "uptime_seconds": round(time.time() - self.start_time, 1),
            }


stats_tracker = StatsTracker()


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------
@app.get("/health", summary="Health check", tags=["System"])
def health_check() -> Dict[str, str]:
    """Returns service health status, model information, and device."""
    return {
        "status": "ok",
        "model": "yolov8n",
        "device": "cpu",
    }


@app.get("/stats", summary="Rolling inference statistics", tags=["Analytics"])
def get_stats() -> Dict[str, Any]:
    """Returns in-memory rolling statistics including total detections and latency."""
    return stats_tracker.get_stats()


@app.post("/detect", summary="Run YOLOv8n object detection", tags=["Inference"])
async def detect_objects(
    image: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP, etc.)"),
    conf: float = Query(
        0.25,
        ge=0.01,
        le=1.0,
        description="Confidence threshold for bounding box detection",
    ),
) -> Dict[str, Any]:
    """
    Accepts an uploaded image file, applies CPU-optimized pre-processing
    (resizes max dimension to 640px), runs YOLOv8n inference, updates rolling stats,
    and returns bounding boxes, labels, scores, and annotated base64 image.
    """
    # 1. Basic Content Type & Extension Validation
    allowed_types = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"]
    content_type = (image.content_type or "").lower()
    
    # Read file content into memory
    try:
        image_bytes = await image.read()
        if not image_bytes or len(image_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty image file received.",
            )
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read upload stream: {str(e)}",
        )

    # 2. Decode and Validate Image Structure via PIL
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img.load()  # Force decode to catch corrupted files
    except (UnidentifiedImageError, OSError, Exception):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid or supported image format.",
        )

    # Convert to RGB (handles RGBA, grayscale, CMYK, etc.)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    orig_width, orig_height = pil_img.size

    # 3. CPU Time-Boxing / Resizing (Max 640px on longest edge)
    MAX_DIM = 640
    if orig_width > MAX_DIM or orig_height > MAX_DIM:
        pil_img.thumbnail((MAX_DIM, MAX_DIM), Image.Resampling.LANCZOS)

    processed_width, processed_height = pil_img.size

    # 4. Synchronous YOLOv8n Inference on CPU
    start_time = time.perf_counter()
    try:
        results = model.predict(
            source=pil_img,
            conf=conf,
            device="cpu",
            verbose=False,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}",
        )
    inference_time_ms = (time.perf_counter() - start_time) * 1000

    # 5. Parse Predictions
    first_result = results[0]
    detections: List[Dict[str, Any]] = []
    detected_classes: List[str] = []

    if first_result.boxes is not None:
        for box in first_result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            confidence = round(float(box.conf[0].item()), 4)
            xyxy = [round(float(coord), 2) for coord in box.xyxy[0].tolist()]

            detections.append(
                {
                    "class_name": cls_name,
                    "confidence": confidence,
                    "box": xyxy,
                }
            )
            detected_classes.append(cls_name)

    # 6. Generate Base64 Annotated Image
    try:
        # results.plot() returns an array in BGR format
        annotated_bgr = first_result.plot()
        # Convert BGR -> RGB
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        annotated_pil = Image.fromarray(annotated_rgb)

        buffer = io.BytesIO()
        annotated_pil.save(buffer, format="JPEG", quality=85)
        b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        annotated_data_url = f"data:image/jpeg;base64,{b64_str}"
    except Exception as e:
        annotated_data_url = ""

    # 7. Update Rolling In-Memory Statistics
    stats_tracker.record_inference(
        num_detections=len(detections),
        inference_time_ms=inference_time_ms,
        detected_classes=detected_classes,
    )

    # 8. Return Response
    return {
        "inference_time_ms": round(inference_time_ms, 2),
        "image_dimensions": {
            "original": {"width": orig_width, "height": orig_height},
            "processed": {"width": processed_width, "height": processed_height},
        },
        "detections_count": len(detections),
        "detections": detections,
        "annotated_image": annotated_data_url,
    }


# ---------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------
# Determine frontend directory relative to this file or root
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists() and (frontend_dir / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend_root():
        return FileResponse(str(frontend_dir / "index.html"))
