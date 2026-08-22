# LiteVision 👁️⚡

> A lightweight, real-time object detection API and interactive dashboard powered by **FastAPI** and **Ultralytics YOLOv8n** running on CPU, with a zero-build vanilla frontend.

---

## 🏗️ Architecture

```
                       +-----------------------------------+
                       |        Client Browser             |
                       | (frontend/index.html - Vanilla JS)|
                       +-----------------+-----------------+
                                         |
                       [HTTP/JSON]       |  [Poll GET /stats every 3s]
               +-------------------------+-------------------------+
               |                                                   |
               v                                                   v
+-------------------------------+               +----------------------------------+
|  POST /detect (Multipart)     |               |  GET /stats & GET /health        |
+---------------+---------------+               +-----------------+----------------+
                |                                                 |
                v                                                 v
+-------------------------------+               +----------------------------------+
| Image Validator & Preprocessor|               | Thread-Safe In-Memory Tracker    |
| (PIL decode, Max 640px clamp) |               | (Total requests, latency, top-5) |
+---------------+---------------+               +----------------------------------+
                |
                v
+-------------------------------+
| YOLOv8n Inference (CPU)       |
| (Ultralytics auto-download)   |
+---------------+---------------+
                |
                v
+-------------------------------+
| Annotation & Base64 Encoder   |
| (Bounding boxes & labels)     |
+-------------------------------+
```

---

## ✨ Features

- **CPU-Optimized YOLOv8n Inference:** Zero GPU requirements. Auto-downloads `yolov8n.pt` (~6.2 MB) on first launch.
- **Time-Boxed Image Preprocessing:** Automatically resizes incoming high-resolution images to max 640px along the longest dimension to maintain low latency.
- **Dual Input Modes:**
  - 📁 **File Upload:** Drag-and-drop or select JPEG, PNG, WEBP images.
  - 📷 **Live Webcam:** Single snapshot or continuous stream detection with throttle guard.
- **Dynamic Stats Telemetry:** Live rolling counters for total detections, average CPU inference latency (ms), and top-5 detected classes auto-polled every 3 seconds.
- **Zero-Build Minimal Dashboard:** Single self-contained HTML/CSS/JS frontend without build steps, bundlers, or external UI frameworks.
- **Robust Error Handling:** Rejects invalid/corrupted files and non-image payloads with descriptive 400 Bad Request responses.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.10+ (Recommended Python 3.11 or 3.12)
- Virtual environment activated

### 2. Installation
Ensure your virtual environment is active, then install the dependencies:

```powershell
# If using Windows PowerShell and venv:
.\venv\Scripts\activate

# Install dependencies:
pip install -r backend/requirements.txt
```

### 3. Run the Server
Start the FastAPI server using Uvicorn:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 4. Access the Dashboard
Open your browser and navigate to:
```
http://127.0.0.1:8000
```
*(Or open `frontend/index.html` directly in any web browser).*

---

## 🧪 Running Automated Tests

LiteVision includes automated pytest unit tests covering `/health`, `/detect`, `/stats`, and corrupt file handling:

```powershell
pytest backend/tests/test_api.py -v
```

---

## 📖 API Reference

### `GET /health`
Returns system health and active model info.
```json
{
  "status": "ok",
  "model": "yolov8n",
  "device": "cpu"
}
```

### `GET /stats`
Returns in-memory rolling statistics and class distribution.
```json
{
  "total_requests": 14,
  "total_detections": 32,
  "avg_inference_time_ms": 28.45,
  "top_5_classes": [
    { "class_name": "person", "count": 21 },
    { "class_name": "cell phone", "count": 6 },
    { "class_name": "cup", "count": 5 }
  ],
  "uptime_seconds": 128.4
}
```

### `POST /detect?conf=0.25`
Accepts multipart form-data image upload.
- **Form Param:** `image` (File)
- **Query Param:** `conf` (float between `0.01` and `1.0`, default `0.25`)

**Response:**
```json
{
  "inference_time_ms": 31.2,
  "image_dimensions": {
    "original": { "width": 1920, "height": 1080 },
    "processed": { "width": 640, "height": 360 }
  },
  "detections_count": 1,
  "detections": [
    {
      "class_name": "person",
      "confidence": 0.8921,
      "box": [120.5, 45.2, 450.8, 358.1]
    }
  ],
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

---

## ⚠️ Limitations & Trade-offs

1. **CPU-Only Inference Latency:**
   - Inference runs entirely on CPU. While YOLOv8n (nano) is highly optimized (typically 20–60ms on modern multi-core CPUs), it is slower than GPU/TensorRT accelerators (which achieve <5ms).
   - High concurrent loads will saturate CPU cores unless scaled horizontally or backed by async worker pools.

2. **YOLOv8 Nano (`yolov8n.pt`) Accuracy Tradeoffs:**
   - YOLOv8n uses ~3.2M parameters. It achieves high frame rates at the cost of lower recall on very small objects, heavily occluded items, or complex scenes compared to `yolov8m` or `yolov8x`.

3. **Max 640px Dimension Downscaling:**
   - To keep CPU execution deterministic and fast, images exceeding 640px along their longest dimension are automatically downscaled. Tiny objects in high-resolution original photos (e.g. 4K) may lose fine details prior to inference.

4. **In-Memory Rolling Stats Volatility:**
   - Telemetry stats are maintained in-memory for zero-latency tracking. Restarting the FastAPI application resets total detections, average latency, and uptime to zero. (For production persistence, Redis or SQLite would be used).
