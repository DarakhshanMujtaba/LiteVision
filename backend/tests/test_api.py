import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app, stats_tracker

client = TestClient(app)


def create_test_image_bytes(width: int = 300, height: int = 300, color: str = "red", format: str = "JPEG") -> bytes:
    """Generates an in-memory sample image as bytes."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def test_health_endpoint():
    """Verify that the /health endpoint responds with 200 and valid status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"
    assert data.get("model") == "yolov8n"
    assert data.get("device") == "cpu"


def test_detect_endpoint_valid_image():
    """Verify that /detect accepts a valid image and returns detections, latency, and annotated image."""
    img_bytes = create_test_image_bytes(width=400, height=300, color="blue")
    
    files = {"image": ("test_blue.jpg", img_bytes, "image/jpeg")}
    response = client.post("/detect?conf=0.25", files=files)
    
    assert response.status_code == 200
    data = response.json()
    
    assert "inference_time_ms" in data
    assert data["inference_time_ms"] >= 0.0
    assert "detections" in data
    assert isinstance(data["detections"], list)
    assert "annotated_image" in data
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")
    assert data["image_dimensions"]["original"]["width"] == 400
    assert data["image_dimensions"]["original"]["height"] == 300


def test_detect_large_image_resizing():
    """Verify that images larger than 640px are resized to max 640px to bound CPU inference time."""
    img_bytes = create_test_image_bytes(width=1280, height=720, color="green")
    
    files = {"image": ("test_large.jpg", img_bytes, "image/jpeg")}
    response = client.post("/detect", files=files)
    
    assert response.status_code == 200
    data = response.json()
    
    processed_dims = data["image_dimensions"]["processed"]
    assert max(processed_dims["width"], processed_dims["height"]) <= 640


def test_detect_invalid_file_handling():
    """Verify that non-image or corrupt files return a 400 Bad Request."""
    invalid_bytes = b"This is not a real image file content."
    files = {"image": ("fake.jpg", invalid_bytes, "image/jpeg")}
    response = client.post("/detect", files=files)
    
    assert response.status_code == 400
    assert "not a valid" in response.json().get("detail", "").lower()


def test_stats_endpoint():
    """Verify that /stats returns rolling statistics reflecting recent requests."""
    # Ensure at least one detection has occurred
    img_bytes = create_test_image_bytes(width=200, height=200, color="yellow")
    client.post("/detect", files={"image": ("test_stat.jpg", img_bytes, "image/jpeg")})
    
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    
    assert "total_requests" in data
    assert data["total_requests"] >= 1
    assert "total_detections" in data
    assert "avg_inference_time_ms" in data
    assert data["avg_inference_time_ms"] >= 0.0
    assert "top_5_classes" in data
    assert isinstance(data["top_5_classes"], list)
    assert "uptime_seconds" in data
