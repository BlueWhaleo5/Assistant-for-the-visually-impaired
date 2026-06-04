from __future__ import annotations
import io
import numpy as np
from PIL import Image

# Lazy-loaded model
_model = None


def _load_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO("yolov8n.pt")
    return _model

def _estimate_distance(box_area: float, img_area: float) -> str:
    ratio = box_area / img_area
    if ratio > 0.35:
        return "very close (< 1 m)"
    elif ratio > 0.15:
        return "close (1–2 m)"
    elif ratio > 0.05:
        return "moderate (2–4 m)"
    else:
        return "far (> 4 m)"


def detect(image_bytes: bytes) -> dict:
    """
    Run YOLOv8n detection on image bytes

    Returns:
        {
          "objects": [{"label": str, "confidence": float, "distance": str, "box": [x1,y1,x2,y2]}, ...],
          "summary": str   # spoken summary for TTS
        }
    """
    model = _load_model()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_area = img.width * img.height

    results = model.predict(source=np.array(img), verbose=False)[0]

    objects: list[dict] = []
    for box in results.boxes:
        x1, y1, x2, y2 = [float(c) for c in box.xyxy[0]]
        label = results.names[int(box.cls[0])]
        conf = float(box.conf[0])
        area = (x2 - x1) * (y2 - y1)
        distance = _estimate_distance(area, img_area)
        objects.append({
            "label": label,
            "confidence": round(conf, 2),
            "distance": distance,
            "box": [round(x1), round(y1), round(x2), round(y2)],
        })

    objects.sort(key=lambda o: (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]), reverse=True)

    if objects:
        parts = []
        for obj in objects[:5]:
            parts.append(f"{obj['label']} {obj['distance']}")
        summary = "Detected: " + ". ".join(parts) + "."
    else:
        summary = "No objects detected. The path appears clear."

    return {"objects": objects, "summary": summary}
