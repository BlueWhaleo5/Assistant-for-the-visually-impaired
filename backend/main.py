from __future__ import annotations
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading models… (this may take a few minutes on first run)")
    from backend.models import detector, ocr, vqa
    try:
        detector._load_model()
        print("YOLO loaded")
    except Exception as e:
        print(f"YOLO load failed: {e}")
    try:
        ocr._load_reader()
        print("EasyOCR loaded")
    except Exception as e:
        print(f"EasyOCR load failed: {e}")
    try:
        vqa._load_vqa()
        vqa._load_caption()
        print("BLIP models loaded")
    except Exception as e:
        print(f"BLIP load failed: {e}")

    print("All models ready!")
    yield
    print("Shutting down")


# App
app = FastAPI(
    title="AI Visual Assistant",
    description="Obstacle detection, OCR, and VQA for the visually impaired",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helpers
async def _read_image(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="No image data received.")
    return data


def _add_audio(payload: dict, use_vi: bool = False) -> dict:
    from backend.utils.tts import text_to_speech_b64
    try:
        lang = "vi" if use_vi else "en"
        payload["audio_b64"] = text_to_speech_b64(payload.get("summary", ""), lang=lang)
    except Exception as e:
        payload["audio_b64"] = None
        payload["tts_error"] = str(e)
    return payload


# HTTP Endpoints
@app.post("/api/detect")
async def detect_obstacles(file: UploadFile = File(...)):
    image_bytes = await _read_image(file)
    from backend.models.detector import detect
    try:
        result = detect(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection error: {e}")
    return JSONResponse(_add_audio(result))


@app.post("/api/ocr")
async def read_text(
    file: UploadFile = File(...),
    lang: str = Form("en"),
):
    image_bytes = await _read_image(file)
    from backend.models.ocr import read_text as do_ocr
    try:
        result = do_ocr(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR error: {e}")
    use_vi = "vi" in lang.lower()
    return JSONResponse(_add_audio(result, use_vi=use_vi))


@app.post("/api/vqa")
async def visual_qa(
    file: UploadFile = File(...),
    question: str = Form(""),
):
    image_bytes = await _read_image(file)
    from backend.models.vqa import answer
    try:
        result = answer(image_bytes, question=question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"VQA error: {e}")
    return JSONResponse(_add_audio(result))


# WebSocket – Real time streaming
@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket):
    """
    Real time obstacle detection over websocket

    Protocol:
      Client → Server: raw JPEG bytes (one frame at a time)
      Server → Client: JSON string:
        {
          "objects": [...],
          "summary": "...",
          "audio_b64": "...",   # only when objects changed
          "frame_id": int
        }
    """
    await websocket.accept()

    from backend.models.detector import detect
    from backend.utils.tts import text_to_speech_b64

    loop = asyncio.get_event_loop()
    frame_id = 0
    last_labels: set[str] = set()

    try:
        while True:
            try:
                image_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(), timeout=10.0
                )
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"heartbeat": True}))
                continue

            frame_id += 1

            try:
                result = await loop.run_in_executor(None, detect, image_bytes)
            except Exception as e:
                await websocket.send_text(json.dumps({"error": str(e), "frame_id": frame_id}))
                continue

            result["frame_id"] = frame_id

            current_labels = {o["label"] for o in result.get("objects", [])}
            if current_labels != last_labels:
                last_labels = current_labels
                try:
                    result["audio_b64"] = await loop.run_in_executor(
                        None, text_to_speech_b64, result["summary"], "en"
                    )
                except Exception:
                    result["audio_b64"] = None
            else:
                result["audio_b64"] = None

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        pass


# Serve static frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
