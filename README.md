# AI Visual Assistant

An AI prototype that helps visually impaired users interact with their environment using computer vision, OCR, and visual question answering

---

## Features

| Feature | Technology | What it does |
|---|---|---|
| **Obstacle Detection** | YOLOv8n | Detects objects, warns about proximity (<1m / 1–2m / 2–4m / far) with bounding-box overlay |
| **OCR + Text-to-Speech** | EasyOCR + gTTS | Reads signs, labels, or documents and speaks the text aloud |
| **Visual Q&A / Scene Description** | BLIP-VQA (Salesforce) | Answers natural-language questions about the captured scene |

---

## Requirements

- Python ≥ 3.9
- pip
- A webcam (built-in or USB )
- Internet access on first run (to download model weights)

---

## Quick Start

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **First install** pulls ~1.5 GB of PyTorch

### 3. Run the server

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

> On **first cold start**, the server downloads model weights (YOLOv8n ~6 MB, EasyOCR ~100 MB, BLIP ~900 MB)

### 4. Open in browser

```
http://localhost:8000
```

---
## Project Output
![Project Output](output/live-scan.jpg)

---

## Usage
> Recommended to use removeable webcam for better scan and realtime experience
1. Click **Start Camera** to activate webcam
2. Select a feature tab:
   - **Obstacle Detection**: Capture & detect, objects appear with distance estimate
   - **Read Text (OCR)**: Point at a label/sign, capture & read text aloud
   - **Ask About Scene**: Type a question or pick a quick-chip → capture & ask
3. Audio plays automatically: use **Replay** or press `R`

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` / `Enter` | Capture in current mode |
| `1` `2` `3` | Switch between modes |
| `S` | Switch front/back camera |
| `R` | Replay last audio response |

---

## Project Structure

```
Assistant-for-the-visually-impaired/
├── backend/
│   ├── __init__.py
│   ├── main.py             # FastAPI app + API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   ├── detector.py     # YOLOv8n obstacle detection
│   │   ├── ocr.py          # EasyOCR text extraction
│   │   └── vqa.py          # BLIP visual Q&A + captioning
│   └── utils/
│       ├── __init__.py
│       └── tts.py          # Google TTS → base64 MP3
├── frontend/
│   ├── models/
│   │   └── css/style.css       # Design system
│   ├── js/
│   │   └── app.js           # Camera, API, UI, audio playback
│   └── index.html          # Single-page app shell
├── start.bat               # Start the server
├── yolov8n.pt              # YOLOv8n model weights
├── requirements.txt
└── README.md
```

---

## AI for Social Good

This project addresses real barriers faced by visually impaired people, helping them navigate spaces, read text they can't see, and understand scenes around them using freely available open source AI models that run entirely on a consumer laptop with no GPU required.

---

## License

MIT — see [LICENSE](LICENSE)
