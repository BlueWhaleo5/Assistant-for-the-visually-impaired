from __future__ import annotations
import io
import numpy as np
from PIL import Image

_reader = None


def _load_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en", "vi"], gpu=False, verbose=False)
    return _reader


def read_text(image_bytes: bytes) -> dict:
    """
    Extract text from image bytes using EasyOCR

    Returns:
        {
          "text": str,         # full concatenated text
          "lines": [str, ...], # individual detected lines
          "summary": str       # for TTS
        }
    """
    reader = _load_reader()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(img)

    raw_results = reader.readtext(img_array, detail=1, paragraph=False)

    lines = [entry[1] for entry in raw_results if entry[2] > 0.3]  # confidence > 0.3
    full_text = " ".join(lines)

    if full_text.strip():
        summary = f"I can read the following text: {full_text}"
    else:
        summary = "No readable text found in the image."

    return {"text": full_text, "lines": lines, "summary": summary}
