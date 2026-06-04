"""
Text-to-Speech via gTTS → returns base64-encoded MP3.
Language is auto-detected (defaults to English).
"""

from __future__ import annotations
import base64
import io


def text_to_speech_b64(text: str, lang: str = "en") -> str:
    """
    Convert *text* to MP3 audio using gTTS.

    Returns:
        Base64-encoded MP3 string (data URI ready).
    """
    from gtts import gTTS
    tts = gTTS(text=text, lang=lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
