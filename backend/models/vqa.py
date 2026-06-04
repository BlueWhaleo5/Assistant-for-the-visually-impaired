from __future__ import annotations
import io
from PIL import Image

_processor = None
_model = None
_caption_processor = None
_caption_model = None


def _load_vqa():
    global _processor, _model
    if _model is None:
        from transformers import BlipProcessor, BlipForQuestionAnswering
        _processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        _model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    return _processor, _model


def _load_caption():
    global _caption_processor, _caption_model
    if _caption_model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _caption_processor, _caption_model


def answer(image_bytes: bytes, question: str = "") -> dict:
    """
    Answer a visual question or describe the scene

    Returns:
        {
          "question": str,
          "answer": str,
          "summary": str   # for TTS
        }
    """
    import torch
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    if question.strip():
        processor, model = _load_vqa()
        inputs = processor(img, question, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50)
        answer_text = processor.decode(out[0], skip_special_tokens=True)
        summary = f"You asked: {question}. The answer is: {answer_text}."
    else:
        # No question -> generate a scene caption
        processor, model = _load_caption()
        inputs = processor(img, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80)
        answer_text = processor.decode(out[0], skip_special_tokens=True)
        question = "Describe the scene"
        summary = f"Scene description: {answer_text}."

    return {"question": question, "answer": answer_text, "summary": summary}
