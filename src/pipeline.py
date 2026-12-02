import numpy as np
from PIL import Image

from src.detector import detect, to_pil
from src.postprocess import detections_to_text, draw_detections


def run(image_input, mode="auto"):
    img = to_pil(image_input)
    original = np.asarray(img)
    result = detect(img, mode=mode)
    rot = result.get("rotation", 0)
    scale = result.get("scale", 1.0)
    if rot or scale != 1.0:
        view = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS) if scale != 1.0 else img
        original = np.asarray(view.rotate(rot, expand=True) if rot else view)
    dets = result.get("detections", [])
    text = result.get("text")
    if text is None:
        text = detections_to_text(dets)
    return {
        "detections": dets,
        "text": text,
        "annotated_image": draw_detections(original, dets),
        "original_image": original,
        "method": result.get("method", mode),
        "quality": result.get("quality", 0.0),
        "params": result.get("params", {}),
        "notes": result.get("notes", []),
    }
