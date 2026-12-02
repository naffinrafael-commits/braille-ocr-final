import os
from functools import lru_cache

import numpy as np
import yaml
from dotenv import load_dotenv
from PIL import Image

from src.braille_grid import decode as grid_decode
from src.braille_tables import name_to_dots, decode_cells, dots_to_unicode, code_to_dots

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_MODES = {"yolo11": "YOLO11n (1 etapa)", "yolo26": "YOLO26n (1 etapa)"}


def cfg():
    with open(os.path.join(ROOT, "configs", "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass


def to_pil(image):
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        try:
            from PIL import ImageOps
            image = ImageOps.exif_transpose(image)
        except Exception:
            pass
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(bg, image)
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(arr[..., :3].astype(np.uint8))


def weight_path(key):
    rel = cfg()["model"].get(key)
    if not rel:
        return None
    override = os.getenv("BRAILLE_WEIGHTS_DIR")
    if override:
        p = os.path.join(override, os.path.basename(rel))
        return p if os.path.exists(p) else None
    p = os.path.join(ROOT, rel)
    return p if os.path.exists(p) else None


@lru_cache(maxsize=4)
def _yolo(path):
    from ultralytics import YOLO
    return YOLO(path)


@lru_cache(maxsize=2)
def _classifier(path):
    from src.two_stage import load_classifier
    return load_classifier(path, device="cpu")


def status():
    out = {}
    items = (("yolo11", "YOLO11n"), ("yolo26", "YOLO26n"), ("cell_detector", "Detector de células"), ("cell_classifier", "Classificador MobileNetV2"))
    for key, label_ in items:
        p = weight_path(key)
        if p is None:
            out[label_] = (False, "arquivo não encontrado")
        else:
            out[label_] = (True, f"{os.path.relpath(p, ROOT)} ({os.path.getsize(p) / 1e6:.1f} MB)")
    return out


def available(mode):
    if mode in YOLO_MODES:
        return weight_path(mode) is not None
    if mode == "duas_etapas":
        return weight_path("cell_detector") is not None and weight_path("cell_classifier") is not None
    return True


def _imgsz(img):
    c = cfg()["model"]
    return c["img_size_large"] if max(img.size) > c["large_above"] else c["img_size"]


def label(dots):
    if not dots:
        return "?"
    ch = decode_cells([dots])
    return ch if ch else dots_to_unicode(dots)


def _predict(model, img):
    c = cfg()["model"]
    return model(np.asarray(img)[..., ::-1].copy(), conf=c["confidence"], iou=c["iou"], imgsz=_imgsz(img), max_det=c["max_det"], verbose=False)[0]


def _det(x1, y1, x2, y2, conf, dots, source):
    return {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "width": x2 - x1, "height": y2 - y1,
            "confidence": float(conf), "dots": dots, "class": label(dots), "source": source}


def _result(dets, method):
    q = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
    return {"text": None, "detections": dets, "quality": round(q, 3), "method": method}


def detect_yolo(image, which="yolo11"):
    img = to_pil(image)
    path = weight_path(which)
    if path is None:
        raise FileNotFoundError(f"pesos de {which} não encontrados em train/weights/")
    r = _predict(_yolo(path), img)
    dets = []
    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        dets.append(_det(x1, y1, x2, y2, b.conf[0], name_to_dots(r.names[int(b.cls[0])]), which))
    return _result(dets, which)


def detect_two_stage(image):
    from src.two_stage import classify, crop_boxes
    img = to_pil(image)
    dp, cp = weight_path("cell_detector"), weight_path("cell_classifier")
    if dp is None or cp is None:
        raise FileNotFoundError("cell_detector.pt ou cell_classifier.pt não encontrado em train/weights/")
    r = _predict(_yolo(dp), img)
    boxes = [tuple(b.xyxy[0].tolist()) + (float(b.conf[0]),) for b in r.boxes]
    model, codes, size = _classifier(cp)
    preds = classify(model, codes, size, crop_boxes(img, boxes))
    dets = [_det(x1, y1, x2, y2, cd * p, code_to_dots(code), "duas_etapas") for (x1, y1, x2, y2, cd), (code, p) in zip(boxes, preds)]
    return _result(dets, "duas_etapas")


def detect_grid(image):
    res = grid_decode(np.asarray(to_pil(image)))
    for d in res["detections"]:
        d.setdefault("dots", None)
    res["method"] = "grade"
    return res


def _plausible(text):
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    letters = [ch.lower() for ch in chars if ch.isalpha()]
    if len(set(letters)) < min(5, max(3 if len(letters) >= 5 else 2, len(letters) // 4)):
        return 0.0
    return sum(ch.isalpha() and ch.isascii() or ch in "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ" for ch in chars) / len(chars)


def detect(image, mode="auto"):
    if mode == "grade":
        return detect_grid(image)
    if mode in YOLO_MODES:
        return detect_yolo(image, mode)
    if mode == "duas_etapas":
        return detect_two_stage(image)
    notes = []
    c = cfg()["auto"]
    min_cells = c.get("grid_min_cells", 4)
    base_photo = to_pil(image)
    base = base_photo
    if max(base.size) < c.get("grid_min_side", 1600):
        k = c.get("grid_min_side", 1600) / max(base.size)
        base = base.resize((round(base.width * k), round(base.height * k)), Image.LANCZOS)
    grid, best, best_key = None, None, None
    for order, angle in enumerate(c.get("grid_rotations", [0, 90, 270, 180])):
        try:
            g = detect_grid(base.rotate(angle, expand=True) if angle else base)
        except Exception as e:
            notes.append(f"leitura por grade falhou em {angle} graus: {e}")
            continue
        g["rotation"] = angle
        g["scale"] = base.width / to_pil(image).width
        if grid is None:
            grid = g
        plaus = _plausible(g.get("text") or "")
        if g.get("n_cells", 0) < min_cells or g.get("quality", 0) < c["grid_min_quality"] or plaus < c.get("grid_min_text", 0.8):
            continue
        key = (round(g["n_cells"] * g["quality"] * plaus, 2), -order)
        if best_key is None or key > best_key:
            best, best_key = g, key
    if best is not None:
        if best["rotation"]:
            best.setdefault("notes", []).append(f"imagem girada {best['rotation']} graus antes da leitura")
        if best["quality"] >= c.get("grid_confident", 0.85):
            best["notes"] = notes + best.get("notes", [])
            return best
    from src.postprocess import detections_to_text
    photo = None
    for m in c.get("photo_order", ["yolo11", "yolo26", "duas_etapas"]):
        if not available(m):
            continue
        try:
            best_res, best_score, base_score = None, -1.0, None
            for angle in c.get("photo_rotations", [0, 90, 270, 180]):
                res = detect(base_photo.rotate(angle, expand=True) if angle else base_photo, m)
                if not res["detections"]:
                    if angle == 0:
                        base_score = 0.0
                    continue
                score = len(res["detections"]) * res.get("quality", 0) * max(_plausible(detections_to_text(res["detections"])), 0.05)
                if angle == 0:
                    base_score = score
                    best_res, best_score = dict(res, rotation=0), score
                elif score > max(best_score, (base_score or 0) * c.get("photo_rotation_gain", 1.3)):
                    best_res, best_score = dict(res, rotation=angle), score
            if best_res is not None:
                extra = [f"imagem girada {best_res['rotation']} graus antes da leitura"] if best_res["rotation"] else []
                best_res["notes"] = [f"imagem tratada como foto: usado {m}"] + extra
                photo = (best_res, best_score)
                break
        except Exception as e:
            notes.append(f"{m} falhou: {e}")
    if best is not None:
        grid_score = best["n_cells"] * best["quality"] * _plausible(best.get("text") or "")
        if photo is None or grid_score >= photo[1]:
            best["notes"] = notes + best.get("notes", [])
            return best
    if photo is not None:
        photo[0]["notes"] = notes + photo[0]["notes"]
        return photo[0]
    grid = grid or {"text": "", "detections": [], "quality": 0.0, "method": "grade", "n_cells": 0}
    grid["notes"] = notes
    return grid
