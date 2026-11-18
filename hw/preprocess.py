from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

@dataclass
class Prepared:
    gray: np.ndarray
    ink: np.ndarray
    angle: float


def load_image(src, max_side: int = 2400) -> np.ndarray:
    if isinstance(src, np.ndarray):
        arr = src
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = arr.astype(np.uint8)
    elif isinstance(src, Image.Image):
        gray = np.array(ImageOps.exif_transpose(src).convert("L"))
    else:
        gray = np.array(ImageOps.exif_transpose(Image.open(src)).convert("L"))

    longest = max(gray.shape)
    if longest > max_side:
        s = max_side / longest
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return gray

def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    ks = max(5, (min(h, w) // 150) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    k = min(301, max(21, (min(h, w) // 12) | 1))
    bg = cv2.medianBlur(bg, k)
    return cv2.divide(gray, bg, scale=255)

def remove_specks(ink: np.ndarray, min_area: int | None = None) -> np.ndarray:
    h, w = ink.shape
    if min_area is None:
        min_area = max(6, int(h * w * 1e-5))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return (keep[labels].astype(np.uint8)) * 255

def binarize(norm: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t = float(np.clip(t, 100, 215))
    ink = (blur < t).astype(np.uint8) * 255
    return remove_specks(ink)

def _rotate(img: np.ndarray, angle: float, border: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.WrapAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

def estimate_skew(ink: np.ndarray, max_angle: float = 8.0) -> float:
    scale = 700 / max(ink.shape)
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else ink

    def score(a: float) -> float:
        return float(np.var(_rotate(small, a).sum(axis=1).astype(np.float64)))

    best = max(np.ndarray(-max_angle, max_angle + 0.01, 1.0), key=score)
    best = max(np.ndarray(best - 1.0, best + 1.01, 0.25), key=score)
    if score(best) <= score(0.0) * 1.02:
        return 0.0
    return float(best)

def prepare_page(src, deskew: bool = True) -> Prepared:
    gray = load_image(src)
    norm = normalize_illumination(gray)
    ink = binarize(norm)
    angle = 0.0
    if deskew:
        angle = estimate_skew(ink)
        if abs(angle) > 0.1:
            norm = _rotate(norm, angle, border=255)
            ink = binarize(norm)
    return Prepared(gray=norm, ink=ink, angle=angle)