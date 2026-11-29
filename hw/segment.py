from __future__ import annotations
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocess import Prepared, remove_specks

@dataclass
class Line:
    image: np.ndarray
    box: tuple[int, int, int, int]
    line_id: int
    part: int = 0

def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

def remove_ruled_lines(ink: np.ndarray, min_len_frac: float = 0.06):
    h, w = ink.shape
    klen = max(25, int(w * min_len_frac))
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    rules = cv2.dilate(rules, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    cleaned = cv2.bitwise_and(ink, cv2.bitwise_not(rules))
    return remove_specks(cleaned), rules

def find_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    h, _ = ink.shape
    prof = (ink > 0).sum(axis=1).astype(np.float64)
    if prof.max() < 1:
        return []
    ps = _smooth(prof, max(1.5, h / 500))
    thr = 0.12 * np.percentile(ps[ps > 0.02 * ps.max()], 90)
    runs = [(int(a), int(b)) for a, b in _runs(ps > thr)]
    runs = [r for r in runs if r[1] - r[0] >= 4]
    if not runs:
        return []

    med = float(np.median([b - a for a, b in runs]))

    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] < 0.2 * med:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    med = float(np.median([b - a for a, b in merged]))

    def split_tall(a: int, b: int) -> list[tuple[int, int]]:
        if (b - a) <= 1.9 * med:
            return[(a, b)]
        lo, hi = int(a + 0.3 * (b - a)), int(b - 0.3 * (b - a))
        if hi <= lo:
            return [(a, b)]
        v = lo + int(np.argmin(ps[lo:hi]))
        if ps[v] < 0.6 * ps[a:b].mean():
            return split_tall(a, v) + split_tall(v, b)
        return [(a, b)]

    bands = [s for a, b in merged for s in split_tall(a, b)]

    mass = [prof[a:b].sum() for a, b in bands]
    med_mass = float(np.median(mass))
    med_h = float(np.median([b - a for a, b in bands]))
    return [(a, b) for (a, b), m in zip(bands, mass) if m >= 0.1 * med_mass and (b - a) >= 0.35 * med_h]

def _split_wide(ink_band: np.ndarray, x0: int, x1: int, height: int, max_aspect: float) -> list[tuple[int, int]]:
    width = x1 - x0
    n = math.ceil(width / (max_aspect * height))
    if n <= 1:
        return [(x0, x1)]
    cols = _smooth((ink_band > 0).sum(axis=0).astype(np.float64), max(1.0, height * 0.12))
    cuts = [x0]
    for k in range(1, n):
        target = x0 + int(k * width / n) 
        win = int(0.15 * width / n) + 1
        lo, hi = max(x0 + 1, target - win), min(x1 - 1, target + win)
        cuts.append(lo + int(np.argmin(cols[lo:hi])) if hi > lo else target)
    cuts.append(x1)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 0.6 * height]

def segment_lines(prep: Prepared, lined_paper: bool = False, max_aspect: float = 15.0, pad_frac: float = 0.2) -> list[Line]:
    gray, ink = prep.gray, prep.ink
    h, w = ink.shape
    if lined_paper:
        ink, rules = remove_ruled_lines(ink)
        gray = gray.copy()
        gray[rules > 0] = 255

    bands = find_bands(ink)
    lines: list[Line] = []
    for i, (y0, y1) in enumerate(bands):
        bh = y1 - y0
        pad = int(pad_frac * bh) + 2
        top = max(0, y0 - pad)
        bot = min(h, y1 + pad)
        if i > 0:
            top = max(top, (bands[i - 1][1] + y0) // 2)
        if i < len(bands) - 1:
            bot = min(bot, (y1 + bands[i + 1][0]) // 2)

        cols = np.where((ink[y0:y1] > 0).sum(axis=0) > 0)[0]
        if len(cols) == 0:
            continue
        padx = int(0.5 * bh)
        x0, x1 = max(0, cols[0] - padx), min(w, cols[-1]+ 1 + padx)
        if x1 - x0 < 0.6 * (bot - top):
            continue

        pieces = _split_wide(ink[y0:y1], x0, x1, bot - top, max_aspect)
        for j, (a, b) in enumerate(pieces):
            lines.append(Line(image=gray[top:bot, a:b].copy(), box=(a, top, b, bot), line_id=i, part=j))
    return lines

def draw_boxes(prep: Prepared, lines: list[Line]) -> np.ndarray:
    vis = cv2.cvtColor(prep.gray, cv2.COLOR_GRAY2RGB)
    palette = [(220, 50, 50), (40, 120, 220), (30, 160, 80), (200, 120, 0)]
    for n, ln in enumerate(lines):
        x0, y0, x1, y1 = ln.box
        c = palette[ln.line_id % len(palette)]
        cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2)
        cv2.putText(vis, str(n + 1), (x0 + 4, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)

    return vis
