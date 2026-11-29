import cv2
import numpy as np

LINES = [
    "Dear diary today I went walking",
     "gypsy jumping foxes quickly",
     "The quick brown fox jumps over",
     "Meeting notes: budget, hiring, Q3",
     "typography and photography",
     "Remember to call Mary on Friday",
]

def make_page(lines=LINES, ruled=False, angle=2.0, shadow=True, seed=0, W=1600, pitch=170, top=180):
    rng = np.random.default_rng(seed)
    H = top + pitch * len(lines) + 150
    page = np.full((H, W), 235, np.uint8)
    if ruled:
        for k in range(len(lines) + 1):
            y = top + k * pitch + 25
            cv2.line(page, (60, y), (W -60, y), 165, 2)
    for k, text in enumerate(lines):
        y = top + k * pitch
        cv2.putText(page, text, (110 + int(rng.integers(0, 20)), y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.2, 40, 3, cv2.LINE_AA)
    if shadow:
        grad = np.linspace(1.0, 0.72, W, dtype=np.float32)[None, :]
        page = (page.astype(np.float32) * grad).astype(np.uint8)
    noise = rng.normal(0, 4, page.shape)
    page = np.clip(page + noise, 0, 255).astype(np.uint8)
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    page = cv2.warpAffine(page, m, (W, H), borderValue=215)
    return page